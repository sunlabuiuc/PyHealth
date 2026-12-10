"""Value set completion with leakage controls, neighbor votes and title matching.

Author: Satvik Vejendla (NetID: satvikv2)
Paper: Retrieve, Then Classify: Corpus-Grounded Automation of Clinical Value
    Set Authoring (Mukherjee et al., 2026)
Paper link: https://arxiv.org/abs/2604.14616
Description: :class:`ValueSetCompletionExtended` extends
    :class:`~pyhealth.tasks.ValueSetCompletion` with three options that the
    paper does not test, each off by default so the defaults reproduce the
    paper's task:

    - Leakage control. Many VSAC value sets share a title with another set
      (another version or publisher), and retrieval only skips the target
      itself, so a target can retrieve a near-copy of its own answer.
      ``exclude_same_title`` and ``max_neighbor_score`` drop such neighbors.
    - Neighbor votes. The paper keeps only the best retrieval score of each
      candidate. The ``votes`` input is the share of the retrieved value
      sets that contain the candidate, the signal a "codes most neighbors
      agree on" baseline uses.
    - Title matching. Retrieval recall caps what any classifier can recover.
      ``title_match_n`` adds the corpus codes whose display names are most
      similar to the target's title, so a value set whose neighbors miss
      its codes can still get them as candidates.
"""

import logging
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from pyhealth.data import Patient

from .value_set_completion import (
    ALL_FEATURES,
    FEATURES,
    ValueSetCompletion,
    _load_index,
    _one_hot,
)

logger = logging.getLogger(__name__)

# Inputs added by this task; none are in the paper.
EXTRA_FEATURES = ("votes", "title_match_score", "from_retrieval")
EXTENDED_FEATURES = (*ALL_FEATURES, *EXTRA_FEATURES)


def normalize_title(title: str) -> str:
    """Normalizes a value set title for exact-duplicate checks.

    Lowercases, turns punctuation into spaces and collapses whitespace, so
    ``"Diabetes, Type 2"`` and ``"diabetes type 2"`` match.

    Args:
        title: A value set title.

    Returns:
        The normalized title.

    Examples:
        >>> normalize_title("  Diabetes,  Type-2 ")
        'diabetes type 2'
    """
    return " ".join(re.sub(r"[^0-9a-z]+", " ", title.lower()).split())


@dataclass
class _CodeVocabulary:
    """Corpus codes available to title matching, one row per (code, system).

    Attributes:
        codes: Code of each entry.
        systems: Code system URI of each entry.
        display_rows: Row of each entry's display name in the index.
        owners: Value sets that contain each entry.
    """

    codes: list[str]
    systems: list[str]
    display_rows: np.ndarray
    owners: list[frozenset[str]]


@dataclass
class _TitleTables:
    """Title lookups held in memory by each worker process.

    Attributes:
        normalized: Normalized title of each indexed value set.
        same_title: Value sets sharing each normalized title.
    """

    normalized: dict[str, str]
    same_title: dict[str, frozenset[str]]


# Loaded once per process and kept off the task, like the parent's index, so
# vars(task), the task cache key, stays small.
_TITLES: dict[str, _TitleTables] = {}
_VOCABULARIES: dict[tuple[str, int | None], _CodeVocabulary] = {}


def _load_titles(index_dir: str, fingerprint: str) -> _TitleTables:
    """Loads normalized titles from the index once per process.

    Args:
        index_dir: Output of :func:`~pyhealth.tasks.build_retrieval_index`.
        fingerprint: The index's content fingerprint.

    Returns:
        The title lookups.
    """
    key = f"{index_dir}:{fingerprint}"
    if key not in _TITLES:
        titles = pl.read_parquet(f"{index_dir}/titles.parquet")
        normalized = {
            oid: normalize_title(title)
            for oid, title in zip(titles["oid"], titles["title"])
        }
        groups: dict[str, set[str]] = {}
        for oid, title in normalized.items():
            groups.setdefault(title, set()).add(oid)
        _TITLES[key] = _TitleTables(
            normalized=normalized,
            same_title={
                oid: frozenset(groups[title]) for oid, title in normalized.items()
            },
        )
    return _TITLES[key]


def _load_vocabulary(
    index_dir: str, fingerprint: str, max_codes_per_set: int | None
) -> _CodeVocabulary:
    """Builds the title-matching vocabulary once per process and cap.

    Args:
        index_dir: Output of :func:`~pyhealth.tasks.build_retrieval_index`.
        fingerprint: The index's content fingerprint.
        max_codes_per_set: Codes kept per source value set, or ``None``.

    Returns:
        Every (code, system) in the index's source value sets, with its
        first display name and the value sets that contain it.
    """
    key = (f"{index_dir}:{fingerprint}", max_codes_per_set)
    if key not in _VOCABULARIES:
        index = _load_index(index_dir, fingerprint)
        display_row: dict[tuple[str, str], int] = {}
        owners: dict[tuple[str, str], set[str]] = {}
        for oid, codes in index.source_codes.items():
            for code, system, row, rank in codes:
                if max_codes_per_set is not None and rank >= max_codes_per_set:
                    break
                display_row.setdefault((code, system), row)
                owners.setdefault((code, system), set()).add(oid)
        entries = list(display_row)
        _VOCABULARIES[key] = _CodeVocabulary(
            codes=[code for code, _ in entries],
            systems=[system for _, system in entries],
            display_rows=np.array(
                [display_row[entry] for entry in entries], dtype=np.int64
            ),
            owners=[frozenset(owners[entry]) for entry in entries],
        )
    return _VOCABULARIES[key]


class ValueSetCompletionExtended(ValueSetCompletion):
    """Value set completion with leakage controls, votes and title matching.

    Works with :class:`~pyhealth.datasets.VSACDataset` and the index from
    :func:`~pyhealth.tasks.build_retrieval_index`.

    Candidates come from two sources:

    1. Retrieval, as in :class:`~pyhealth.tasks.ValueSetCompletion`: the
       codes of the ``k`` nearest value sets by title, deduplicated on
       ``(code, system)`` with the best retrieval score kept. Neighbors that
       fail the leakage checks are skipped and the next ones in the index
       take their place, so build the index with ``max_k`` above ``k``.
       When fewer than ``k`` neighbors pass, the task uses those that do.
    2. Title matching (``title_match_n > 0``): the ``title_match_n`` codes
       not already retrieved whose display names are most similar to the
       target's title. Only codes held by some value set other than the
       target, and other than the neighbors the leakage checks exclude, are
       eligible, so the target's own codes never leak in. The pool to match
       against is the index's candidate table, which holds the codes of
       every value set among some query's ``max_k`` neighbors; with the
       real corpus and ``max_k=40`` that is nearly all of VSAC.

    Labels, ``max_codes_per_set``, ``min_codes`` and the metadata fields
    (``code``, ``system``, ``n_true_codes``) are as in the parent task, so
    :func:`~pyhealth.metrics.value_set.value_set_scores` applies unchanged.
    Samples also carry ``n_votes`` (the number of used neighbors holding the
    candidate) and ``n_neighbors`` (the number of used neighbors), for
    voting baselines.

    Inputs, a subset of ``EXTENDED_FEATURES``:

    - The parent's ``title_embedding``, ``candidate_embedding``,
      ``code_system``, ``score`` and ``description_embedding``. ``score`` is
      0 for title-matched candidates, which no neighbor supplied.
    - ``votes``: ``n_votes / n_neighbors``, 0 for title-matched candidates.
    - ``title_match_score``: cosine similarity of the target's title and
      the candidate's display name embeddings.
    - ``from_retrieval``: 1 for retrieved candidates, 0 for title-matched.

    Args:
        index_dir: Output of :func:`~pyhealth.tasks.build_retrieval_index`.
        k: Number of retrieved value sets used after the leakage checks.
        max_codes_per_set: Codes kept per value set, or ``None`` for all.
        min_codes: Minimum codes for a target value set.
        features: Inputs to emit. Defaults to the paper's four, ``FEATURES``.
        target_splits: Splits whose value sets become targets.
        exclude_same_title: Skip neighbors whose normalized title (see
            :func:`normalize_title`) equals the target's.
        max_neighbor_score: Skip neighbors whose retrieval score is above
            this value, e.g. 0.99 for near-identical titles. ``None`` keeps
            all.
        title_match_n: Title-matched candidates added per value set.

    Raises:
        ValueError: For the parent's invalid arguments, if ``features`` is
            empty or has names outside ``EXTENDED_FEATURES``, if
            ``title_match_n`` is negative, or if ``max_neighbor_score`` is
            outside ``(-1, 1]``.
        FileNotFoundError: If ``index_dir`` has no ``meta.json``.

    Examples:
        >>> from pyhealth.datasets import VSACDataset
        >>> from pyhealth.tasks import ValueSetCompletionExtended
        >>> dataset = VSACDataset(root="/path/to/vsac_data")  # doctest: +SKIP
        >>> task = ValueSetCompletionExtended(  # doctest: +SKIP
        ...     "vsac_index",
        ...     k=10,
        ...     exclude_same_title=True,
        ...     title_match_n=20,
        ...     features=[*FEATURES, "votes", "title_match_score"],
        ... )
        >>> train, val, test = dataset.set_task(  # doctest: +SKIP
        ...     task, split=dataset.manifest_split()
        ... )
    """

    task_name: str = "ValueSetCompletionExtended"

    def __init__(
        self,
        index_dir: str,
        k: int = 10,
        max_codes_per_set: int | None = 1000,
        min_codes: int = 3,
        features: Sequence[str] = FEATURES,
        target_splits: Sequence[str] = ("train", "val", "test"),
        exclude_same_title: bool = False,
        max_neighbor_score: float | None = None,
        title_match_n: int = 0,
    ) -> None:
        unknown = set(features) - set(EXTENDED_FEATURES)
        if not features or unknown:
            raise ValueError(
                f"features must be a non-empty subset of {EXTENDED_FEATURES}."
            )
        if title_match_n < 0:
            raise ValueError(f"title_match_n must be >= 0, got {title_match_n}.")
        if max_neighbor_score is not None and not -1.0 < max_neighbor_score <= 1.0:
            raise ValueError(
                f"max_neighbor_score must be in (-1, 1], got {max_neighbor_score}."
            )
        # The parent validates the shared arguments and its own features.
        parent_features = [f for f in features if f in ALL_FEATURES] or FEATURES
        super().__init__(
            index_dir,
            k=k,
            max_codes_per_set=max_codes_per_set,
            min_codes=min_codes,
            features=parent_features,
            target_splits=target_splits,
        )
        self.features = tuple(f for f in EXTENDED_FEATURES if f in features)
        self.input_schema = {name: "tensor" for name in self.features}
        self.exclude_same_title = exclude_same_title
        self.max_neighbor_score = max_neighbor_score
        self.title_match_n = title_match_n

    def _excluded(self, oid: str, neighbor: str, score: float) -> bool:
        """Whether a neighbor fails the leakage checks for a target.

        Args:
            oid: Target value set id.
            neighbor: Retrieved value set id.
            score: Retrieval score of the neighbor.

        Returns:
            True if the neighbor must be skipped.
        """
        if self.max_neighbor_score is not None and score > self.max_neighbor_score:
            return True
        if self.exclude_same_title:
            titles = _load_titles(self.index_dir, self.fingerprint)
            return neighbor in titles.same_title.get(oid, frozenset())
        return False

    def _title_matches(
        self,
        title_vec: np.ndarray,
        banned: set[str],
        pool: dict[tuple[str, str], Any],
    ) -> list[tuple[str, str, int]]:
        """Finds the corpus codes whose display names best match a title.

        Args:
            title_vec: Embedding of the target's title.
            banned: Value sets whose codes may not supply a match: the
                target and the neighbors the leakage checks excluded.
            pool: Candidates already retrieved, keyed by (code, system).

        Returns:
            Up to ``title_match_n`` ``(code, system, display_row)`` tuples,
            most similar first.
        """
        index = _load_index(self.index_dir, self.fingerprint)
        vocab = _load_vocabulary(
            self.index_dir, self.fingerprint, self.max_codes_per_set
        )
        if not vocab.codes:
            return []
        display_sims = np.asarray(index.display_vecs) @ title_vec
        sims = display_sims[vocab.display_rows]
        # Look at a few more than needed first; fall back to a full sort when
        # too many of them are already retrieved or banned.
        n_first = min(len(sims), self.title_match_n + len(pool) + 64)
        top = np.argpartition(-sims, n_first - 1)[:n_first]
        for order in (top[np.argsort(-sims[top])], np.argsort(-sims)):
            matches = []
            for i in order:
                entry = (vocab.codes[i], vocab.systems[i])
                if entry in pool or not vocab.owners[i] - banned:
                    continue
                matches.append((*entry, int(vocab.display_rows[i])))
                if len(matches) == self.title_match_n:
                    return matches
            if len(order) == len(sims):
                return matches
        return matches

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Builds one sample per candidate code of a value set.

        Args:
            patient: A value set from :class:`~pyhealth.datasets.VSACDataset`.

        Returns:
            Samples with the selected inputs, ``label``, ``code``,
            ``system``, ``n_true_codes``, ``n_votes`` and ``n_neighbors``;
            empty when the value set is not a target or has no candidates.
        """
        header = patient.get_events(event_type="valuesets")
        if not header or header[0]["split"] not in self.target_splits:
            return []
        index = _load_index(self.index_dir, self.fingerprint)
        oid = patient.patient_id
        if oid not in index.title_row:
            return []
        true_codes = [
            e["code"]
            for e in patient.get_events(event_type="codes")
            if self._within_cap(int(e["rank"]))
        ]
        if len(true_codes) < self.min_codes:
            return []
        # Labels match on the code alone, as in the parent task.
        true_set = set(true_codes)

        used: list[tuple[str, float]] = []
        banned = {oid}
        for neighbor, score in index.neighbors.get(oid, []):
            if len(used) == self.k:
                break
            if self._excluded(oid, neighbor, score):
                banned.add(neighbor)
            else:
                used.append((neighbor, score))
        if self.exclude_same_title:
            titles = _load_titles(self.index_dir, self.fingerprint)
            banned |= titles.same_title.get(oid, frozenset())

        # (code, system) -> [best score, display row, votes]. Neighbors are
        # sorted by score, so the first sighting has the best score.
        pool: dict[tuple[str, str], list] = {}
        for neighbor, score in used:
            seen = set()
            for code, system, display_row, rank in index.source_codes.get(neighbor, []):
                if not self._within_cap(rank):
                    break
                if (code, system) in seen:
                    continue
                seen.add((code, system))
                entry = pool.setdefault((code, system), [score, display_row, 0])
                entry[2] += 1

        row = index.title_row[oid]
        title_vec = np.array(index.title_vecs[row], dtype=np.float32)
        matched = (
            self._title_matches(title_vec, banned, pool) if self.title_match_n else []
        )
        # (code, system, score, display row, votes, from_retrieval)
        candidates = [
            (code, system, score, display_row, votes, 1.0)
            for (code, system), (score, display_row, votes) in pool.items()
        ]
        candidates += [
            (code, system, 0.0, display_row, 0, 0.0)
            for code, system, display_row in matched
        ]
        if not candidates:
            return []

        description_vec = (
            np.array(index.description_vecs[row])
            if "description_embedding" in self.features
            else None
        )
        n_neighbors = len(used)
        samples = []
        for code, system, score, display_row, votes, retrieved in candidates:
            candidate_vec = np.array(index.display_vecs[display_row], dtype=np.float32)
            inputs = {
                "title_embedding": title_vec,
                "candidate_embedding": candidate_vec,
                "code_system": _one_hot(system),
                "score": np.array([score], dtype=np.float32),
                "description_embedding": description_vec,
                "votes": np.array(
                    [votes / n_neighbors if n_neighbors else 0.0], dtype=np.float32
                ),
                "title_match_score": np.array(
                    [float(title_vec @ candidate_vec)], dtype=np.float32
                ),
                "from_retrieval": np.array([retrieved], dtype=np.float32),
            }
            samples.append(
                {
                    "patient_id": oid,
                    "code": code,
                    "system": system,
                    "n_true_codes": len(true_set),
                    "n_votes": votes,
                    "n_neighbors": n_neighbors,
                    **{name: inputs[name] for name in self.features},
                    "label": int(code in true_set),
                }
            )
        return samples
