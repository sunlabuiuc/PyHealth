"""Reads and queries an ontology merged from several source vocabularies.

Author: Xiaocong Yang
Description: loader and provenance-weighted queries for a merged ontology,
    ported from the author's research code.

A merged ontology groups codes that mean the same thing in different source
vocabularies (DOID, NCIt, FMA, ...) into *concepts*, and joins the concepts
with typed edges that record which sources assert them.

PyHealth does not ship or download any merged ontology. The source
vocabularies have their own licenses, and some forbid redistribution, so point
:meth:`MergedOntology.load` at files you have the right to use.
"""

from __future__ import annotations

import heapq
import logging
from collections import defaultdict, deque
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple

import polars as pl

if TYPE_CHECKING:
    from pyhealth.graph import KnowledgeGraph

logger = logging.getLogger(__name__)

IS_A = "rdfs:subClassOf"
PART_OF = "BFO:0000050"
HAS_LOCATION = "RO:0004026"

#: Relation names for exported edges: predicate -> (child-to-parent, reverse).
RELATIONS = {
    IS_A: ("is_a", "subsumes"),
    PART_OF: ("part_of", "has_part"),
    HAS_LOCATION: ("has_location", "location_of"),
}
DIRECTIONS = ("child_to_parent", "parent_to_child")

#: File names :meth:`MergedOntology.load` expects in its folder.
CONCEPTS_FILE = "concepts.tsv.gz"
MAPPINGS_FILE = "mappings.sssom.tsv.gz"
EDGES_FILE = "edges.tsv.gz"

_REQUIRED_COLUMNS = {
    "mappings": ("subject_id", "object_id", "object_source", "object_label"),
    "edges": ("subject_id", "object_id", "predicate", "sources"),
    "concepts": ("concept_id", "preferred_label"),
}


class OntologyMember(NamedTuple):
    """One source code that belongs to a merged concept.

    Attributes:
        source: Name of the source vocabulary, e.g. ``"doid"``.
        code: The code as the source writes it, usually an IRI.
        label: The source's own label for the code.
        confidence: Confidence that the code belongs to the concept, or None
            if the mapping file gives none.

    Example:
        >>> from pyhealth.medcode import OntologyMember
        >>> OntologyMember("doid", "DOID:1", "asthma", 0.9).source
        'doid'
    """

    source: str
    code: str
    label: str | None
    confidence: float | None


def _check_columns(frame: pl.DataFrame, table: str) -> None:
    missing = [c for c in _REQUIRED_COLUMNS[table] if c not in frame.columns]
    if missing:
        raise ValueError(
            f"The {table} table is missing columns {missing}; "
            f"it has {frame.columns}."
        )


def _read_tsv(path: Path) -> pl.DataFrame:
    """Reads a (gzipped) TSV as text, skipping ``#`` comment lines.

    Quotes are ordinary characters: the files are written unquoted, and a
    label that starts with ``"`` would otherwise swallow the rows after it.
    """
    return pl.read_csv(
        path,
        separator="\t",
        quote_char=None,
        comment_prefix="#",
        infer_schema=False,
    )


def _local_code(code: str) -> str:
    """Returns the part of an IRI or CURIE that names the code itself.

    ``.../obo/DOID_2841``, ``DOID:2841`` and ``DOID_2841`` all give
    ``DOID_2841``; ``.../ontology/ICD10CM/J45.909`` gives ``J45.909``.
    """
    return code.rsplit("/", 1)[-1].rsplit("#", 1)[-1].replace(":", "_")


class MergedOntology:
    """An ontology merged from several source vocabularies.

    Answers three kinds of question:

    - **Identity**: which codes of another vocabulary mean the same thing
      (:meth:`map`, :meth:`members`).
    - **Category**: which codes fall under a concept (:meth:`kinds_of`).
    - **Location**: which diseases are located in an anatomical structure or
      one of its parts (:meth:`located_in`).

    Category and location answers are scored from provenance alone, with no
    curated reference. A source's *reliability* is how often the other sources
    that contain both ends of its is-a edges agree with those edges
    (:meth:`source_reliability`). An edge scores the noisy-OR of its sources'
    reliabilities, and an answer scores the product along its best path.

    Args:
        mappings: One row per source code, in SSSOM style: ``subject_id`` (the
            concept), ``object_id`` (the source code), ``object_source``,
            ``object_label`` and optionally ``confidence``.
        edges: One row per edge from ``subject_id`` (child) to ``object_id``
            (parent): ``predicate`` (``rdfs:subClassOf`` for is-a,
            ``BFO:0000050`` for part-of or ``RO:0004026`` for has-location),
            ``sources`` (comma-separated) and optionally ``status``. Rows
            whose ``status`` is not ``"kept"`` are dropped.
        concepts: Optional ``concept_id`` and ``preferred_label`` columns.
            Without it, a concept is labelled by its first member.
        unscored_sources: Names that appear in ``sources`` but are not
            vocabularies, such as edges placed by an LLM. They get the median
            reliability instead of one of their own.

    Raises:
        ValueError: If a table lacks a required column.

    Note:
        Merged mappings are produced by an algorithm, not by clinical coders.
        Review them before using them for coding or decision support.

    Example:
        >>> import polars as pl
        >>> from pyhealth.medcode import MergedOntology
        >>> ontology = MergedOntology(
        ...     mappings=pl.DataFrame({
        ...         "subject_id": ["C1", "C1", "C2"],
        ...         "object_id": ["DOID:1", "ICD:J45", "DOID:2"],
        ...         "object_source": ["doid", "icd10cm", "doid"],
        ...         "object_label": ["asthma", "Asthma", "lung disease"],
        ...     }),
        ...     edges=pl.DataFrame({
        ...         "subject_id": ["C1"],
        ...         "object_id": ["C2"],
        ...         "predicate": ["rdfs:subClassOf"],
        ...         "sources": ["doid"],
        ...     }),
        ... )
        >>> ontology.map("ICD:J45", source="icd10cm", target="doid")
        ['DOID:1']
        >>> ontology.kinds_of("C2", target="icd10cm")
        [('ICD:J45', 0.5)]
    """

    def __init__(
        self,
        mappings: pl.DataFrame,
        edges: pl.DataFrame,
        concepts: pl.DataFrame | None = None,
        unscored_sources: tuple[str, ...] = ("llm_placement",),
    ):
        _check_columns(mappings, "mappings")
        _check_columns(edges, "edges")
        self.unscored_sources = frozenset(unscored_sources)
        self._label: dict[str, str | None] = {}
        self._members: dict[str, list[OntologyMember]] = defaultdict(list)
        # code -> {source: concept}. Two sources may share an IRI.
        self._concepts_of: dict[str, dict[str, str]] = defaultdict(dict)
        self._local_index: dict[str, dict[str, str | None]] = {}
        if concepts is not None:
            _check_columns(concepts, "concepts")
            self._label.update(
                concepts.select("concept_id", "preferred_label").iter_rows()
            )
        self._add_mappings(mappings)

        # (child, parent, predicate) -> sources asserting the edge
        self._sources: dict[tuple[str, str, str], frozenset[str]] = {}
        self._children: dict[str, set[str]] = defaultdict(set)  # is-a only
        self._parts: dict[str, set[str]] = defaultdict(set)  # is-a and part-of
        self._located: dict[str, set[str]] = defaultdict(set)
        self._add_edges(edges)
        self._reliability: dict[str, float] | None = None
        self._median_reliability = 0.5

    def _add_mappings(self, mappings: pl.DataFrame) -> None:
        if "confidence" in mappings.columns:
            confidence = pl.col("confidence").cast(pl.Float64)
        else:
            confidence = pl.lit(None, dtype=pl.Float64).alias("confidence")
        rows = mappings.select(
            "subject_id", "object_source", "object_id", "object_label", confidence
        )
        for concept, source, code, label, score in rows.iter_rows():
            self._members[concept].append(OntologyMember(source, code, label, score))
            self._concepts_of[code][source] = concept
            self._label.setdefault(concept, label)

    def _add_edges(self, edges: pl.DataFrame) -> None:
        if "status" in edges.columns:
            edges = edges.filter(pl.col("status") == "kept")
        unknown = set(edges["predicate"].unique()) - set(RELATIONS)
        if unknown:
            logger.warning("Ignoring edges with unknown predicates: %s", unknown)
        rows = edges.select("subject_id", "object_id", "predicate", "sources")
        for child, parent, predicate, sources in rows.iter_rows():
            if predicate not in RELATIONS:
                continue
            names = frozenset(s for s in (sources or "").split(",") if s)
            key = (child, parent, predicate)
            self._sources[key] = self._sources.get(key, frozenset()) | names
            if predicate == HAS_LOCATION:
                self._located[parent].add(child)
                continue
            self._parts[parent].add(child)
            if predicate == IS_A:
                self._children[parent].add(child)

    @classmethod
    def load(cls, root: str | Path, **kwargs) -> MergedOntology:
        """Reads a merged ontology from a local folder.

        The folder holds three gzipped, tab-separated files:
        ``mappings.sssom.tsv.gz``, ``edges.tsv.gz`` and (optional)
        ``concepts.tsv.gz``. Their columns are those of the constructor's
        arguments; other columns are ignored.

        Args:
            root: The folder.
            **kwargs: Passed to the constructor.

        Returns:
            The ontology.

        Raises:
            FileNotFoundError: If the folder, the mappings or the edges are
                missing.

        Example:
            >>> from pyhealth.medcode import MergedOntology
            >>> MergedOntology.load("~/data/merged")  # doctest: +SKIP
        """
        root = Path(root).expanduser()
        for name in (MAPPINGS_FILE, EDGES_FILE):
            if not (root / name).is_file():
                raise FileNotFoundError(
                    f"{name} not found in {root}. PyHealth does not download "
                    "merged ontologies; put the files there first."
                )
        concepts = root / CONCEPTS_FILE
        return cls(
            mappings=_read_tsv(root / MAPPINGS_FILE),
            edges=_read_tsv(root / EDGES_FILE),
            concepts=_read_tsv(concepts) if concepts.is_file() else None,
            **kwargs,
        )

    def __repr__(self) -> str:
        return (
            f"MergedOntology(concepts={len(self)}, "
            f"codes={sum(map(len, self._members.values()))}, "
            f"edges={len(self._sources)})"
        )

    def __len__(self) -> int:
        """Number of concepts."""
        return len(self._label)

    def __contains__(self, concept: str) -> bool:
        return concept in self._label

    # --- identity

    def _local_codes(self, source: str) -> dict[str, str | None]:
        """Maps a source's codes without their IRI prefix to concepts."""
        if source not in self._local_index:
            index: dict[str, str | None] = {}
            for code, by_source in self._concepts_of.items():
                if source in by_source:
                    local, concept = _local_code(code), by_source[source]
                    # None marks a short form that two concepts share
                    same = index.get(local, concept) == concept
                    index[local] = concept if same else None
            self._local_index[source] = index
        return self._local_index[source]

    def concept_of(self, code: str, source: str | None = None) -> str | None:
        """Finds the concept a code belongs to.

        Args:
            code: A source code, or a concept id if ``source`` is not given.
                With ``source``, the code may leave out its IRI prefix:
                ``"J45.909"`` or ``"DOID:2841"``. ICD codes need their dot;
                use ``ICD10CM.standardize`` to add it.
            source: The vocabulary the code comes from.

        Returns:
            The concept id, or None if the code is unknown.

        Raises:
            ValueError: If ``source`` is not given and the code belongs to
                different concepts in different sources.
        """
        if source is not None:
            by_source = self._concepts_of.get(code, {})
            if source in by_source:
                return by_source[source]
            return self._local_codes(source).get(_local_code(code))
        if code in self._label:
            return code
        found = self._concepts_of.get(code, {})
        if len(set(found.values())) > 1:
            raise ValueError(
                f"{code!r} belongs to different concepts in {sorted(found)}; "
                "pass source= to choose one."
            )
        return next(iter(found.values()), None)

    def label(self, concept: str) -> str | None:
        """Returns the preferred label of a concept, or None if unknown."""
        return self._label.get(concept)

    def members(
        self, concept: str, source: str | None = None
    ) -> list[OntologyMember]:
        """Lists the source codes merged into a concept.

        Args:
            concept: Concept id.
            source: Keep only this vocabulary's codes.

        Returns:
            The members, in file order. Empty for an unknown concept.
        """
        return [
            member
            for member in self._members.get(concept, ())
            if source is None or member.source == source
        ]

    def map(self, code: str, source: str, target: str) -> list[str]:
        """Maps a code to the codes of another vocabulary with the same meaning.

        Args:
            code: Source code, with or without its IRI prefix.
            source: Vocabulary of ``code``.
            target: Vocabulary to map to.

        Returns:
            Target codes. Empty if the code is unknown or its concept has no
            member in ``target``.
        """
        concept = self.concept_of(code, source)
        if concept is None:
            return []
        return [member.code for member in self.members(concept, target)]

    # --- provenance scores

    def source_reliability(self) -> dict[str, float]:
        """Scores each source by how often the other sources confirm it.

        An is-a edge of a source is checked when another source has codes in
        both of its concepts. It is confirmed when that other source also
        places the child under the parent, directly or through other concepts.

        Computed on first use and kept in memory.

        Returns:
            The share of checked edges that were confirmed, per source.
            Sources with no checked edge are left out; their edges use the
            median of the others (0.5 if there are none).
        """
        if self._reliability is not None:
            return dict(self._reliability)
        parents: dict[str, dict[str, set[str]]] = defaultdict(
            lambda: defaultdict(set)
        )
        is_a = {k: s for k, s in self._sources.items() if k[2] == IS_A}
        for (child, parent, _), sources in is_a.items():
            for source in sources:
                parents[source][child].add(parent)
        ancestors: dict[tuple[str, str], set[str]] = {}

        def ancestors_in(source: str, concept: str) -> set[str]:
            key = (source, concept)
            if key not in ancestors:
                seen: set[str] = set()
                queue = deque(parents[source].get(concept, ()))
                while queue:
                    node = queue.popleft()
                    if node not in seen:
                        seen.add(node)
                        queue.extend(parents[source].get(node, ()))
                ancestors[key] = seen
            return ancestors[key]

        contains = {
            concept: {member.source for member in members}
            for concept, members in self._members.items()
        }
        checked: dict[str, int] = defaultdict(int)
        confirmed: dict[str, int] = defaultdict(int)
        for (child, parent, _), sources in is_a.items():
            shared = contains.get(child, set()) & contains.get(parent, set())
            for source in sources - self.unscored_sources:
                others = [s for s in shared - {source} if s in parents]
                if others:
                    checked[source] += 1
                    confirmed[source] += any(
                        parent in ancestors_in(other, child) for other in others
                    )
        self._reliability = {s: confirmed[s] / n for s, n in checked.items()}
        ranked = sorted(self._reliability.values())
        if ranked:
            self._median_reliability = ranked[len(ranked) // 2]
        return dict(self._reliability)

    def edge_score(self, child: str, parent: str, predicate: str = IS_A) -> float:
        """Scores an edge by the noisy-OR of its sources' reliabilities.

        Args:
            child: Child concept id.
            parent: Parent concept id.
            predicate: Edge type.

        Returns:
            A score in [0, 1]; 0 if there is no such edge.
        """
        sources = self._sources.get((child, parent, predicate))
        if sources is None:
            return 0.0
        if self._reliability is None:
            self.source_reliability()
        missed = 1.0
        for source in sources:
            missed *= 1 - self._reliability.get(source, self._median_reliability)
        return 1 - missed

    # --- queries

    def _step(
        self, child: str, parent: str, predicates: tuple[str, ...], weighted: bool
    ) -> float:
        if not weighted:
            return 1.0
        return max(self.edge_score(child, parent, p) for p in predicates)

    def _best_paths(
        self, start: str, from_structure: bool, weighted: bool
    ) -> dict[str, float]:
        """Best path score from ``start`` to every concept below it.

        Best-first search over (concept, in_structure) states. While in the
        structure, a path may go down is-a and part-of edges or cross once to
        a disease located there; after that it follows is-a only.
        """
        best: dict[str, float] = {}
        heap = [(-1.0, start, from_structure)]
        done = set()
        while heap:
            negative, concept, in_structure = heapq.heappop(heap)
            if (concept, in_structure) in done:
                continue
            done.add((concept, in_structure))
            score = -negative
            if in_structure:
                steps = [(c, False, 1.0) for c in self._located.get(concept, ())]
                steps += [
                    (c, True, self._step(c, concept, (IS_A, PART_OF), weighted))
                    for c in self._parts.get(concept, ())
                ]
            else:
                best[concept] = score
                steps = [
                    (c, False, self._step(c, concept, (IS_A,), weighted))
                    for c in self._children.get(concept, ())
                ]
            for child, state, step in steps:
                if step > 0 and (child, state) not in done:
                    heapq.heappush(heap, (-score * step, child, state))
        return best

    def _query(
        self,
        concept: str,
        target: str | None,
        min_score: float,
        weighted: bool,
        from_structure: bool,
    ) -> list[tuple[str, float]]:
        if concept not in self._label:
            raise KeyError(
                f"Unknown concept {concept!r}. Use concept_of() to find the "
                "concept of a source code."
            )
        found: dict[str, float] = {}
        paths = self._best_paths(concept, from_structure, weighted)
        for reached, score in paths.items():
            if score >= min_score:
                for member in self.members(reached, target):
                    found[member.code] = max(found.get(member.code, 0.0), score)
        return sorted(found.items(), key=lambda item: (-item[1], item[0]))

    def kinds_of(
        self,
        concept: str,
        target: str | None = None,
        min_score: float = 0.25,
        weighted: bool = True,
    ) -> list[tuple[str, float]]:
        """Lists the codes in a concept and in everything below it by is-a.

        Args:
            concept: Concept id.
            target: Keep only this vocabulary's codes.
            min_score: Drop answers scoring below this. 0 keeps every
                reachable code.
            weighted: If False, every edge scores 1, so the result is plain
                reachability.

        Returns:
            ``(code, score)`` pairs, best first. Codes of the concept itself
            score 1.

        Raises:
            KeyError: If the concept is unknown.
        """
        return self._query(concept, target, min_score, weighted, False)

    def located_in(
        self,
        concept: str,
        target: str | None = None,
        min_score: float = 0.25,
        weighted: bool = True,
    ) -> list[tuple[str, float]]:
        """Lists the codes of diseases located in an anatomical structure.

        Includes diseases of the structure's parts and kinds, and the kinds of
        those diseases.

        Args:
            concept: Concept id of the structure.
            target: Keep only this vocabulary's codes.
            min_score: Drop answers scoring below this. 0 keeps every
                reachable code.
            weighted: If False, every edge scores 1.

        Returns:
            ``(code, score)`` pairs, best first.

        Raises:
            KeyError: If the concept is unknown.
        """
        return self._query(concept, target, min_score, weighted, True)

    # --- export

    def to_triples(
        self, direction: str = "child_to_parent"
    ) -> list[tuple[str, str, str]]:
        """Returns the edges as ``(head, relation, tail)`` concept-id triples.

        Args:
            direction: ``"child_to_parent"`` gives ``is_a``, ``part_of`` and
                ``has_location``; ``"parent_to_child"`` gives ``subsumes``,
                ``has_part`` and ``location_of``.

        Returns:
            One triple per edge, sorted.

        Raises:
            ValueError: If ``direction`` is unknown.
        """
        if direction not in DIRECTIONS:
            raise ValueError(
                f"direction must be one of {DIRECTIONS}, got {direction!r}."
            )
        if direction == "child_to_parent":
            return sorted((c, RELATIONS[p][0], q) for c, q, p in self._sources)
        return sorted((q, RELATIONS[p][1], c) for c, q, p in self._sources)

    def to_knowledge_graph(
        self, direction: str = "parent_to_child"
    ) -> KnowledgeGraph:
        """Returns the edges as a :class:`pyhealth.graph.KnowledgeGraph`.

        Entities are concept ids, so map a patient's codes with
        :meth:`concept_of` first. As for
        :meth:`pyhealth.medcode.OMOPConditionHierarchy.to_knowledge_graph`,
        the default direction lets ``GraphProcessor`` reach the ancestors of
        the seed concepts.

        Args:
            direction: See :meth:`to_triples`.

        Returns:
            A new ``KnowledgeGraph``. Concepts without edges are included.

        Raises:
            ValueError: If the ontology has no edges.
        """
        from pyhealth.graph import KnowledgeGraph

        triples = self.to_triples(direction)
        if not triples:
            raise ValueError("The ontology has no edges to export.")
        entities = set(self._label)
        for head, _, tail in triples:
            entities.update((head, tail))
        column = DIRECTIONS.index(direction)
        relations = sorted(names[column] for names in RELATIONS.values())
        return KnowledgeGraph(
            triples=triples,
            entity2id={entity: i for i, entity in enumerate(sorted(entities))},
            relation2id={name: i for i, name in enumerate(relations)},
        )
