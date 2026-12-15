"""Seizure onset zone localization from single-pulse electrical stimulation.

Author: Brandon Moretti

Each patient of the CCEP ECoG dataset (OpenNeuro ds004080) was stimulated
with single pulses between neighbouring pairs of ECoG electrodes
(single-pulse electrical stimulation, SPES) while the other electrodes were
recorded. This task recreates the set-up of Norris et al. (2024): the
evoked responses are averaged over the repeated trials of each stimulated
pair, and the model decides from these responses whether an electrode is in
the clinically determined seizure onset zone (SOZ).

Two ways of looking at the same responses are possible:

- **divergent**: a sample is a stimulated electrode, and its tokens are the
  responses that stimulating it evokes in the other electrodes (outward);
- **convergent**: a sample is a recording electrode, and its tokens are its
  responses to the stimulation of the other electrodes (inward).

``paradigm="combined"`` concatenates both token sets of an electrode. Both
are restricted to electrodes that were stimulated, so that the paradigms
describe the same electrodes and can be compared.

References:
    - Norris, J., Chari, A., van Blooijs, D., Cooray, G., Tisdall, M.,
      Friston, K., Rosch, R. Localising the Seizure Onset Zone from
      Single-Pulse Electrical Stimulation Responses with a CNN
      Transformer. Proceedings of Machine Learning Research 252, 2024.
    - van Blooijs, D. et al. CCEP ECoG dataset across age 4-51. Nature
      Neuroscience, 2023. https://doi.org/10.18112/openneuro.ds004080.v1.2.4
"""

import hashlib
import logging
import math
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from pyhealth.tasks import BaseTask

logger = logging.getLogger(__name__)

CCEP_PARADIGMS: tuple[str, ...] = ("divergent", "convergent", "combined")
CCEP_STIM_MEMBERS: tuple[str, ...] = ("either", "first")
CCEP_FILTERS: dict[str, tuple[float | None, float | None]] = {
    "paper": (1.0, 150.0),
    "nolp": (1.0, None),
}
"""Cached filter variants: ``(high-pass Hz, low-pass Hz)``, None = off. ``paper``
is the 1-150 Hz band-pass of Norris et al. (2024); ``nolp`` keeps only the
1 Hz high-pass, which avoids the ~170 Hz ringing that the 150 Hz low-pass
leaves right after the stimulation artefact."""

STIM_TYPE = "electrical_stimulation"
ARTEFACT_TYPE = "artefact"
BASE_START_S, BASE_END_S = -1.0, -0.1  # baseline window, Norris et al. App. B
POST_START_S, POST_END_S = 0.009, 1.0  # response window, Norris et al. App. B
SPES_TASK = "SPESclin"

_EMPTY = {"", "nan", "none", "n/a"}


def cache_file_name(
    subject: str, session: str, variant: str, keep_bad: bool = False
) -> str:
    """Name of the cached trial averages of one session.

    ``keep_bad`` changes the stored averages (channels marked bad are NaN by
    default), so a cache built with it gets its own name and is never mixed up
    with one built without it.

    Args:
        subject: Participant id, for example ``"sub-ccepAgeUMCU45"``.
        session: Session id, for example ``"ses-1"``.
        variant: Key of ``CCEP_FILTERS``.
        keep_bad: Whether the averages keep the channels marked bad.

    Returns:
        ``"<subject>_<session>_spes_avg_<variant>.npz"``, with
        ``"_keepbad"`` before the extension when ``keep_bad`` is true.

    Examples:
        >>> cache_file_name("sub-ccepAgeUMCU45", "ses-1", "paper")
        'sub-ccepAgeUMCU45_ses-1_spes_avg_paper.npz'
        >>> cache_file_name("sub-ccepAgeUMCU45", "ses-1", "paper", keep_bad=True)
        'sub-ccepAgeUMCU45_ses-1_spes_avg_paper_keepbad.npz'
    """
    suffix = "_keepbad" if keep_bad else ""
    return f"{subject}_{session}_spes_avg_{variant}{suffix}.npz"


def default_cache_dir(root: str | Path) -> Path:
    """Default folder of the cached trial averages for one dataset root.

    Args:
        root: BIDS root of the dataset.

    Returns:
        ``~/.cache/pyhealth/ccep_ecog/<hash of root>/spes_avg``.

    Examples:
        >>> default_cache_dir("/data/ds004080").name
        'spes_avg'
    """
    resolved = str(Path(root).expanduser().resolve())
    digest = hashlib.sha256(resolved.encode("utf-8")).hexdigest()[:16]
    return Path.home() / ".cache" / "pyhealth" / "ccep_ecog" / digest / "spes_avg"


def _read_raw(vhdr: Path, channels: list[str], l_freq, h_freq):
    """Read, pick and filter one BrainVision recording with MNE.

    Args:
        vhdr: Path to the ``.vhdr`` header (the ``.eeg`` and ``.vmrk`` files
            must be next to it).
        channels: Channels to keep, in this order.
        l_freq: High-pass edge in Hz, or None.
        h_freq: Low-pass edge in Hz, or None.

    Returns:
        ``(data, sfreq)``: float array ``(channels, samples)`` in volts and
        the sampling rate in Hz.
    """
    import mne  # imported here: only needed to build a cache

    raw = mne.io.read_raw_brainvision(vhdr, preload=False, verbose="ERROR")
    raw.pick(channels)
    raw.reorder_channels(channels)
    raw.load_data(verbose="ERROR")
    if l_freq is not None or h_freq is not None:
        # zero-phase FIR on the continuous data, then epoching, as in the paper
        raw.filter(l_freq, h_freq, verbose="ERROR")
    return raw.get_data(), float(raw.info["sfreq"])


def _sidecar_table(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)


def _is_file(path: Any) -> bool:
    """True when ``path`` is a non-empty string naming an existing file."""
    text = str(path or "").strip()
    return bool(text) and Path(text).is_file()


def _usable_runs(runs: list[dict[str, str]]) -> list[dict[str, str]]:
    """Runs whose recording and ``channels.tsv`` and ``events.tsv`` exist.

    The dataset index leaves a path empty when the file is missing. A run
    without a recording is dropped silently (the ``.eeg`` files are often only
    partly downloaded); a run without one of its two sidecar files is dropped
    with a warning.
    """
    usable = []
    for run in runs:
        if not Path(run["signal_file"]).with_suffix(".eeg").exists():
            continue
        missing = [
            name
            for name in ("channels_file", "events_file")
            if not _is_file(run.get(name))
        ]
        if missing:
            logger.warning(
                "Skipping %s: missing %s.", run["signal_file"], " and ".join(missing)
            )
            continue
        usable.append(run)
    return usable


def build_session_cache(
    runs: list[dict[str, str]],
    electrodes_file: str | Path,
    out_file: str | Path,
    l_freq: float | None = 1.0,
    h_freq: float | None = 150.0,
    keep_bad: bool = False,
) -> Path | None:
    """Average the SPES trials of one session per stimulated pair.

    For every run this reads the recording, filters it, cuts a window of
    -1 s to +1 s around each ``electrical_stimulation`` event, drops trials
    that touch an ``artefact`` event or leave the recording, subtracts the
    mean of -1.0 to -0.1 s, discards the first 9 ms (stimulation artefact)
    and averages the trials of each pair over all runs (Norris et al. 2024,
    Section 4.3 and Appendix B).

    Choices the paper leaves open: channels that ``channels.tsv`` marks bad
    are stored as NaN (unless ``keep_bad``), a pair is keyed by the string
    written in ``events.tsv`` (``"F63-F62"`` and ``"F62-F63"`` would be
    different pairs), and the distance of a channel to a pair is the
    distance to its nearest member. The exclusion of nearby channels is not
    applied here: ``min_dist_mm`` is stored so the task can choose a radius.

    Args:
        runs: One dict per run with ``signal_file`` (``.vhdr``),
            ``channels_file`` and ``events_file``. Runs whose ``.eeg`` file
            is missing are skipped, and so are runs whose ``channels.tsv`` or
            ``events.tsv`` is missing (with a warning).
        electrodes_file: ``electrodes.tsv`` of the session (``name``, ``x``,
            ``y``, ``z``, ``soz``, ``resected``). When it is missing, no
            cache is built.
        out_file: Path of the ``.npz`` file to write.
        l_freq: High-pass edge in Hz, or None.
        h_freq: Low-pass edge in Hz, or None.
        keep_bad: Keep channels marked bad.

    Returns:
        ``out_file``, or None when no run has its files and a usable trial,
        or when ``electrodes.tsv`` is missing.

    Raises:
        RuntimeError: If the ECoG channels of two runs differ.

    Examples:
        >>> build_session_cache(  # doctest: +SKIP
        ...     [{"signal_file": "a_ieeg.vhdr", "channels_file": "a_channels.tsv",
        ...       "events_file": "a_events.tsv"}],
        ...     "electrodes.tsv", "cache/sub-x_ses-1_spes_avg_paper.npz")
    """
    if not _is_file(electrodes_file):
        logger.warning("Skipping the session: electrodes.tsv is missing.")
        return None
    electrodes = _sidecar_table(electrodes_file).drop_duplicates("name")
    electrodes = electrodes.set_index("name")
    runs = _usable_runs(runs)
    if not runs:
        return None

    first = _sidecar_table(runs[0]["channels_file"])
    universe = first.loc[first["type"].str.upper() == "ECOG", "name"].tolist()
    n_ch = len(universe)
    acc: dict[str, dict[str, Any]] = {}
    fs, n_t, k0 = 0, 0, 0

    for run in runs:
        channels = _sidecar_table(run["channels_file"])
        ecog = channels[channels["type"].str.upper() == "ECOG"]
        if ecog["name"].tolist() != universe:
            raise RuntimeError(
                f"{run['signal_file']}: ECoG channels differ from the first run"
            )
        valid = (
            np.ones(n_ch, bool)
            if keep_bad
            else (ecog["status"].str.lower() == "good").to_numpy()
        )
        events = _sidecar_table(run["events_file"])
        stim = events[events["trial_type"] == STIM_TYPE]
        if stim.empty:
            continue
        art = events[events["trial_type"] == ARTEFACT_TYPE]
        art_iv = list(
            zip(art["onset"].astype(float), (art["onset"].astype(float)
                + art["duration"].astype(float)))
        )

        data, sfreq = _read_raw(Path(run["signal_file"]), universe, l_freq, h_freq)
        fs = round(sfreq)
        pre = round(-BASE_START_S * fs)
        post = round(POST_END_S * fs)
        # first sample >= 9 ms (the rounding guards against float error)
        k0 = math.ceil(round(POST_START_S * fs, 6))
        n_base = round((BASE_END_S - BASE_START_S) * fs)
        n_t = post - k0

        for _, row in stim.iterrows():
            site = row["electrical_stimulation_site"].strip()
            if site.lower() in _EMPTY:
                continue
            start = round(float(row["onset"]) * fs)
            a, b = start - pre, start + post
            if a < 0 or b > data.shape[1]:
                continue
            # a trial whose window touches an artefact event is dropped
            if any(lo < b / fs and hi > a / fs for lo, hi in art_iv):
                continue
            seg = data[:, a:b] * 1e6  # volts -> microvolts
            resp = seg[:, pre + k0 :] - seg[:, :n_base].mean(axis=1, keepdims=True)
            slot = acc.setdefault(
                site,
                {"sum": np.zeros((n_ch, n_t)), "cnt": np.zeros(n_ch, int), "n": 0},
            )
            slot["sum"][valid] += resp[valid]
            slot["cnt"][valid] += 1
            slot["n"] += 1
        del data

    if not acc:
        return None

    pairs = sorted(acc)
    avg = np.stack(
        [
            np.where(
                acc[p]["cnt"][:, None] > 0,
                acc[p]["sum"] / np.maximum(acc[p]["cnt"], 1)[:, None],
                np.nan,
            )
            for p in pairs
        ]
    ).astype(np.float32)
    n_trials = np.array([acc[p]["n"] for p in pairs])
    n_trials_ch = np.stack([acc[p]["cnt"] for p in pairs])

    xyz = (
        electrodes.reindex(universe)[["x", "y", "z"]]
        .apply(pd.to_numeric, errors="coerce")
        .to_numpy(float)
    )
    min_dist = np.full((len(pairs), n_ch), np.nan, np.float32)
    for i, pair in enumerate(pairs):
        dists = []
        for member in pair.split("-"):
            if member in electrodes.index:
                pos = (
                    pd.to_numeric(electrodes.loc[member, ["x", "y", "z"]], errors="coerce")
                    .to_numpy(float)
                )
                dists.append(np.linalg.norm(xyz - pos, axis=1))
        if dists:
            min_dist[i] = np.nanmin(np.stack(dists), axis=0)

    universe_set = set(universe)
    pair_all_ecog = np.array([all(m in universe_set for m in p.split("-")) for p in pairs])
    marks = electrodes.reindex(universe)
    soz = marks["soz"].astype(str).str.lower().eq("yes").to_numpy()
    resected = marks["resected"].astype(str).str.lower().eq("yes").to_numpy()
    time_s = (np.arange(avg.shape[2]) + k0) / fs

    out_file = Path(out_file)
    out_file.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_file,
        avg=avg,
        n_trials=n_trials,
        n_trials_per_channel=n_trials_ch,
        pairs=np.array(pairs),
        pair_all_ecog=pair_all_ecog,
        channels=np.array(universe),
        soz=soz,
        resected=resected,
        xyz=xyz.astype(np.float32),
        min_dist_mm=min_dist,
        time_s=time_s.astype(np.float32),
        sfreq=fs,
        l_freq=np.nan if l_freq is None else l_freq,
        h_freq=np.nan if h_freq is None else h_freq,
    )
    return out_file


def stimulated_responses(
    cache: Any,
    stim_member: str = "either",
    min_trials: int = 1,
    exclude_mm: float = 13.0,
    include_depth_pairs: bool = False,
) -> tuple[list[int], np.ndarray]:
    """Collect, for every stimulated ECoG electrode, its responses everywhere.

    A pair stimulates two electrodes. ``stim_member="either"`` credits the
    responses of a pair to both of its members, ``"first"`` only to the
    first one named in ``events.tsv``. When an electrode belongs to several
    pairs, its responses are averaged, weighted by the number of trials.
    Before that, responses of channels within ``exclude_mm`` of a pair are
    set aside (Norris et al. 2024 drop electrodes within 13 mm of the
    stimulated electrode), as are responses with fewer than ``min_trials``
    trials. A channel whose distance to a pair is unknown (missing
    coordinates) is kept.

    Args:
        cache: Loaded ``.npz`` of :func:`build_session_cache`.
        stim_member: ``"either"`` or ``"first"``.
        min_trials: Smallest number of trials of a pair at a channel.
        exclude_mm: Radius in millimetres; None disables the exclusion.
        include_depth_pairs: Also use pairs with a member that is not an
            ECoG channel (for example a depth electrode).

    Returns:
        ``(electrodes, responses)``: indices into ``cache["channels"]`` of
        the stimulated electrodes, and an array ``(electrodes, channels,
        time)`` of float32 responses, NaN where there is none.

    Raises:
        ValueError: If ``stim_member`` is unknown.

    Examples:
        >>> import numpy as np
        >>> cache = {"channels": np.array(["A", "B", "C"]),
        ...          "pairs": np.array(["A-B"]), "pair_all_ecog": np.array([True]),
        ...          "avg": np.ones((1, 3, 4), np.float32),
        ...          "n_trials_per_channel": np.full((1, 3), 5),
        ...          "min_dist_mm": np.array([[0.0, 0.0, 30.0]])}
        >>> electrodes, responses = stimulated_responses(cache)
        >>> electrodes, responses.shape
        ([0, 1], (2, 3, 4))
    """
    if stim_member not in CCEP_STIM_MEMBERS:
        raise ValueError(f"stim_member must be one of {CCEP_STIM_MEMBERS}.")
    channels = [str(c) for c in cache["channels"]]
    index = {c: i for i, c in enumerate(channels)}
    avg, counts, dist = cache["avg"], cache["n_trials_per_channel"], cache["min_dist_mm"]
    total = {}  # electrode index -> [weighted sum (C, T), weights (C,)]
    for p, pair in enumerate(cache["pairs"]):
        if not include_depth_pairs and not bool(cache["pair_all_ecog"][p]):
            continue
        members = str(pair).split("-")
        members = members[:1] if stim_member == "first" else members
        weights = np.where(counts[p] >= min_trials, counts[p], 0).astype(float)
        if exclude_mm is not None:
            weights[dist[p] <= exclude_mm] = 0.0
        weights[~np.isfinite(avg[p, :, 0])] = 0.0
        response = np.where(weights[:, None] > 0, avg[p], 0.0) * weights[:, None]
        for member in members:
            if member not in index:
                continue
            slot = total.setdefault(
                index[member],
                [np.zeros(avg.shape[1:], float), np.zeros(avg.shape[1], float)],
            )
            slot[0] += response
            slot[1] += weights
    electrodes = sorted(total)
    out = np.full((len(electrodes), *avg.shape[1:]), np.nan, np.float32)
    for k, e in enumerate(electrodes):
        wsum, w = total[e]
        ok = w > 0
        out[k, ok] = wsum[ok] / w[ok, None]
    return electrodes, out


def _pad(rows: np.ndarray, counts: np.ndarray, max_tokens: int):
    """Pad ``rows`` to ``max_tokens`` tokens; keep the best-sampled ones if too many."""
    if len(rows) > max_tokens:
        keep = np.sort(np.argsort(-counts, kind="stable")[:max_tokens])
        rows = rows[keep]
    signal = np.zeros((max_tokens, rows.shape[1]), np.float32)
    mask = np.zeros(max_tokens, np.float32)
    signal[: len(rows)] = rows
    mask[: len(rows)] = 1.0
    return signal, mask


class SPESSOZLocalization(BaseTask):
    """Seizure onset zone localization from single-pulse stimulation responses.

    Runs on :class:`~pyhealth.datasets.CCEPECoGDataset`. For each session of
    a patient this task:

    1. loads the trial-averaged responses of the session from the cache,
       building them from the raw recordings the first time (see
       :func:`build_session_cache`)
    2. credits the responses of each stimulated pair to its electrodes
       (``stim_member``) and sets aside responses within ``exclude_mm`` of
       the stimulation or with fewer than ``min_trials`` trials
    3. builds one sample per stimulated ECoG electrode, with tokens chosen
       by ``paradigm``, padded to ``max_tokens``

    Patients without any stimulated ECoG electrode in the seizure onset zone
    are skipped: their labels are all 0 and cannot be told from a missing
    annotation.

    Labels: an electrode is 1 when ``soz`` is ``yes`` in ``electrodes.tsv``.
    This is the clinically determined seizure onset zone, not a verified
    epileptogenic zone. The ``resected`` mark is never used: it describes
    the surgery itself.

    Samples of one patient share their responses, so splitting by sample
    leaks: split by patient.

    Each sample contains:

    - ``signal``: float32 array ``(max_tokens, time)``, trial-averaged
      response in microvolts, 0 in the padding; 2029 samples from 9 ms to
      1 s at 2048 Hz
    - ``channel_mask``: float32 array ``(max_tokens,)``, 1 for a token and 0
      for padding; ``combined`` lists the divergent tokens first
    - ``label``: 1 if the electrode is in the seizure onset zone, else 0
    - ``electrode``: name of the electrode
    - ``session``: BIDS session id
    - ``n_tokens``: number of tokens before padding

    The signal is not standardised: the paper uses statistics of the
    training patients only, so do that in the training loop.

    Args:
        paradigm: One of ``CCEP_PARADIGMS``.
        filter_variant: ``"paper"`` (1-150 Hz) or ``"nolp"`` (1 Hz
            high-pass only).
        stim_member: ``"either"`` or ``"first"``; which member of a pair an
            electrode must be to receive its responses. The paper does not
            say.
        min_trials: Smallest number of trials of a pair at a channel.
        exclude_mm: Radius of the exclusion around the stimulation, in
            millimetres of the MNI coordinates (13 in the paper), or None.
            With None nothing is excluded: a ``convergent`` or ``combined``
            sample then also holds the response of the electrode to the
            stimulation of a pair it belongs to, which is mostly artefact.
        include_depth_pairs: Also use pairs with a depth-electrode member.
        max_tokens: Padded number of tokens; defaults to 128 (256 for
            ``combined``). Electrodes with more tokens keep those with the
            most trials.
        cache_dir: Folder of the cached averages; defaults to
            :func:`default_cache_dir` of the dataset root. A cache that exists
            is reused as it is, also when it was built while some ``.eeg``
            files were missing: delete the ``.npz`` file to rebuild it.
        keep_bad: Keep channels marked bad when a cache is built. The caches
            of the two settings have different file names.

    Raises:
        ValueError: If an option is unknown or a number is not positive.

    Examples:
        >>> from pyhealth.datasets import CCEPECoGDataset
        >>> from pyhealth.tasks import SPESSOZLocalization
        >>> dataset = CCEPECoGDataset(root="/path/to/ds004080")
        >>> task = SPESSOZLocalization(paradigm="divergent")
        >>> samples = dataset.set_task(task)
        >>> samples[0]["signal"].shape
        torch.Size([128, 2029])
    """

    task_name: str = "SPESSOZLocalization"
    input_schema: ClassVar[dict[str, str]] = {
        "signal": "tensor",
        "channel_mask": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        paradigm: str = "divergent",
        filter_variant: str = "paper",
        stim_member: str = "either",
        min_trials: int = 1,
        exclude_mm: float | None = 13.0,
        include_depth_pairs: bool = False,
        max_tokens: int | None = None,
        cache_dir: str | None = None,
        keep_bad: bool = False,
    ) -> None:
        super().__init__()
        if paradigm not in CCEP_PARADIGMS:
            raise ValueError(f"paradigm must be one of {CCEP_PARADIGMS}, got {paradigm}.")
        if filter_variant not in CCEP_FILTERS:
            raise ValueError(
                f"filter_variant must be one of {tuple(CCEP_FILTERS)}, got "
                f"{filter_variant}."
            )
        if stim_member not in CCEP_STIM_MEMBERS:
            raise ValueError(
                f"stim_member must be one of {CCEP_STIM_MEMBERS}, got {stim_member}."
            )
        if int(min_trials) < 1:
            raise ValueError(f"min_trials must be at least 1, got {min_trials}.")
        if exclude_mm is not None and not exclude_mm >= 0:
            raise ValueError(f"exclude_mm must be >= 0 or None, got {exclude_mm}.")
        if max_tokens is None:
            max_tokens = 256 if paradigm == "combined" else 128
        if int(max_tokens) < 1:
            raise ValueError(f"max_tokens must be at least 1, got {max_tokens}.")
        self.paradigm = paradigm
        self.filter_variant = filter_variant
        self.stim_member = stim_member
        self.min_trials = int(min_trials)
        self.exclude_mm = None if exclude_mm is None else float(exclude_mm)
        self.include_depth_pairs = bool(include_depth_pairs)
        self.max_tokens = int(max_tokens)
        self.cache_dir = None if cache_dir is None else Path(cache_dir)
        self.keep_bad = bool(keep_bad)

    def _load_cache(self, patient_id: str, session: str, runs: list[dict[str, str]]):
        """Load the trial averages of one session, building them if needed."""
        root = Path(runs[0]["signal_file"]).parents[3]
        cache_dir = self.cache_dir or default_cache_dir(root)
        path = cache_dir / cache_file_name(
            patient_id, session, self.filter_variant, self.keep_bad
        )
        if not path.exists():
            l_freq, h_freq = CCEP_FILTERS[self.filter_variant]
            logger.info("Building %s (slow the first time)", path)
            electrodes_file = next(
                (r["electrodes_file"] for r in runs if r["electrodes_file"]), ""
            )
            built = build_session_cache(
                runs,
                electrodes_file,
                path,
                l_freq=l_freq,
                h_freq=h_freq,
                keep_bad=self.keep_bad,
            )
            if built is None:
                logger.warning(
                    "Skipping %s %s: no recording with a usable stimulation "
                    "trial (is the .eeg file downloaded?).",
                    patient_id,
                    session,
                )
                return None
        return np.load(path)

    def samples_from_cache(
        self, patient_id: str, session: str, cache: Any
    ) -> list[dict[str, Any]]:
        """Turn the trial averages of one session into samples.

        Args:
            patient_id: Participant id.
            session: Session id.
            cache: Loaded ``.npz`` of :func:`build_session_cache`.

        Returns:
            One sample per stimulated ECoG electrode that has at least one
            token; empty when no stimulated electrode is in the seizure
            onset zone.

        Examples:
            >>> task = SPESSOZLocalization()
            >>> task.samples_from_cache("sub-x", "ses-1", cache)  # doctest: +SKIP
        """
        electrodes, resp = stimulated_responses(
            cache,
            self.stim_member,
            self.min_trials,
            self.exclude_mm,
            self.include_depth_pairs,
        )
        channels = [str(c) for c in cache["channels"]]
        soz = np.asarray(cache["soz"], bool)
        if not any(soz[e] for e in electrodes):
            return []
        present = np.isfinite(resp[:, :, 0])  # (stimulated, channels)
        counts = np.asarray(cache["n_trials_per_channel"])
        pair_trials = {e: i for i, e in enumerate(electrodes)}
        samples = []
        for e in electrodes:
            k = pair_trials[e]
            rows, weight = [], []
            if self.paradigm in ("divergent", "combined"):
                ok = present[k]
                rows.append(resp[k][ok])
                weight.append(counts.max(axis=0)[ok])
            if self.paradigm in ("convergent", "combined"):
                ok = present[:, e]
                rows.append(resp[ok, e])
                weight.append(counts[:, e].max() * np.ones(int(ok.sum())))
            tokens = np.concatenate(rows) if rows else np.zeros((0, resp.shape[2]))
            if len(tokens) == 0:
                continue
            signal, mask = _pad(tokens, np.concatenate(weight), self.max_tokens)
            samples.append(
                {
                    "patient_id": patient_id,
                    "session": session,
                    "electrode": channels[e],
                    "signal": signal,
                    "channel_mask": mask,
                    "n_tokens": int(mask.sum()),
                    "label": int(soz[e]),
                }
            )
        return samples

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Build samples for one patient.

        Args:
            patient: A PyHealth patient whose ``recordings`` events are the
                rows of ``ccep_ecog-pyhealth.csv``.

        Returns:
            Samples of all sessions of the patient; empty when it has no
            usable recording or no stimulated electrode in the seizure onset
            zone.
        """
        sessions: dict[str, list[dict[str, str]]] = {}
        for event in patient.get_events("recordings"):
            if str(getattr(event, "task", "") or "").strip() != SPES_TASK:
                continue
            sessions.setdefault(str(event.session), []).append(
                {
                    key: str(getattr(event, key, "") or "").strip()
                    for key in ("signal_file", "channels_file", "events_file", "electrodes_file")
                }
            )
        samples: list[dict[str, Any]] = []
        for session, runs in sorted(sessions.items()):
            runs = sorted(runs, key=lambda r: r["signal_file"])
            cache = self._load_cache(patient.patient_id, session, runs)
            if cache is not None:
                samples.extend(self.samples_from_cache(patient.patient_id, session, cache))
        return samples