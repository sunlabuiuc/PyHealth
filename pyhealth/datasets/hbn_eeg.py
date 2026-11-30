"""HBN-EEG: EEG of the Healthy Brain Network, in BIDS (100 Hz releases).

Author: Axel Coiffard-Donaty

High-density EEG (128-channel EGI Geodesic Sensor Net, plus the Cz
reference) of children and adolescents aged about 5 to 22 from the Child
Mind Institute Healthy Brain Network, recorded during six paradigms
(resting state, surround suppression, four short movies, contrast change
detection, sequence learning, symbol search) and organized with BIDS.
``participants.tsv`` gives, for each participant, age, sex, handedness
and four psychopathology factors (``p_factor``, ``attention``,
``internalizing``, ``externalizing``) derived from the Child Behavior
Checklist (CBCL). The data come in 11 releases; the
challenge data page states that no subject is repeated across releases.

This loader targets the releases prepared for the EEG Foundation Challenge
2025: filtered to 0.5-50 Hz, downsampled to 100 Hz and stored in BDF
(``R<n>_L100_bdf``, and ``R<n>_mini_L100_bdf`` with 20 participants per
release). Other BIDS folders with the same layout and BDF or EDF
recordings can be indexed too. The task cuts windows of ``window_sec`` at
the rate of each recording, so recordings at different rates give windows
of different lengths; the example assumes the 100 Hz releases.

References:
    - Shirazi, S. Y., Franco, A., Scopel Hoffmann, M. et al. HBN-EEG: The
      FAIR implementation of the Healthy Brain Network (HBN)
      electroencephalography dataset. bioRxiv, 2024.
      https://doi.org/10.1101/2024.10.03.615261
    - Alexander, L. M. et al. An open resource for transdiagnostic research
      in pediatric mental health and learning disorders. Scientific Data 4,
      170181, 2017. https://doi.org/10.1038/sdata.2017.181
    - Release 1: https://doi.org/10.18112/openneuro.ds005505.v1.0.1
"""

import logging
import re
import urllib.parse
import urllib.request
from collections.abc import Sequence
from pathlib import Path, PurePosixPath

import pandas as pd

from pyhealth.tasks import HBNPsychopathologyRegression

from .base_dataset import BaseDataset
from .metadata_csv import (
    metadata_cache_dir,
    metadata_csv_exists,
    resolve_metadata_root,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

_NAME = "hbn_eeg"
_CSV_NAME = "hbn_eeg-pyhealth.csv"

#: Public bucket of the EEG Foundation Challenge 2025 releases.
HBN_S3_BUCKET_URL = "https://nmdatasets.s3.amazonaws.com"
HBN_S3_PREFIX = "NeurIPS25"

#: The four psychopathology factors of ``participants.tsv``.
HBN_TARGETS: tuple[str, ...] = (
    "p_factor",
    "attention",
    "internalizing",
    "externalizing",
)

# sub-NDARAC904DMU_task-contrastChangeDetection_run-1_eeg.bdf
_RECORDING = re.compile(
    r"^(?P<subject>sub-[^_]+)_task-(?P<task>[^_]+)(?:_run-(?P<run>\d+))?"
    r"_eeg\.(?P<ext>bdf|edf)$"
)
_RELEASE = re.compile(r"^R\d+$")

# Columns of participants.tsv copied to every recording of the participant.
_PARTICIPANT_COLUMNS: tuple[str, ...] = (
    "age",
    "sex",
    "ehq_total",
    *HBN_TARGETS,
    "commercial_use",
)


def _read_participants(path: Path) -> pd.DataFrame:
    """Read and check one ``participants.tsv``.

    Args:
        path: Path to the tab-separated participants file.

    Returns:
        The participants indexed by ``participant_id``, as strings, with
        ``n/a`` kept as written. Rows without an id are dropped, and so are
        repeated ids, with a warning.

    Raises:
        ValueError: If the file is empty or lacks the ``participant_id``
            column.
    """
    try:
        participants = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path} is empty.") from error
    if "participant_id" not in participants.columns:
        raise ValueError(
            f"{path} has no participant_id column; its columns are "
            f"{list(participants.columns)}."
        )
    participants = participants.apply(lambda column: column.str.strip())
    participants = participants[participants["participant_id"] != ""]
    repeated = participants["participant_id"].duplicated()
    if repeated.any():
        logger.warning(
            "%s lists %s more than once; the first row of each is used.",
            path,
            sorted(participants.loc[repeated, "participant_id"].unique()),
        )
        participants = participants[~repeated]
    return participants.set_index("participant_id")


def hbn_release_folders(root: str | Path) -> list[Path]:
    """Find the BIDS release folders under ``root``.

    ``root`` is either one release (it holds ``participants.tsv``) or a
    folder whose subfolders are releases.

    Args:
        root: Dataset root.

    Returns:
        The release folders, sorted by name; empty when none is found.

    Examples:
        >>> from pyhealth.datasets.hbn_eeg import hbn_release_folders
        >>> hbn_release_folders("/nonexistent")
        []
    """
    root = Path(root)
    if (root / "participants.tsv").is_file():
        return [root]
    if not root.is_dir():
        return []
    return sorted(
        (p for p in root.iterdir() if (p / "participants.tsv").is_file()),
        key=lambda p: p.name,
    )


def _availability_column(task: str, run: str) -> str:
    """Name of the ``participants.tsv`` column that rates a recording.

    The file has one column per task and run, for example ``RestingState``
    or ``contrastChangeDetection_2``.
    """
    return f"{task}_{int(run)}" if run else task


def _list_s3_keys(prefix: str, timeout: float = 60.0) -> list[str]:
    """List the keys of the public HBN bucket under ``prefix``.

    Args:
        prefix: Key prefix, for example ``"NeurIPS25/R1_mini_L100_bdf/"``.
        timeout: Socket timeout in seconds.

    Returns:
        Every key under the prefix, in the bucket's order.
    """
    keys: list[str] = []
    token = None
    while True:
        query = {"list-type": "2", "prefix": prefix}
        if token is not None:
            query["continuation-token"] = token
        url = f"{HBN_S3_BUCKET_URL}/?{urllib.parse.urlencode(query)}"
        with urllib.request.urlopen(url, timeout=timeout) as response:
            text = response.read().decode("utf-8")
        keys += re.findall(r"<Key>([^<]+)</Key>", text)
        match = re.search(r"<NextContinuationToken>([^<]+)<", text)
        if match is None:
            return keys
        token = match.group(1)


def _is_safe_relative_key(relative: str) -> bool:
    """Check that a bucket key stays inside the release folder.

    Args:
        relative: Key relative to the release prefix.

    Returns:
        False for an empty, absolute or backslashed path, a drive letter or a
        ``..`` segment; True otherwise.
    """
    path = PurePosixPath(relative)
    return (
        bool(relative)
        and not path.is_absolute()
        and "\\" not in relative
        and ":" not in relative
        and ".." not in path.parts
    )


def download_hbn_mini_release(
    root: str | Path,
    release: str = "R1",
    tasks: Sequence[str] | None = ("RestingState",),
) -> Path:
    """Download one mini release (20 participants, 100 Hz, BDF).

    Fetches ``participants.tsv``, the other top-level BIDS files and the
    recordings of ``tasks`` of ``R<n>_mini_L100_bdf`` from the public bucket
    of the EEG Foundation Challenge 2025, over HTTPS, without credentials.
    Files already on disk are skipped, and so are keys that would land
    outside the release folder (absolute paths, ``..`` segments), with a
    warning.

    Args:
        root: Folder that receives ``R<n>_mini_L100_bdf``.
        release: Release name, ``"R1"`` to ``"R11"``.
        tasks: BIDS task names to download, or None for all of them. The
            resting state of a mini release is about 285 MB; all tasks of
            release 1 are about 2.7 GB.

    Returns:
        The release folder.

    Raises:
        ValueError: If ``release`` is not of the form ``R<n>`` or the bucket
            holds no file for it.

    Examples:
        >>> from pyhealth.datasets.hbn_eeg import download_hbn_mini_release
        >>> download_hbn_mini_release("/data/hbn", "R1")  # doctest: +SKIP
        PosixPath('/data/hbn/R1_mini_L100_bdf')
    """
    from pyhealth.utils import download_file

    if not _RELEASE.fullmatch(release):
        raise ValueError(f"release must look like 'R1', got {release!r}.")
    folder_name = f"{release}_mini_L100_bdf"
    prefix = f"{HBN_S3_PREFIX}/{folder_name}/"
    keys = [k for k in _list_s3_keys(prefix) if not k.endswith("/")]
    if not keys:
        raise ValueError(f"No file found under {HBN_S3_BUCKET_URL}/{prefix}.")
    wanted = None if tasks is None else set(tasks)
    destination = Path(root) / folder_name
    fetched = 0
    for key in keys:
        relative = key[len(prefix) :]
        if not _is_safe_relative_key(relative):
            logger.warning("Skipping bucket key %r: unsafe path.", key)
            continue
        name = relative.rsplit("/", 1)[-1]
        if relative.startswith("sub-") and wanted is not None:
            match = re.search(r"_task-([^_]+)", name)
            if match is None or match.group(1) not in wanted:
                continue
        target = destination / relative
        if target.is_file():
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        download_file(f"{HBN_S3_BUCKET_URL}/{urllib.parse.quote(key)}", str(target))
        fetched += 1
    logger.info("Downloaded %d files of %s into %s", fetched, folder_name, destination)
    return destination


class HBNEEGDataset(BaseDataset):
    """HBN-EEG, 100 Hz releases of the EEG Foundation Challenge 2025.

    One row per EEG recording (table ``recordings``). ``patient_id`` is the
    BIDS participant id, for example ``"sub-NDARAC904DMU"``; releases share
    no participant, so ids stay unique when several releases are indexed
    together.

    Each row holds the release (``release``, from ``participants.tsv``),
    the BIDS task (``bids_task``, for example ``"RestingState"``), the run
    number (``run``, empty for single-run tasks), the recording
    (``signal_file``), its rating in ``participants.tsv``
    (``availability``: ``"available"``, ``"caution"`` or
    ``"unavailable"``, empty when the file has no column for it), and the
    participant's ``age``, ``sex``, ``ehq_total`` (Edinburgh Handedness
    Questionnaire), four psychopathology factors and ``commercial_use``,
    as written in ``participants.tsv`` (``n/a`` when unknown). The default
    task is :class:`~pyhealth.tasks.HBNPsychopathologyRegression`.

    Observations on the files (releases 1, 5 and 11 of the 100 Hz version,
    November 2026), left as they are by this loader:

    - Each recording has 129 channels, ``E1`` to ``E128`` and the
      reference ``Cz``. In the 20 resting-state recordings of mini release
      1, ``Cz`` is flat (standard deviation below 0.0001 uV, against about
      20 uV for the other channels).
    - ``participants.tsv`` misses the four factors for 3 to 7 participants
      per release, written ``n/a``, and gives handedness scores outside
      -100 to 100 for some participants (24 of 136 in release 1).
    - Release 11 rates 79 resting-state recordings ``caution``.
    - Next to ``*_channels.tsv`` (channel type ``EEG``), each recording has
      an ``*_eeg_channels.tsv`` that types every channel as ``EMG``.

    Getting the data:
        - Source: https://eeg2025.github.io/data/ and
          https://neuromechanist.github.io/data/hbn/ ; the original
          releases are on NEMAR and OpenNeuro (ds005505 to ds005516).
        - Access: open. ``dataset_description.json`` of releases 1, 5 and
          11 states the CC-BY-SA 4.0 license.
        - Download, option 1: pass ``download=True`` with ``releases`` and
          ``download_tasks``; mini releases only.
          :func:`~pyhealth.datasets.hbn_eeg.download_hbn_mini_release`
          does the same.
        - Download, option 2, with the AWS CLI (no credentials needed)::

              aws s3 cp --recursive --no-sign-request s3://nmdatasets/NeurIPS25/R1_L100_bdf <root>/R1_L100_bdf
        - ``root`` layout: one release folder (holding ``participants.tsv``
          and ``sub-*/eeg/*_eeg.bdf``), or a folder of release folders::

              <root>/
                  R1_mini_L100_bdf/
                      participants.tsv
                      sub-NDARAC904DMU/eeg/sub-NDARAC904DMU_task-RestingState_eeg.bdf
                      ...
                  R2_mini_L100_bdf/
                      ...

    Args:
        root: One release folder, or a folder of release folders.
        dataset_name: Name stored on the dataset. Defaults to ``"hbn_eeg"``.
        config_path: YAML config. Defaults to ``configs/hbn_eeg.yaml``.
        download: Download mini releases into ``root`` first, each into its
            own ``R<n>_mini_L100_bdf`` subfolder, so ``root`` must be a
            folder of releases, not a release folder. The metadata CSV is
            then rebuilt, so that it lists the new recordings.
        releases: Releases to download with ``download=True``. Default is
            ``("R1",)``.
        download_tasks: BIDS tasks to download, or None for all. Default is
            ``("RestingState",)``.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`
            (``dev``, ``num_workers``, ``cache_dir``).

    Raises:
        ValueError: If ``root`` holds no release folder, or if ``download`` is
            True and ``root`` is itself a release folder.

    Examples:
        >>> from pyhealth.datasets import HBNEEGDataset
        >>> dataset = HBNEEGDataset(  # doctest: +SKIP
        ...     root="/data/hbn", download=True, releases=("R1",)
        ... )
        >>> samples = dataset.set_task()  # doctest: +SKIP
        >>> samples[0]["signal"].shape  # doctest: +SKIP
        torch.Size([129, 200])
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        download: bool = False,
        releases: Sequence[str] = ("R1",),
        download_tasks: Sequence[str] | None = ("RestingState",),
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / f"{_NAME}.yaml"
        if download:
            if (Path(root) / "participants.tsv").is_file():
                # The download lands in a subfolder, which a single-release
                # root would not index: refuse instead of missing it silently.
                raise ValueError(
                    f"{root} is a release folder (it holds participants.tsv); "
                    "with download=True, pass the folder that should hold the "
                    "release folders, for example its parent."
                )
            for release in releases:
                download_hbn_mini_release(root, release, download_tasks)
            # A metadata CSV written before this download would not list the
            # new recordings; it is rebuilt below.
            for folder in (Path(root), metadata_cache_dir(root, _NAME)):
                (folder / _CSV_NAME).unlink(missing_ok=True)

        self.root = root
        self.prepare_metadata()

        super().__init__(
            root=resolve_metadata_root(root, _NAME, _CSV_NAME),
            tables=["recordings"],
            dataset_name=dataset_name or _NAME,
            config_path=config_path,
            **kwargs,
        )

    def prepare_metadata(self) -> None:
        """Write ``hbn_eeg-pyhealth.csv`` if it is not on disk.

        One row per ``sub-*/eeg/*_eeg.bdf`` (or ``.edf``) file of every
        release folder, sorted by release folder then path. A participant
        that ``participants.tsv`` does not list gets empty participant
        columns, with a warning; a participant found in two release folders
        keeps the rows of the first folder only, with a warning. An existing
        CSV, in ``root`` or in the cache, is left untouched: delete it to
        index recordings downloaded later.

        Raises:
            ValueError: If ``root`` holds no release folder, or a
                ``participants.tsv`` is empty or lacks ``participant_id``.
        """
        root = Path(self.root)
        if metadata_csv_exists(root, _NAME, _CSV_NAME):
            return
        folders = hbn_release_folders(root)
        if not folders:
            raise ValueError(
                f"No HBN-EEG release found under {root}: expected a "
                "participants.tsv in it or in one of its subfolders."
            )

        rows = []
        owner: dict[str, Path] = {}
        repeated, unlisted, unnamed = set(), set(), []
        for folder in folders:
            participants = _read_participants(folder / "participants.tsv")
            for path in sorted(folder.glob("sub-*/eeg/*_eeg.*")):
                match = _RECORDING.match(path.name)
                if match is None:
                    if path.suffix.lower() in (".bdf", ".edf", ".set"):
                        unnamed.append(path)
                    continue
                subject = match["subject"]
                if owner.setdefault(subject, folder) != folder:
                    repeated.add(subject)
                    continue
                listed = subject in participants.index
                if not listed:
                    unlisted.add(subject)
                run = match["run"] or ""
                column = _availability_column(match["task"], run)
                row = {
                    "patient_id": subject,
                    "release": (
                        participants.at[subject, "release_number"]
                        if listed and "release_number" in participants.columns
                        else ""
                    ),
                    "bids_task": match["task"],
                    "run": run,
                    "signal_file": str(path.absolute()),
                    "availability": (
                        participants.at[subject, column]
                        if listed and column in participants.columns
                        else ""
                    ),
                }
                for name in _PARTICIPANT_COLUMNS:
                    row[name] = (
                        participants.at[subject, name]
                        if listed and name in participants.columns
                        else ""
                    )
                rows.append(row)
        if unnamed:
            logger.warning(
                "Skipped %d recordings whose name does not follow "
                "sub-<id>_task-<name>[_run-<n>]_eeg.bdf (BDF and EDF only), "
                "for example %s.",
                len(unnamed),
                unnamed[0],
            )
        if repeated:
            logger.warning(
                "%s appear in more than one release folder; the recordings of "
                "the first folder are kept.",
                sorted(repeated),
            )
        if unlisted:
            logger.warning(
                "participants.tsv does not list %s; their participant columns "
                "are left empty.",
                sorted(unlisted),
            )
        if not rows:
            logger.warning("No HBN-EEG recordings found under %s", root)
            return
        write_metadata_csv(pd.DataFrame(rows), root, _NAME, _CSV_NAME)

    @property
    def default_task(self) -> HBNPsychopathologyRegression:
        """Return the default task.

        Returns:
            A :class:`~pyhealth.tasks.HBNPsychopathologyRegression` of the
            p-factor from 2 second windows of the resting state.
        """
        return HBNPsychopathologyRegression()
