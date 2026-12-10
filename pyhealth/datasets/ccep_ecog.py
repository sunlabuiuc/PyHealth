"""CCEP ECoG dataset across age 4-51 (OpenNeuro ds004080).

Author: Brandon Moretti

Single-pulse electrical stimulation (SPES) recordings of 74 patients with
drug-resistant epilepsy, aged 4 to 51, recorded with subdural ECoG grids and
strips (and in some patients depth electrodes) at the University Medical
Center Utrecht. Pairs of neighbouring electrodes were stimulated with single
pulses at 0.2 Hz, and the evoked responses (cortico-cortical evoked
potentials, CCEPs) were recorded at 2048 Hz on all other electrodes. The
data are in BrainVision format, organized with BIDS. ``electrodes.tsv``
holds the position of every electrode and its clinical marks, among them the
seizure onset zone (``soz``) and the resected tissue (``resected``).

References:
    - van Blooijs, D. et al. CCEP ECoG dataset across age 4-51. Nature
      Neuroscience, 2023.
    - Dataset: https://doi.org/10.18112/openneuro.ds004080.v1.2.4
"""

import logging
import re
from pathlib import Path

import pandas as pd

from pyhealth.tasks import SPESSOZLocalization

from .base_dataset import BaseDataset
from .metadata_csv import (
    metadata_csv_exists,
    resolve_metadata_root,
    write_metadata_csv,
)

logger = logging.getLogger(__name__)

_NAME = "ccep_ecog"
_CSV_NAME = "ccep_ecog-pyhealth.csv"

# sub-ccepAgeUMCU01_ses-1_task-SPESclin_run-031054_ieeg.vhdr
_RECORDING = re.compile(
    r"^(?P<subject>sub-[^_]+)_(?P<session>ses-[^_]+)_task-(?P<task>[^_]+)"
    r"_run-(?P<run>[^_]+)_ieeg\.vhdr$"
)

_PARTICIPANT_COLUMNS: tuple[str, ...] = ("age", "sex")


def _read_participants(path: Path) -> pd.DataFrame:
    """Read ``participants.tsv``, indexed by ``participant_id``.

    Args:
        path: Path to the tab-separated participants file.

    Returns:
        The participants with stripped values; repeated ids keep their first
        row.

    Raises:
        ValueError: If the file is empty or lacks ``participant_id``.
    """
    try:
        table = pd.read_csv(path, sep="\t", dtype=str, keep_default_na=False)
    except pd.errors.EmptyDataError as error:
        raise ValueError(f"{path} is empty.") from error
    if "participant_id" not in table.columns:
        raise ValueError(
            f"{path} has no participant_id column; its columns are "
            f"{list(table.columns)}."
        )
    table = table.apply(lambda column: column.str.strip())
    table = table[table["participant_id"] != ""]
    return table.drop_duplicates("participant_id").set_index("participant_id")


def _electrodes_file(folder: Path, subject: str, session: str) -> str:
    """Find the ``electrodes.tsv`` of a session.

    Args:
        folder: The ``ieeg`` folder of the session.
        subject: Participant id.
        session: Session id.

    Returns:
        The absolute path of ``<subject>_<session>[_space-<name>]_electrodes.tsv``
        (the first in alphabetical order when there are several, with a
        warning), or an empty string when there is none.
    """
    pattern = re.compile(
        re.escape(f"{subject}_{session}") + r"(_[^_]+-[^_]+)*_electrodes\.tsv"
    )
    found = sorted(p for p in folder.iterdir() if pattern.fullmatch(p.name))
    if len(found) > 1:
        logger.warning(
            "%s holds several electrodes files, %s is used: %s",
            folder,
            found[0].name,
            [p.name for p in found],
        )
    return str(found[0].absolute()) if found else ""


class CCEPECoGDataset(BaseDataset):
    """CCEP ECoG dataset across age 4-51 (OpenNeuro ds004080).

    74 patients, 4 to 51 years old, stimulated with single pulses between
    pairs of ECoG electrodes while the responses of all other electrodes were
    recorded. A patient has one session (``ses-1``; ``ses-1b`` for two
    patients) with several runs. The recordings are BrainVision files at
    2048 Hz; the ECoG channels, usually 50 to 130 per patient, are marked
    ``ECOG`` in ``channels.tsv``. ``patient_id`` is the BIDS participant id,
    for example ``"sub-ccepAgeUMCU01"``.

    ``prepare_metadata`` writes ``ccep_ecog-pyhealth.csv`` (one row per
    ``.vhdr`` recording found under ``root``) in ``root``, or under
    ``~/.cache/pyhealth/ccep_ecog/<hash of root>`` when ``root`` is not
    writable. Each row holds the recording (``signal_file``), its
    ``channels.tsv`` and ``events.tsv``, the ``electrodes.tsv`` of its
    session, the task and run, and the age and sex of the patient. Nothing
    is read from the recordings here: the default task,
    :class:`~pyhealth.tasks.SPESSOZLocalization`, averages the trials of each
    stimulated pair and caches the result.

    The seizure onset zone and the resected tissue are in ``electrodes.tsv``.
    Neither is known for every patient: 36 of the 74 patients have at least
    one electrode in the seizure onset zone. The resected tissue is only
    known after surgery, so it should not be an input of a model meant to
    guide surgery.

    Getting the data:
        - Source: https://openneuro.org/datasets/ds004080 (version 1.2.4)
        - Access: open, CC0 license.
        - Download: about 269 GB in all. Patients can be downloaded one at a
          time with ``aws s3 sync --no-sign-request
          s3://openneuro.org/ds004080/<sub> <root>/<sub>``; the recordings
          (``.eeg`` files) are only needed to build the cache of a patient,
          so they can be deleted afterwards.
        - ``root``: the downloaded folder, the one holding
          ``participants.tsv`` and the ``sub-ccepAgeUMCU*`` folders.
        - The BrainVision files are read with MNE; no extra package is
          needed.

    Args:
        root: BIDS root of the dataset, holding ``participants.tsv`` and the
            ``sub-*`` folders.
        dataset_name: Name stored on the dataset. Defaults to
            ``"ccep_ecog"``.
        config_path: YAML config. Defaults to ``configs/ccep_ecog.yaml``.
        **kwargs: Forwarded to :class:`~pyhealth.datasets.BaseDataset`
            (``dev``, ``num_workers``, ``cache_dir``).

    Examples:
        >>> from pyhealth.datasets import CCEPECoGDataset
        >>> dataset = CCEPECoGDataset(root="/path/to/ds004080")
        >>> dataset.stats()
        >>> samples = dataset.set_task()
        >>> samples[0]["signal"].shape
        torch.Size([128, 2029])
    """

    def __init__(
        self,
        root: str,
        dataset_name: str | None = None,
        config_path: str | None = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            logger.info("No config path provided, using default config")
            config_path = Path(__file__).parent / "configs" / f"{_NAME}.yaml"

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
        """Write ``ccep_ecog-pyhealth.csv`` if it is not on disk.

        The CSV has one row per ``*_ieeg.vhdr`` file under
        ``root/sub-*/ses-*/ieeg``, sorted by path, with ``patient_id``,
        ``session``, ``task``, ``run``, ``signal_file``, ``channels_file``,
        ``events_file``, ``electrodes_file``, ``age`` and ``sex``. A sidecar
        column is empty when the file does not exist, and the participant
        columns are empty for a patient that ``participants.tsv`` does not
        list (with a warning). A recording whose ``.eeg`` file was not
        downloaded is still listed. An existing CSV, in ``root`` or in the
        cache, is left untouched: delete it to index recordings downloaded
        later.

        Returns:
            None. The CSV path is ``<root>/ccep_ecog-pyhealth.csv`` or the
            same file name under ``~/.cache/pyhealth/ccep_ecog/<hash of root>``.

        Raises:
            ValueError: If ``participants.tsv`` is empty or lacks the
                ``participant_id`` column.
        """
        root = Path(self.root)
        if metadata_csv_exists(root, _NAME, _CSV_NAME):
            return

        participants = None
        participants_file = root / "participants.tsv"
        if participants_file.is_file():
            participants = _read_participants(participants_file)
        else:
            logger.warning(
                "No participants.tsv found under %s; age and sex are left empty.", root
            )

        rows = []
        unlisted = set()
        for path in sorted(root.glob("sub-*/ses-*/ieeg/*_ieeg.vhdr")):
            match = _RECORDING.match(path.name)
            if match is None:
                logger.warning(
                    "Skipping %s, its name does not follow "
                    "sub-<id>_ses-<id>_task-<name>_run-<id>_ieeg.vhdr.",
                    path,
                )
                continue
            subject = match["subject"]
            stem = path.name[: -len("_ieeg.vhdr")]
            sidecars = {
                key: path.with_name(f"{stem}_{key}.tsv")
                for key in ("channels", "events")
            }
            row = {
                "patient_id": subject,
                "session": match["session"],
                "task": match["task"],
                "run": match["run"],
                "signal_file": str(path.absolute()),
                "channels_file": (
                    str(sidecars["channels"].absolute())
                    if sidecars["channels"].is_file()
                    else ""
                ),
                "events_file": (
                    str(sidecars["events"].absolute())
                    if sidecars["events"].is_file()
                    else ""
                ),
                "electrodes_file": _electrodes_file(
                    path.parent, subject, match["session"]
                ),
            }
            listed = participants is not None and subject in participants.index
            if participants is not None and not listed:
                unlisted.add(subject)
            for column in _PARTICIPANT_COLUMNS:
                row[column] = (
                    participants.at[subject, column]
                    if listed and column in participants.columns
                    else ""
                )
            rows.append(row)
        if unlisted:
            logger.warning(
                "participants.tsv does not list %s; their age and sex are left empty.",
                sorted(unlisted),
            )
        if not rows:
            logger.warning("No CCEP ECoG recordings found under %s", root)
            return

        write_metadata_csv(pd.DataFrame(rows), root, _NAME, _CSV_NAME)

    @property
    def default_task(self) -> SPESSOZLocalization:
        """Return the default seizure onset zone localization task.

        Returns:
            A :class:`~pyhealth.tasks.SPESSOZLocalization` with the
            divergent paradigm, the 1-150 Hz filter of the paper and a 13 mm
            exclusion around the stimulation.
        """
        return SPESSOZLocalization()
