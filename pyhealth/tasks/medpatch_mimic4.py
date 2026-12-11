"""ICU time series, chest X-rays and clinical notes on MIMIC-IV for MedPatch.

The tasks of MedPatch: in-hospital mortality from the first 48 ICU hours, and
phenotyping of the ICU stay, each from the EHR time series, the last chest
X-ray and the stay's clinical notes from MIMIC-IV-Note.

Paper:
    Al Jorf, B., & Shamout, F. E. (2025). MedPatch: Confidence-Guided
    Multi-Stage Fusion for Multimodal Clinical Data. MLHC 2025, PMLR 298.
    https://arxiv.org/abs/2508.09182

MedPatch pairs modalities as MedFuse does (Hayat et al., 2022), keeping stays
whose other modalities are missing, so the cohort, the time series and the
image come from :class:`~pyhealth.tasks.EHRCXRMortalityMIMIC4` and
:class:`~pyhealth.tasks.EHRCXRPhenotypingMIMIC4`, which these tasks extend
with the notes.
"""

from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Any

import polars as pl

from .ehr_cxr_mimic4 import (
    _EVENT_TABLES,
    EHRCXRMortalityMIMIC4,
    EHRCXRPhenotypingMIMIC4,
    _eligible_stays,
    _input_schema,
    _parse_time,
    _pre_filter,
)


def _notes(
    patient: Any,
    table: str,
    start: datetime | None = None,
    end: datetime | None = None,
    hadm_id: int | None = None,
) -> str:
    """Concatenates, in time order, the notes of ``table`` that match.

    A note's time is its ``charttime``, when the exam took place; with
    ``end``, the note must also have been stored (``storetime``) by then, as
    its text is written after the exam.

    Args:
        patient: The patient.
        table: ``"radiology"`` or ``"discharge"``.
        start: First accepted note time, inclusive.
        end: Last accepted note and storage time, inclusive.
        hadm_id: Admission the notes must belong to.

    Returns:
        The note texts separated by blank lines, or ``""`` without any.
    """
    notes = patient.get_events(event_type=table, return_df=True)
    if notes.height == 0:
        return ""
    keep = pl.col(f"{table}/text").is_not_null()
    if start is not None:
        stored = _parse_time(f"{table}/storetime")
        keep = (
            keep
            & (pl.col("timestamp") >= start)
            & (pl.col("timestamp") <= end)
            & stored.is_not_null()
            & (stored <= end)
        )
    if hadm_id is not None:
        keep = keep & (pl.col(f"{table}/hadm_id").cast(pl.Int64, strict=False) == hadm_id)
    texts = notes.filter(keep).sort("timestamp", f"{table}/note_id")[f"{table}/text"]
    return "\n\n".join(texts.to_list())


def _stay_times(patient: Any) -> dict[int, tuple[int, datetime, datetime]]:
    return {
        stay_id: (hadm_id, intime, outtime)
        for stay_id, hadm_id, intime, outtime in _eligible_stays(patient).iter_rows()
    }


class MedPatchMortalityMIMIC4(EHRCXRMortalityMIMIC4):
    """In-hospital mortality from 48 ICU hours, a chest X-ray and radiology reports.

    The samples of :class:`~pyhealth.tasks.EHRCXRMortalityMIMIC4`, with
    hourly bins by default as in MedPatch, plus ``radiology``: the radiology
    reports of exams between ICU admission and the prediction time (48 hours
    after admission, inclusive) whose text was stored by the prediction
    time, concatenated in time order, or ``""`` without any. Discharge notes
    are left out, as they would leak the outcome.

    Requires the ``chartevents`` and ``labevents`` EHR tables, the
    ``metadata`` CXR table and the ``radiology`` note table.

    Args:
        image_size: Side of the square image.
        view_positions: Accepted ``ViewPosition`` values.
        bin_hours: Width of a time bin in hours.
        paired_only: Whether to drop stays without an image.

    Examples:
        >>> from pyhealth.tasks import MedPatchMortalityMIMIC4
        >>> task = MedPatchMortalityMIMIC4()
        >>> sorted(task.input_schema), task.output_schema
        (['cxr', 'cxr_mask', 'ehr', 'radiology'], {'mortality': 'binary'})
        >>> from pyhealth.datasets import MIMIC4Dataset, PatientSplit
        >>> dataset = MIMIC4Dataset(  # doctest: +SKIP
        ...     ehr_root="/path/to/mimic-iv/2.2",
        ...     cxr_root="/path/to/mimic-cxr-jpg/2.0.0",
        ...     note_root="/path/to/mimic-iv-note/2.2",
        ...     ehr_tables=["chartevents", "labevents"],
        ...     cxr_tables=["metadata"],
        ...     note_tables=["radiology"],
        ... )
        >>> train, val, test = dataset.set_task(  # doctest: +SKIP
        ...     task, split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=0)
        ... )
    """

    task_name: str = "MedPatchMortalityMIMIC4"

    def __init__(
        self,
        image_size: int = 224,
        view_positions: Sequence[str] = ("AP",),
        bin_hours: int = 1,
        paired_only: bool = False,
    ) -> None:
        super().__init__(image_size, view_positions, bin_hours, paired_only)
        self.input_schema = {**_input_schema(image_size), "radiology": "text"}

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Drops measurement rows whose item ID is not used by the task."""
        return _pre_filter(
            df, self.task_name, [*_EVENT_TABLES, "metadata", "radiology"]
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the samples of one patient.

        Args:
            patient: The patient.

        Returns:
            The samples of :class:`~pyhealth.tasks.EHRCXRMortalityMIMIC4`,
            each with ``radiology``.
        """
        samples = super().__call__(patient)
        stays = _stay_times(patient)
        for sample in samples:
            _, intime, _ = stays[sample["stay_id"]]
            end = intime + timedelta(hours=self.OBSERVATION_HOURS)
            sample["radiology"] = _notes(patient, "radiology", intime, end)
        return samples


class MedPatchPhenotypingMIMIC4(EHRCXRPhenotypingMIMIC4):
    """25-label phenotyping from an ICU stay's time series, image and notes.

    The samples of :class:`~pyhealth.tasks.EHRCXRPhenotypingMIMIC4`, with
    hourly bins by default as in MedPatch, plus ``radiology``, the reports
    of exams during the stay stored by its end, and, with ``discharge_note``,
    ``discharge``, the discharge notes of the stay's admission, each
    concatenated in time order, or ``""`` without any.

    The discharge note is written when the patient leaves the hospital and
    names the diagnoses that the labels are coded from, so it leaks the
    labels and is off by default. MedPatch's four-modality results use it;
    set ``discharge_note=True`` to reproduce them.

    Requires the ``chartevents``, ``labevents`` and ``diagnoses_icd`` EHR
    tables, the ``metadata`` CXR table and the ``radiology`` note table, and
    the ``discharge`` note table with ``discharge_note``.

    Args:
        image_size: Side of the square image.
        view_positions: Accepted ``ViewPosition`` values.
        bin_hours: Width of a time bin in hours.
        paired_only: Whether to drop stays without an image.
        discharge_note: Whether to add the discharge note, which leaks the
            labels (as in the paper).

    Examples:
        >>> from pyhealth.tasks import MedPatchPhenotypingMIMIC4
        >>> task = MedPatchPhenotypingMIMIC4()
        >>> sorted(task.input_schema)
        ['cxr', 'cxr_mask', 'ehr', 'radiology']
        >>> sorted(MedPatchPhenotypingMIMIC4(discharge_note=True).input_schema)
        ['cxr', 'cxr_mask', 'discharge', 'ehr', 'radiology']
        >>> len(task.PHENOTYPES)
        25
    """

    task_name: str = "MedPatchPhenotypingMIMIC4"

    def __init__(
        self,
        image_size: int = 224,
        view_positions: Sequence[str] = ("AP",),
        bin_hours: int = 1,
        paired_only: bool = False,
        discharge_note: bool = False,
    ) -> None:
        super().__init__(image_size, view_positions, bin_hours, paired_only)
        self.discharge_note = discharge_note
        self.input_schema = {**_input_schema(image_size), "radiology": "text"}
        if discharge_note:
            self.input_schema["discharge"] = "text"

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Drops measurement rows whose item ID is not used by the task."""
        notes = ["radiology", "discharge"] if self.discharge_note else ["radiology"]
        return _pre_filter(
            df, self.task_name, [*_EVENT_TABLES, "diagnoses_icd", "metadata", *notes]
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds the samples of one patient.

        Args:
            patient: The patient.

        Returns:
            The samples of :class:`~pyhealth.tasks.EHRCXRPhenotypingMIMIC4`,
            each with ``radiology``, and ``discharge`` with ``discharge_note``.
        """
        samples = super().__call__(patient)
        stays = _stay_times(patient)
        for sample in samples:
            hadm_id, intime, outtime = stays[sample["stay_id"]]
            sample["radiology"] = _notes(patient, "radiology", intime, outtime)
            if self.discharge_note:
                sample["discharge"] = _notes(patient, "discharge", hadm_id=hadm_id)
        return samples
