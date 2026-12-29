"""Multimodal Parkinson's disease prediction task for PPMI / PDBP cohorts.

Paper:
    Mary B. Makarious, Hampton L. Leonard, Dan Vitale, Hirotaka Iwaki,
    Lana Sargent, Anant Dadu, Ivo Violich, Elizabeth Hutchins, David Saffo,
    Sara Bandres-Ciga, Jonggeol Jeffrey Kim, Yeajin Song, Melina Maleknia,
    Matt Bookman, Wael Nojpour, George D. Mellick, Juan A. Botia,
    John F. Carter, Eimear Repetto, ... Mike A. Nalls, and Faraz Faghri.
    "Multi-modality machine learning predicting Parkinson's disease."
    npj Parkinson's Disease, 8, 35 (2022).
    https://doi.org/10.1038/s41531-022-00288-w

Official code:
    https://github.com/GenoML/GenoML_multimodal_PD
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any, ClassVar

from ..data import Patient
from .base_task import BaseTask

#: Valid modality keys supported by :class:`ParkinsonsPredictionPPMI`.
PPMI_MODALITIES: tuple[str, ...] = (
    "clinical",
    "genetics",
    "transcriptomics",
)

_MISSING_STRINGS: frozenset[str] = frozenset(
    {"", "na", "n/a", "nan", "none", "null", "."}
)


def parse_modality_vector(raw: Any) -> list[float]:
    """Parses a semicolon-delimited numeric modality string into floats.

    Missing tokens (empty string, ``"nan"``, ``"NA"``, ``"None"``) are parsed
    as ``float("nan")`` so downstream training-split preprocessing can impute
    them without leakage.

    Args:
        raw: Semicolon-delimited string from a :class:`PPMIDataset` event,
            or ``None`` / empty string when the modality is absent.

    Returns:
        List of floats (possibly containing ``nan``); empty list if absent.

    Examples:
        >>> import math
        >>> from pyhealth.tasks.parkinsons_ppmi import parse_modality_vector
        >>> vals = parse_modality_vector("65.0;nan;31.5")
        >>> vals[0], math.isnan(vals[1]), vals[2]
        (65.0, True, 31.5)
    """
    if raw is None:
        return []
    text = str(raw).strip()
    if not text:
        return []
    values: list[float] = []
    for token in text.split(";"):
        cleaned = token.strip()
        if cleaned.lower() in _MISSING_STRINGS:
            values.append(float("nan"))
        else:
            try:
                values.append(float(cleaned))
            except ValueError:
                values.append(float("nan"))
    return values


def _parse_binary_pheno(raw: Any) -> int | None:
    """Parses a PPMI / GenoML ``PHENO`` entry into 0 (control) or 1 (PD)."""
    if raw is None:
        return None
    text = str(raw).strip().lower()
    if text in _MISSING_STRINGS:
        return None
    if text in {"0", "0.0", "control", "hc", "healthy", "false"}:
        return 0
    if text in {"1", "1.0", "case", "pd", "parkinsons", "true"}:
        return 1
    try:
        val = float(text)
    except ValueError:
        return None
    if val in (0.0, 1.0):
        return int(val)
    return None


class ParkinsonsPredictionPPMI(BaseTask):
    """Binary Parkinson's disease diagnosis prediction on PPMI / PDBP.

    Implements the multimodal and single-modality classification tasks of
    Makarious et al. (2022), *"Multi-modality machine learning predicting
    Parkinson's disease"* (*npj Parkinson's Disease*, 8, 35;
    https://doi.org/10.1038/s41531-022-00288-w).

    Each participant produces at most one sample containing any requested
    subset of:

    * ``"clinical"``: clinico-demographic vector (e.g. age, sex, education,
      family history, UPSIT smell score, Ashkenazi Jewish ancestry).
    * ``"genetics"``: polygenic risk score (``PRS90``) and GWAS risk-variant
      dosages (``rs*``).
    * ``"transcriptomics"``: whole-blood RNA-seq gene expression (``ENSG*``).
    * ``"confounders"`` (optional, when ``include_confounders=True``):
      genetic/WGS principal components for training-split OLS residualization
      inside :class:`~pyhealth.models.GenoMLClassifier`.

    Raw missing feature entries remain ``NaN`` so that imputation and scaling
    are fitted strictly on the training split (no train/test leakage).

    Args:
        modalities: Ordered subset of ``("clinical", "genetics",
            "transcriptomics")`` to include in ``input_schema``. Defaults to
            all three modalities.
        include_confounders: If True, includes ``"confounders": "tensor"`` in
            ``input_schema`` so downstream models can residualize target
            features against ancestry/WGS principal components. Defaults to
            False.
        drop_all_missing: If True, skips participants whose selected modality
            vectors contain only ``NaN`` values. Defaults to True.

    Raises:
        ValueError: If ``modalities`` is empty or contains an unknown
            modality name.

    Examples:
        >>> from pyhealth.tasks import ParkinsonsPredictionPPMI
        >>> task = ParkinsonsPredictionPPMI(
        ...     modalities=("clinical", "genetics")
        ... )
        >>> sorted(task.input_schema.keys()), task.output_schema
        (['clinical', 'genetics'], {'label': 'binary'})
    """

    task_name: str = "ParkinsonsPredictionPPMI"
    input_schema: ClassVar[dict[str, str]] = {
        "clinical": "tensor",
        "genetics": "tensor",
        "transcriptomics": "tensor",
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        modalities: Sequence[str] = PPMI_MODALITIES,
        include_confounders: bool = False,
        drop_all_missing: bool = True,
    ) -> None:
        if not modalities:
            raise ValueError("modalities must contain at least one modality.")
        normalized: list[str] = []
        for mod in modalities:
            key = mod.strip().lower()
            if key not in PPMI_MODALITIES:
                raise ValueError(
                    f"Unknown modality {mod!r}; expected one of {PPMI_MODALITIES}."
                )
            if key not in normalized:
                normalized.append(key)

        self.modalities: tuple[str, ...] = tuple(normalized)
        self.include_confounders: bool = bool(include_confounders)
        self.drop_all_missing: bool = bool(drop_all_missing)

        schema: dict[str, str] = {m: "tensor" for m in self.modalities}
        if self.include_confounders:
            schema["confounders"] = "tensor"
        self.input_schema = schema
        self.output_schema = {"label": "binary"}
        super().__init__()

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Extracts one multimodal Parkinson's sample for ``patient``."""
        events = patient.get_events(event_type="ppmi")
        if not events:
            return []

        selected_event = None
        label = None
        for event in events:
            parsed = _parse_binary_pheno(event.attr_dict.get("pheno"))
            if parsed is not None:
                selected_event = event
                label = parsed
                break

        if selected_event is None or label is None:
            return []

        sample: dict[str, Any] = {"patient_id": patient.patient_id}
        has_observed = False

        for mod in self.modalities:
            vec = parse_modality_vector(
                selected_event.attr_dict.get(f"{mod}_values")
            )
            if not vec:
                return []
            if any(not math.isnan(v) for v in vec):
                has_observed = True
            sample[mod] = vec

        if self.include_confounders:
            conf_vec = parse_modality_vector(
                selected_event.attr_dict.get("confounder_values")
            )
            if not conf_vec:
                return []
            sample["confounders"] = conf_vec

        if self.drop_all_missing and not has_observed:
            return []

        sample["label"] = label
        return [sample]
