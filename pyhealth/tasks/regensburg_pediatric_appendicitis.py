"""Prediction tasks for the Regensburg Pediatric Appendicitis dataset (UCI 938)."""

from __future__ import annotations

import itertools
import json
import math
from collections.abc import Mapping, Sequence
from numbers import Real
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from PIL import Image

from ..processors.base_processor import FeatureProcessor
from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

APPENDICITIS_TARGETS: tuple[str, ...] = ("diagnosis", "management", "severity")
APPENDICITIS_FEATURE_SETS: tuple[str, ...] = (
    "score_inputs",
    "clinical_lab",
    "all_tabular",
)

SCORE_INPUT_FEATURES: tuple[str, ...] = (
    "Migratory_Pain",
    "Loss_of_Appetite",
    "Nausea",
    "Lower_Right_Abd_Pain",
    "Contralateral_Rebound_Tenderness",
    "Coughing_Pain",
    "Body_Temperature",
    "WBC_Count",
    "Neutrophil_Percentage",
    "Neutrophilia",
)
"""Bedside clinical and routine hemogram inputs used by Alvarado and PAS."""

CLINICAL_LAB_FEATURES: tuple[str, ...] = SCORE_INPUT_FEATURES + (
    "Age",
    "Sex",
    "Height",
    "Weight",
    "BMI",
    "Ipsilateral_Rebound_Tenderness",
    "Psoas_Sign",
    "Dysuria",
    "Peritonitis",
    "Stool_diarrhea",
    "Stool_constipation",
    "Segmented_Neutrophils",
    "RBC_Count",
    "Hemoglobin",
    "RDW",
    "Thrombocyte_Count",
    "CRP",
    "Ketones_in_Urine",
    "RBC_in_Urine",
    "WBC_in_Urine",
)
"""All pre-ultrasound admission demographic, clinical exam and lab features."""

STRUCTURED_US_FEATURES: tuple[str, ...] = (
    "US_Performed",
    "Appendix_on_US",
    "Free_Fluids",
    "Appendix_Wall_Layers",
    "Target_Sign",
    "Appendicolith",
    "Perfusion",
    "Surrounding_Tissue_Reaction",
    "Pathological_Lymph_Nodes",
    "Bowel_Wall_Thickening",
    "Conglomerate_of_Bowel_Loops",
    "Ileus",
    "Coprostasis",
    "Meteorism",
    "Enteritis",
)
"""Non-proxy abdominal US features (excludes diameter, perforation and abscess)."""

ALL_TABULAR_FEATURES: tuple[str, ...] = (
    CLINICAL_LAB_FEATURES + STRUCTURED_US_FEATURES
)
"""Full leakage-screened tabular feature vector (45 numeric columns)."""

EXCLUDED_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "Diagnosis",
    "Management",
    "Severity",
    "Diagnosis_Presumptive",
    "Length_of_Stay",
    "Alvarado_Score",
    "Pediatric_Appendicitis_Score",
    "Appendix_Diameter",
    "Perforation",
    "Appendicular_Abscess",
    "US_Number",
    "Abscess_Location",
    "Lymph_Nodes_Location",
    "Gynecological_Findings",
)
"""Outcome, label-defining US proxy, post-discharge, score, ID and text exclusions."""

_BINARY_TRUE = frozenset({"yes", "true", "1", "1.0", "positive"})
_BINARY_FALSE = frozenset({"no", "false", "0", "0.0", "negative"})
_URINE_MAP = {"no": 0.0, "neg": 0.0, "+": 1.0, "++": 2.0, "+++": 3.0}
_PERITONITIS_MAP = {
    "no": 0.0,
    "local": 1.0,
    "localized": 1.0,
    "generalized": 2.0,
}
_WALL_LAYERS_MAP = {
    "intact": 0.0,
    "regular": 0.0,
    "partially raised": 1.0,
    "raised": 2.0,
    "upset": 2.0,
    "irregular": 2.0,
}
_PERFUSION_MAP = {
    "no": 0.0,
    "hypoperfused": 1.0,
    "present": 2.0,
    "unremarkable": 2.0,
    "hyperperfused": 3.0,
}
_SUSPECTED_TRINARY = {"no": 0.0, "suspected": 0.5, "yes": 1.0}


def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    return bool(
        isinstance(val, str)
        and val.strip().lower() in ("", "na", "nan", "none")
    )


def _to_float(val: Any) -> float:
    if _is_missing(val):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    try:
        out = float(val)
    except (TypeError, ValueError):
        return float("nan")
    return out if math.isfinite(out) else float("nan")


def _to_binary(val: Any) -> float:
    if _is_missing(val):
        return float("nan")
    if isinstance(val, (bool, np.bool_)):
        return 1.0 if bool(val) else 0.0
    if isinstance(val, (int, float, np.number)) and float(val) in (0.0, 1.0):
        return float(val)
    norm = str(val).strip().lower()
    if norm in _BINARY_TRUE:
        return 1.0
    if norm in _BINARY_FALSE:
        return 0.0
    return float("nan")


def _to_mapped(val: Any, table: Mapping[str, float]) -> float:
    if _is_missing(val):
        return float("nan")
    return table.get(str(val).strip().lower(), float("nan"))


def _parse_ultrasound_paths(raw: Any) -> list[str]:
    if _is_missing(raw):
        return []
    if isinstance(raw, str):
        text = raw.strip()
        if text.startswith("["):
            parsed = json.loads(text)
            return [str(p) for p in parsed if not _is_missing(p)]
        return [text]
    if isinstance(raw, Sequence):
        return [str(p) for p in raw if not _is_missing(p)]
    return []


class MultiViewUltrasoundProcessor(FeatureProcessor):
    """Load and zero-pad multi-view B-mode / Doppler ultrasound studies.

    Converts up to ``max_views`` image paths per admission to RGB, resizes each
    view to ``(image_size, image_size)``, scales pixel intensities to
    ``float32`` in ``[0, 1]``, and pads missing views with zeros so every
    sample has fixed tensor shape ``(max_views, 3, image_size, image_size)``.
    No image filenames are retained in processed tensors.

    Args:
        image_size: Target height and width in pixels (``>= 8``).
        max_views: Maximum ultrasound views retained per admission (``>= 1``).

    Examples:
        >>> from pyhealth.tasks import MultiViewUltrasoundProcessor
        >>> proc = MultiViewUltrasoundProcessor(image_size=32, max_views=3)
        >>> tuple(proc.process([]).shape)
        (3, 3, 32, 32)
    """

    stores_tensor: bool = True
    learns_statistics: bool = False

    def __init__(self, image_size: int = 64, max_views: int = 4) -> None:
        if isinstance(image_size, bool) or int(image_size) < 8:
            raise ValueError(f"image_size must be an integer >= 8, got {image_size!r}")
        if isinstance(max_views, bool) or int(max_views) < 1:
            raise ValueError(f"max_views must be an integer >= 1, got {max_views!r}")
        self.image_size = int(image_size)
        self.max_views = int(max_views)

    def process(self, value: Any) -> torch.Tensor:
        """Convert ``value`` (paths list or JSON string) into a 4D tensor."""
        paths = _parse_ultrasound_paths(value)[: self.max_views]
        out = torch.zeros(
            (self.max_views, 3, self.image_size, self.image_size),
            dtype=torch.float32,
        )
        for idx, raw_path in enumerate(paths):
            img_path = Path(raw_path)
            if not img_path.is_file():
                raise FileNotFoundError(f"Ultrasound view not found: {img_path}")
            with Image.open(img_path) as img:
                rgb = img.convert("RGB").resize(
                    (self.image_size, self.image_size),
                    Image.Resampling.BILINEAR,
                )
                arr = np.asarray(rgb, dtype=np.float32) / 255.0
            out[idx] = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return out

    def schema(self) -> tuple[str, ...]:
        return ("value",)

    def is_token(self) -> bool:
        return False

    def dim(self) -> tuple[int, ...]:
        return (4,)

    def spatial(self) -> tuple[bool, ...]:
        return (False, False, True, True)

    def __repr__(self) -> str:
        return (
            f"MultiViewUltrasoundProcessor(image_size={self.image_size}, "
            f"max_views={self.max_views})"
        )


def _encode_stool(val: Any) -> tuple[float, float]:
    if _is_missing(val):
        return float("nan"), float("nan")
    norm = str(val).strip().lower()
    has_diarrhea = 1.0 if "diarrhea" in norm else 0.0
    has_constip = 1.0 if ("constipation" in norm or "obstipation" in norm) else 0.0
    if norm == "normal" or has_diarrhea or has_constip:
        return has_diarrhea, has_constip
    return float("nan"), float("nan")


def _encode_sex_value(val: Any) -> tuple[float, str]:
    if _is_missing(val):
        return float("nan"), "unknown"
    norm = str(val).strip().lower()
    if norm in ("female", "f"):
        return 1.0, "F"
    if norm in ("male", "m"):
        return 0.0, "M"
    return float("nan"), "unknown"


def _format_age_group(age: float, bins: tuple[float, ...]) -> str:
    if not math.isfinite(age):
        return "unknown"
    for idx, edge in enumerate(bins):
        if age <= edge:
            if idx == 0:
                return f"<={edge:g}"
            prev = bins[idx - 1]
            return f"({prev:g}, {edge:g}]"
    return f">{bins[-1]:g}"


def _encode_tabular_row(
    event: Mapping[str, Any],
) -> tuple[dict[str, float], dict[str, float], str, float]:
    """Encode all 45 leakage-free numeric features plus bedside score items."""
    neut_pct = _to_float(event.get("Neutrophil_Percentage"))
    seg_neut = _to_float(event.get("Segmented_Neutrophils"))
    if math.isnan(neut_pct) and not math.isnan(seg_neut):
        neut_pct = seg_neut
    neutrophilia = _to_binary(event.get("Neutrophilia"))
    if math.isnan(neutrophilia) and not math.isnan(neut_pct):
        neutrophilia = 1.0 if neut_pct >= 75.0 else 0.0

    sex_num, sex_code = _encode_sex_value(event.get("Sex"))
    age_val = _to_float(event.get("Age"))
    diarrhea, constip = _encode_stool(event.get("Stool"))

    values: dict[str, float] = {
        "Migratory_Pain": _to_binary(event.get("Migratory_Pain")),
        "Loss_of_Appetite": _to_binary(event.get("Loss_of_Appetite")),
        "Nausea": _to_binary(event.get("Nausea")),
        "Lower_Right_Abd_Pain": _to_binary(event.get("Lower_Right_Abd_Pain")),
        "Contralateral_Rebound_Tenderness": _to_binary(
            event.get("Contralateral_Rebound_Tenderness")
        ),
        "Coughing_Pain": _to_binary(event.get("Coughing_Pain")),
        "Body_Temperature": _to_float(event.get("Body_Temperature")),
        "WBC_Count": _to_float(event.get("WBC_Count")),
        "Neutrophil_Percentage": neut_pct,
        "Neutrophilia": neutrophilia,
        "Age": age_val,
        "Sex": sex_num,
        "Height": _to_float(event.get("Height")),
        "Weight": _to_float(event.get("Weight")),
        "BMI": _to_float(event.get("BMI")),
        "Ipsilateral_Rebound_Tenderness": _to_binary(
            event.get("Ipsilateral_Rebound_Tenderness")
        ),
        "Psoas_Sign": _to_binary(event.get("Psoas_Sign")),
        "Dysuria": _to_binary(event.get("Dysuria")),
        "Peritonitis": _to_mapped(event.get("Peritonitis"), _PERITONITIS_MAP),
        "Stool_diarrhea": diarrhea,
        "Stool_constipation": constip,
        "Segmented_Neutrophils": seg_neut,
        "RBC_Count": _to_float(event.get("RBC_Count")),
        "Hemoglobin": _to_float(event.get("Hemoglobin")),
        "RDW": _to_float(event.get("RDW")),
        "Thrombocyte_Count": _to_float(event.get("Thrombocyte_Count")),
        "CRP": _to_float(event.get("CRP")),
        "Ketones_in_Urine": _to_mapped(event.get("Ketones_in_Urine"), _URINE_MAP),
        "RBC_in_Urine": _to_mapped(event.get("RBC_in_Urine"), _URINE_MAP),
        "WBC_in_Urine": _to_mapped(event.get("WBC_in_Urine"), _URINE_MAP),
        "US_Performed": _to_binary(event.get("US_Performed")),
        "Appendix_on_US": _to_binary(event.get("Appendix_on_US")),
        "Free_Fluids": _to_binary(event.get("Free_Fluids")),
        "Appendix_Wall_Layers": _to_mapped(
            event.get("Appendix_Wall_Layers"), _WALL_LAYERS_MAP
        ),
        "Target_Sign": _to_binary(event.get("Target_Sign")),
        "Appendicolith": _to_mapped(event.get("Appendicolith"), _SUSPECTED_TRINARY),
        "Perfusion": _to_mapped(event.get("Perfusion"), _PERFUSION_MAP),
        "Surrounding_Tissue_Reaction": _to_binary(
            event.get("Surrounding_Tissue_Reaction")
        ),
        "Pathological_Lymph_Nodes": _to_binary(
            event.get("Pathological_Lymph_Nodes")
        ),
        "Bowel_Wall_Thickening": _to_binary(event.get("Bowel_Wall_Thickening")),
        "Conglomerate_of_Bowel_Loops": _to_binary(
            event.get("Conglomerate_of_Bowel_Loops")
        ),
        "Ileus": _to_binary(event.get("Ileus")),
        "Coprostasis": _to_binary(event.get("Coprostasis")),
        "Meteorism": _to_binary(event.get("Meteorism")),
        "Enteritis": _to_binary(event.get("Enteritis")),
    }
    score_items = {
        "migratory_pain": values["Migratory_Pain"],
        "loss_of_appetite": values["Loss_of_Appetite"],
        "nausea": values["Nausea"],
        "lower_right_abd_pain": values["Lower_Right_Abd_Pain"],
        "contralateral_rebound_tenderness": values[
            "Contralateral_Rebound_Tenderness"
        ],
        "coughing_pain": values["Coughing_Pain"],
        "body_temperature": values["Body_Temperature"],
        "wbc_count": values["WBC_Count"],
        "neutrophil_percentage": values["Neutrophil_Percentage"],
        "neutrophilia": values["Neutrophilia"],
    }
    return values, score_items, sex_code, age_val


_FEATURE_CATALOG: dict[str, tuple[str, str, str, str]] = {
    "Migratory_Pain": ("pain migration to RLQ", "clinical", "+", ""),
    "Loss_of_Appetite": ("anorexia", "clinical", "+", ""),
    "Nausea": ("nausea or vomiting", "clinical", "+", ""),
    "Lower_Right_Abd_Pain": ("tenderness in RLQ", "clinical", "+", ""),
    "Contralateral_Rebound_Tenderness": ("rebound pain", "clinical", "+", ""),
    "Coughing_Pain": ("cough tenderness in RLQ", "clinical", "+", ""),
    "Body_Temperature": ("body temperature", "clinical", "+", "degC"),
    "WBC_Count": ("white blood cell count", "laboratory", "+", "10^3/uL"),
    "Neutrophil_Percentage": ("neutrophil share", "laboratory", "+", "%"),
    "Neutrophilia": ("neutrophils >= 75%", "laboratory", "+", ""),
    "Age": ("age at admission", "demographics", "", "years"),
    "Sex": ("sex (1=female, 0=male)", "demographics", "", ""),
    "Height": ("standing height", "demographics", "", "cm"),
    "Weight": ("body weight", "demographics", "", "kg"),
    "BMI": ("body mass index", "demographics", "", "kg/m^2"),
    "Ipsilateral_Rebound_Tenderness": ("ipsilateral rebound", "clinical", "+", ""),
    "Psoas_Sign": ("psoas sign", "clinical", "+", ""),
    "Dysuria": ("dysuria", "clinical", "", ""),
    "Peritonitis": ("abdominal guarding (0/1/2)", "clinical", "+", ""),
    "Stool_diarrhea": ("diarrhea reported", "clinical", "", ""),
    "Stool_constipation": ("constipation reported", "clinical", "", ""),
    "Segmented_Neutrophils": ("segmented neutrophils", "laboratory", "+", "%"),
    "RBC_Count": ("red blood cell count", "laboratory", "", "10^6/uL"),
    "Hemoglobin": ("hemoglobin", "laboratory", "", "g/dL"),
    "RDW": ("red cell distribution width", "laboratory", "+", "%"),
    "Thrombocyte_Count": ("platelet count", "laboratory", "", "10^3/uL"),
    "CRP": ("C-reactive protein", "laboratory", "+", "mg/L"),
    "Ketones_in_Urine": ("urine ketones (0..3)", "laboratory", "+", ""),
    "RBC_in_Urine": ("urine erythrocytes (0..3)", "laboratory", "", ""),
    "WBC_in_Urine": ("urine leukocytes (0..3)", "laboratory", "", ""),
    "US_Performed": ("ultrasound performed", "ultrasound", "", ""),
    "Appendix_on_US": ("appendix visualized on US", "ultrasound", "+", ""),
    "Free_Fluids": ("free intraperitoneal fluid", "ultrasound", "+", ""),
    "Appendix_Wall_Layers": ("wall layer irregularity", "ultrasound", "+", ""),
    "Target_Sign": ("axial target sign", "ultrasound", "+", ""),
    "Appendicolith": ("appendicolith on US", "ultrasound", "+", ""),
    "Perfusion": ("Doppler wall perfusion (0..3)", "ultrasound", "+", ""),
    "Surrounding_Tissue_Reaction": ("periappendiceal fat", "ultrasound", "+", ""),
    "Pathological_Lymph_Nodes": ("enlarged lymph nodes", "ultrasound", "", ""),
    "Bowel_Wall_Thickening": ("bowel wall edema", "ultrasound", "+", ""),
    "Conglomerate_of_Bowel_Loops": ("bowel loop mass", "ultrasound", "+", ""),
    "Ileus": ("sonographic ileus", "ultrasound", "+", ""),
    "Coprostasis": ("fecal impaction", "ultrasound", "", ""),
    "Meteorism": ("intestinal gas", "ultrasound", "", ""),
    "Enteritis": ("sonographic enteritis", "ultrasound", "-", ""),
}

_SURGICAL_MANAGEMENT = frozenset(
    {"primary surgical", "secondary surgical", "simultaneous appendectomy"}
)


def _validate_age_bins(age_bins: Sequence[float]) -> tuple[float, ...]:
    if isinstance(age_bins, (str, bytes)) or not isinstance(age_bins, Sequence):
        raise TypeError("age_bins must be a non-empty sequence of numbers.")
    edges: list[float] = []
    for raw in age_bins:
        if isinstance(raw, (bool, np.bool_)) or not isinstance(raw, Real):
            raise TypeError(f"age_bins entries must be real numbers, got {raw!r}.")
        val = float(raw)
        if not math.isfinite(val):
            raise ValueError(f"age_bins entries must be finite, got {raw!r}.")
        edges.append(val)
    if not edges or any(b <= a for a, b in itertools.pairwise(edges)):
        raise ValueError(f"age_bins must be strictly increasing, got {edges}.")
    return tuple(edges)


class PediatricAppendicitisTask(BaseTask):
    """Pediatric appendicitis diagnosis, management and severity prediction.

    Builds admission-level samples from
    :class:`~pyhealth.datasets.RegensburgPediatricAppendicitisDataset` (UCI 938
    / Zenodo ``10.5281/zenodo.7711412``) for the RQ6 comparison of validated
    bedside clinical scores against learned tabular and multimodal models
    (:doc:`/research/rq6_clinical_scores`).

    Post-discharge and clinician-conclusion columns (``Length_of_Stay``,
    ``Diagnosis_Presumptive``, all three outcome columns, ``US_Number``,
    free-text notes, and the composite ``Alvarado_Score`` /
    ``Pediatric_Appendicitis_Score`` totals) are strictly excluded from
    ``features``. The recorded scores and unnormalized bedside items are
    attached outside ``input_schema`` (``alvarado_score``, ``pas_score``,
    ``score_items``) so rule-based score models can evaluate them on the exact
    same patient splits without exposing them to learned models.

    Citations:
        - Dataset: Marcinkevics et al. (2023), Zenodo
          https://doi.org/10.5281/zenodo.7711412 and UCI 938
          https://archive.ics.uci.edu/dataset/938/regensburg+pediatric+appendicitis
        - Alvarado score: Alvarado, A. (1986). *Annals of Emergency Medicine*,
          15(5), 557-564. https://doi.org/10.1016/S0196-0644(86)80993-3
        - Pediatric Appendicitis Score: Samuel, M. (2002). *Journal of
          Pediatric Surgery*, 37(6), 877-881.
          https://doi.org/10.1053/jpsu.2002.32893

    Args:
        target: Outcome to predict: ``"diagnosis"`` (appendicitis vs no
            appendicitis), ``"management"`` (operative vs conservative, or
            3-class), or ``"severity"`` (complicated vs uncomplicated).
        feature_set: Tabular input tier: ``"score_inputs"`` (10 bedside items),
            ``"clinical_lab"`` (default; all 30 pre-imaging admission
            demographic, physical-exam and blood/urine laboratory variables),
            or ``"all_tabular"`` (45 variables adding 15 pre-operative
            sonographic signs for ``"management"`` and ``"severity"`` only;
            disallowed on ``"diagnosis"`` because conservative-arm ``Diagnosis``
            in Regensburg was adjudicated from the same ultrasound exam).
        management_scheme: ``"binary"`` (any surgical management -> ``1``,
            conservative -> ``0``) or ``"multiclass"`` (``"conservative"``,
            ``"primary surgical"``, ``"secondary surgical"``, grouping the
            single ``"simultaneous appendectomy"`` case into primary surgery).
        include_ultrasound: Add ``"ultrasound"`` multi-view tensors and
            ``"ultrasound_mask"`` view-presence masks to ``input_schema``
            (supported on ``"management"`` and ``"severity"``; disallowed
            on ``"diagnosis"`` because conservative-arm ``Diagnosis`` was
            adjudicated using the diagnostic ultrasound exam).
        max_views: Maximum ultrasound views retained per admission.
        image_size: Spatial height and width of resized ultrasound views.
        require_ultrasound: Keep only admissions with ``>= 1`` ultrasound view.
        require_scores: Keep only admissions where both clinician-recorded
            ``Alvarado_Score`` and ``Pediatric_Appendicitis_Score`` are non-NaN.
        normalize_features: When ``True`` (default), z-score normalize
            ``features`` on training patients, append missingness indicators,
            and impute missing entries with ``0.0`` (the training mean).
        age_bins: Cutpoints (years) defining ``age_group`` subgroup labels.

    Examples:
        >>> from pyhealth.tasks import PediatricAppendicitisTask
        >>> task = PediatricAppendicitisTask(
        ...     target="diagnosis", feature_set="score_inputs"
        ... )
        >>> task.task_name, len(task.feature_names)
        ('pediatric_appendicitis_diagnosis', 10)
    """

    def __init__(
        self,
        target: Literal["diagnosis", "management", "severity"] = "diagnosis",
        feature_set: Literal["score_inputs", "clinical_lab", "all_tabular"] = (
            "clinical_lab"
        ),
        management_scheme: Literal["binary", "multiclass"] = "binary",
        include_ultrasound: bool = False,
        max_views: int = 4,
        image_size: int = 64,
        require_ultrasound: bool = False,
        require_scores: bool = False,
        normalize_features: bool = True,
        age_bins: Sequence[float] = (9.0, 13.0),
    ) -> None:
        if target not in APPENDICITIS_TARGETS:
            raise ValueError(
                f"target must be one of {APPENDICITIS_TARGETS}, got {target!r}."
            )
        if feature_set not in APPENDICITIS_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {APPENDICITIS_FEATURE_SETS}, "
                f"got {feature_set!r}."
            )
        if target == "diagnosis" and (
            feature_set == "all_tabular" or include_ultrasound
        ):
            raise ValueError(
                "target='diagnosis' restricts inputs to pre-ultrasound "
                "feature_set='score_inputs' or 'clinical_lab' with "
                "include_ultrasound=False because non-operative Diagnosis "
                "in Regensburg was adjudicated using follow-up and "
                "diagnostic ultrasonography; use target='management' or "
                "'severity' for post-ultrasound tabular or image inputs."
            )
        if management_scheme not in ("binary", "multiclass"):
            raise ValueError(
                "management_scheme must be 'binary' or 'multiclass', "
                f"got {management_scheme!r}."
            )
        if isinstance(max_views, bool) or int(max_views) < 1:
            raise ValueError(f"max_views must be >= 1, got {max_views!r}.")
        if isinstance(image_size, bool) or int(image_size) < 8:
            raise ValueError(f"image_size must be >= 8, got {image_size!r}.")

        self.target = target
        self.feature_set = feature_set
        self.management_scheme = management_scheme
        self.include_ultrasound = bool(include_ultrasound)
        self.max_views = int(max_views)
        self.image_size = int(image_size)
        self.require_ultrasound = bool(require_ultrasound)
        self.require_scores = bool(require_scores)
        self.normalize_features = bool(normalize_features)
        self.age_bins = _validate_age_bins(age_bins)
        self.task_name = f"pediatric_appendicitis_{target}"

        if feature_set == "score_inputs":
            self.feature_names = SCORE_INPUT_FEATURES
        elif feature_set == "clinical_lab":
            self.feature_names = CLINICAL_LAB_FEATURES
        else:
            self.feature_names = ALL_TABULAR_FEATURES

        feat_spec: Any = (
            (
                "tensor",
                {
                    "normalization": "zscore",
                    "missing_indicators": True,
                    "impute_strategy": "zero",
                },
            )
            if self.normalize_features
            else "tensor"
        )
        self.input_schema: dict[str, Any] = {"features": feat_spec}
        if self.include_ultrasound:
            self.input_schema["ultrasound"] = (
                MultiViewUltrasoundProcessor,
                {"image_size": self.image_size, "max_views": self.max_views},
            )
            self.input_schema["ultrasound_mask"] = "tensor"

        is_multiclass = (
            self.target == "management" and self.management_scheme == "multiclass"
        )
        self.output_schema: dict[str, Any] = {
            "label": "multiclass" if is_multiclass else "binary"
        }

    def _encode_label(self, event: Mapping[str, Any]) -> int | str | None:
        if self.target == "diagnosis":
            raw = event.get("Diagnosis")
            if _is_missing(raw):
                return None
            norm = str(raw).strip().lower()
            if norm == "appendicitis":
                return 1
            if norm == "no appendicitis":
                return 0
            return None
        if self.target == "severity":
            raw = event.get("Severity")
            if _is_missing(raw):
                return None
            norm = str(raw).strip().lower()
            if norm == "complicated":
                return 1
            if norm == "uncomplicated":
                return 0
            return None
        raw = event.get("Management")
        if _is_missing(raw):
            return None
        norm = str(raw).strip().lower()
        if self.management_scheme == "binary":
            if norm == "conservative":
                return 0
            if norm in _SURGICAL_MANAGEMENT:
                return 1
            return None
        if norm == "simultaneous appendectomy":
            return "primary surgical"
        if norm in ("conservative", "primary surgical", "secondary surgical"):
            return norm
        return None

    def task_card(self) -> TaskCard:
        """Describe cohort, index time, outcome, exclusions and feature map."""
        feat_infos = {
            name: FeatureInfo(
                meaning=_FEATURE_CATALOG[name][0],
                group=_FEATURE_CATALOG[name][1],
                direction=_FEATURE_CATALOG[name][2],
                unit=_FEATURE_CATALOG[name][3],
            )
            for name in self.feature_names
        }
        return TaskCard(
            population=(
                (
                    "Pediatric admissions (ages 0-18 y) evaluated for suspected "
                    "acute appendicitis"
                ),
                "Regensburg Pediatric Appendicitis cohort (UCI 938)",
            ),
            prediction_time=(
                "Initial emergency/surgical workup after clinical exam and labs"
                if self.feature_set != "all_tabular" and not self.include_ultrasound
                else "Initial workup including abdominal ultrasonography",
                "Matches clinician bedside scoring vs post-US decision point",
            ),
            outcome=(
                f"{self.target} ({self.management_scheme})"
                if self.target == "management"
                else self.target
            ),
            horizon="Index hospital admission",
            exclusions=[
                ("Missing outcome label", "Unlabeled admissions cannot be scored"),
                (
                    (
                        "Post-discharge Length_of_Stay, Diagnosis_Presumptive, "
                        "label-defining US criteria (Appendix_Diameter, Perforation, "
                        "Appendicular_Abscess), "
                        "recorded score totals, US_Number, and free-text notes"
                    ),
                    (
                        "Excluded from model features to prevent "
                        "target/post-outcome leakage"
                    ),
                ),
            ],
            features=feat_infos,
            columns={"features": list(self.feature_names)},
            notes=(
                "Operated admissions in Regensburg were labeled by surgical "
                "pathology whereas conservatively managed admissions were "
                "adjudicated using clinical follow-up and abdominal ultrasound "
                "(including appendix diameter >= 6 mm). Accordingly, "
                "target='diagnosis' restricts inputs to pre-imaging tiers "
                "(score_inputs or clinical_lab with include_ultrasound=False), "
                "while Appendix_Diameter, Perforation and Appendicular_Abscess "
                "are excluded across every target and tier."
            ),
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Convert one patient's ``appendicitis`` events into task samples."""
        events = patient.get_events(event_type="appendicitis")
        samples: list[dict[str, Any]] = []
        for event in events:
            event_dict = event if isinstance(event, Mapping) else event.attr_dict
            label = self._encode_label(event_dict)
            if label is None:
                continue
            us_paths = _parse_ultrasound_paths(event_dict.get("ultrasound_paths"))
            if self.require_ultrasound and not us_paths:
                continue
            alv_raw = _to_float(event_dict.get("Alvarado_Score"))
            pas_raw = _to_float(event_dict.get("Pediatric_Appendicitis_Score"))
            if math.isnan(pas_raw):
                pas_raw = _to_float(event_dict.get("Paedriatic_Appendicitis_Score"))
            if self.require_scores and (math.isnan(alv_raw) or math.isnan(pas_raw)):
                continue

            values, score_items, sex_code, age_val = _encode_tabular_row(event_dict)
            sample: dict[str, Any] = {
                "patient_id": str(patient.patient_id),
                "features": [values[col] for col in self.feature_names],
                "label": label,
                "sex": sex_code,
                "age": age_val,
                "age_group": _format_age_group(age_val, self.age_bins),
                "alvarado_score": alv_raw,
                "pas_score": pas_raw,
                "score_items": score_items,
            }
            if self.include_ultrasound:
                sample["ultrasound"] = us_paths[: self.max_views]
                sample["ultrasound_mask"] = [
                    1.0 if idx < len(us_paths) else 0.0
                    for idx in range(self.max_views)
                ]
            samples.append(sample)
        return samples
