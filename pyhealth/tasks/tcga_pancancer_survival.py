# Contributors: Siddhi Jhunjhunwala (NetID: siddhij2, siddhij2@illinois.edu),
#               Kaushal Vyas (NetID: kpvyas2, kpvyas2@illinois.edu)
# Paper: Song et al. (2025), "Multimodal Cancer Modeling in the Age of
#        Foundation Model Embeddings", ML4H, PMLR 297.
#        https://arxiv.org/abs/2505.07683
"""Multimodal survival task for the pan-cancer TCGA dataset.

This module adds :class:`TCGAPanCancerSurvivalPrediction`, a censored
time-to-event task for :class:`~pyhealth.datasets.TCGAPanCancerDataset`. It
reproduces the label definition and clinical features of:

    Song, S., Borjigin-Wang, M., Madejski, I., and Grossman, R. L. (2025).
    Multimodal Cancer Modeling in the Age of Foundation Model Embeddings.
    Proceedings of Machine Learning for Health (ML4H), PMLR 297.
    https://arxiv.org/abs/2505.07683

How it differs from the existing TCGA tasks:

* :class:`~pyhealth.tasks.CancerSurvivalPrediction` predicts a binary
  alive/deceased status for prostate cancer only.
* :class:`~pyhealth.tasks.TCGASurvivalPrediction` takes only a cached 256-d
  BulkRNABert embedding.
* This task combines the paper's clinical features (demographics and cancer
  type) with raw gene expression and pathology report text, and also
  supports fixed-horizon mortality labels.

Survival outputs follow the PyHealth 2.1 convention used by
:class:`~pyhealth.tasks.MetabricSurvivalPrediction` and
:class:`~pyhealth.models.SurvivalMDN`: ``duration`` and ``event`` are
``"tensor"`` outputs, so the model computes its own survival loss.
"""

from typing import Any, ClassVar, Dict, List, Optional, Sequence

from pyhealth.data import Patient

from .base_task import BaseTask

# Fixed category orders so one-hot vectors line up across patients, runs and
# data subsets. Unseen values fall into the last ("not reported") slot.
AGE_BIN_EDGES: List[float] = [20.0, 40.0, 60.0, 80.0]
SEX_CATEGORIES: List[str] = ["female", "male"]
RACE_CATEGORIES: List[str] = [
    "white",
    "black or african american",
    "asian",
    "american indian or alaska native",
    "native hawaiian or other pacific islander",
    "unknown",
    "not reported",
]
ETHNICITY_CATEGORIES: List[str] = [
    "not hispanic or latino",
    "hispanic or latino",
    "unknown",
    "not reported",
]
TCGA_PROJECTS: List[str] = [
    "TCGA-ACC", "TCGA-BLCA", "TCGA-BRCA", "TCGA-CESC", "TCGA-CHOL",
    "TCGA-COAD", "TCGA-DLBC", "TCGA-ESCA", "TCGA-GBM", "TCGA-HNSC",
    "TCGA-KICH", "TCGA-KIRC", "TCGA-KIRP", "TCGA-LAML", "TCGA-LGG",
    "TCGA-LIHC", "TCGA-LUAD", "TCGA-LUSC", "TCGA-MESO", "TCGA-OV",
    "TCGA-PAAD", "TCGA-PCPG", "TCGA-PRAD", "TCGA-READ", "TCGA-SARC",
    "TCGA-SKCM", "TCGA-STAD", "TCGA-TGCT", "TCGA-THCA", "TCGA-THYM",
    "TCGA-UCEC", "TCGA-UCS", "TCGA-UVM",
]  # fmt: skip

VALID_FEATURES = ("demographics", "cancer_type", "expression", "report")
VALID_LABEL_TYPES = ("time_to_event", "horizon")
DEMOGRAPHICS_DIM = len(AGE_BIN_EDGES) + 1 + 2 + 7 + 4  # 18
CANCER_TYPE_DIM = len(TCGA_PROJECTS) + 1  # 34, including "other"


def _get_attr(event: Any, name: str) -> Any:
    """Reads an attribute from a PyHealth event.

    Args:
        event: A PyHealth ``Event``.
        name: Attribute name.

    Returns:
        The attribute value, or ``None`` if absent.
    """
    attr_dict = getattr(event, "attr_dict", None)
    if isinstance(attr_dict, dict):
        return attr_dict.get(name)
    try:
        return event[name]
    except (KeyError, TypeError, IndexError):
        return getattr(event, name, None)


def _is_missing(value: Any) -> bool:
    """Returns True for None, NaN, pandas NA and empty strings."""
    if value is None:
        return True
    try:
        if value != value:  # NaN and pd.NA-like values
            return True
    except TypeError:
        return True  # pd.NA raises on comparison
    return isinstance(value, str) and value.strip().lower() in {
        "", "nan", "none", "<na>",
    }  # fmt: skip


def one_hot(value: Optional[str], categories: Sequence[str]) -> List[float]:
    """One-hot encodes a category, sending unknown values to the last slot.

    Args:
        value: Category value (case-insensitive).
        categories: Ordered category list. The last entry is the fallback.

    Returns:
        A list of floats with a single 1.0.

    Examples:
        >>> one_hot("MALE", ["female", "male"])
        [0.0, 1.0]
    """
    lookup = {c.lower(): i for i, c in enumerate(categories)}
    key = "" if _is_missing(value) else str(value).strip().lower()
    vec = [0.0] * len(categories)
    vec[lookup.get(key, len(categories) - 1)] = 1.0
    return vec


def age_bin_one_hot(age_years: float) -> List[float]:
    """Encodes age into the paper's 20-year bins.

    Bins are [0, 20), [20, 40), [40, 60), [60, 80) and 80+.

    Args:
        age_years: Age at diagnosis in years.

    Returns:
        A one-hot list of length 5.

    Examples:
        >>> age_bin_one_hot(65.0)
        [0.0, 0.0, 0.0, 1.0, 0.0]
    """
    index = sum(age_years >= edge for edge in AGE_BIN_EDGES)
    vec = [0.0] * (len(AGE_BIN_EDGES) + 1)
    vec[index] = 1.0
    return vec


class TCGAPanCancerSurvivalPrediction(BaseTask):
    """Multimodal censored survival prediction for TCGA patients.

    Works with :class:`~pyhealth.datasets.TCGAPanCancerDataset`. Each patient
    produces one sample. Survival time runs from diagnosis to death
    (``event = 1``) or to last follow-up (``event = 0``), following Song et
    al. (2025).

    Feature groups (dense float vectors unless noted):

    * ``demographics`` (18): one-hot age bin (5), sex (2), race (7) and
      ethnicity (4), the paper's tabular clinical features.
    * ``cancer_type`` (34): one-hot TCGA project, plus an "other" slot.
    * ``expression``: log2(TPM + 1) of the ``n_genes`` most variable genes.
    * ``report``: raw pathology report text (needs the ``reports`` table).

    With ``concat_features=True`` the numeric groups are concatenated, in
    the order given, into one ``features`` vector. That is the input format
    of :class:`~pyhealth.models.SurvivalMDN`.

    Label types:

    * ``"time_to_event"``: ``duration`` (``[days / time_divisor]``) and
      ``event`` (``[1.0]`` for death, ``[0.0]`` for censoring), both
      ``"tensor"`` outputs.
    * ``"horizon"``: a binary ``label`` for death within ``horizon_days``.
      Patients censored before the horizon are skipped, since their outcome
      at the horizon is unknown.

    Args:
        features: Feature groups to include. Defaults to demographics,
            cancer type and expression.
        label_type: ``"time_to_event"`` or ``"horizon"``.
        horizon_days: Prediction horizon in days, required for horizon
            labels.
        n_genes: Number of genes to keep from the stored expression vector,
            which is ordered from most to least variable. ``None`` keeps all.
        concat_features: Emit one ``features`` vector instead of one key per
            group. Not allowed together with ``report``.
        time_divisor: Positive divisor applied to durations, e.g. ``365.25``
            for years. Default ``1.0`` (days).

    Raises:
        ValueError: If an argument is invalid.

    Examples:
        >>> from pyhealth.datasets import TCGAPanCancerDataset
        >>> from pyhealth.tasks import TCGAPanCancerSurvivalPrediction
        >>> dataset = TCGAPanCancerDataset(root="/data/tcga")  # doctest: +SKIP
        >>> task = TCGAPanCancerSurvivalPrediction(
        ...     features=["demographics", "expression"],
        ...     concat_features=True,
        ...     time_divisor=365.25,
        ... )
        >>> task.output_schema
        {'duration': 'tensor', 'event': 'tensor'}
        >>> samples = dataset.set_task(task)  # doctest: +SKIP
    """

    task_name: str = "TCGAPanCancerSurvivalPrediction"
    input_schema: ClassVar[Dict[str, str]] = {}
    output_schema: ClassVar[Dict[str, str]] = {}

    def __init__(
        self,
        features: Optional[Sequence[str]] = None,
        label_type: str = "time_to_event",
        horizon_days: Optional[float] = None,
        n_genes: Optional[int] = None,
        concat_features: bool = False,
        time_divisor: float = 1.0,
    ) -> None:
        super().__init__()
        features = list(features or ["demographics", "cancer_type", "expression"])
        if not features:
            raise ValueError("At least one feature group is required.")
        unknown = set(features) - set(VALID_FEATURES)
        if unknown:
            raise ValueError(
                f"Unknown features {sorted(unknown)}. "
                f"Choose from {list(VALID_FEATURES)}."
            )
        if label_type not in VALID_LABEL_TYPES:
            raise ValueError(
                f"label_type must be one of {list(VALID_LABEL_TYPES)}, "
                f"got {label_type!r}."
            )
        if label_type == "horizon" and (horizon_days is None or horizon_days <= 0):
            raise ValueError("horizon_days must be positive for horizon labels.")
        if n_genes is not None and n_genes <= 0:
            raise ValueError("n_genes must be a positive integer or None.")
        if concat_features and "report" in features:
            raise ValueError("concat_features cannot include the text 'report'.")
        if time_divisor <= 0:
            raise ValueError("time_divisor must be positive.")

        self.features = features
        self.label_type = label_type
        self.horizon_days = horizon_days
        self.n_genes = n_genes
        self.concat_features = concat_features
        self.time_divisor = float(time_divisor)

        if concat_features:
            self.input_schema = {"features": "tensor"}
        else:
            self.input_schema = {
                name: ("text" if name == "report" else "tensor") for name in features
            }
        if label_type == "horizon":
            self.output_schema = {"label": "binary"}
            self.task_name = (
                f"TCGAPanCancerSurvivalPrediction_{int(horizon_days)}d"
            )
        else:
            self.output_schema = {"duration": "tensor", "event": "tensor"}

    def _first_event(self, patient: Patient, table: str) -> Optional[Any]:
        """Returns the patient's single event from ``table``, if any."""
        events = patient.get_events(event_type=table)
        return events[0] if events else None

    def _demographics(self, clinical: Any) -> List[float]:
        """Builds the 18-dimensional demographic vector."""
        age = float(_get_attr(clinical, "age_at_diagnosis_years"))
        return (
            age_bin_one_hot(age)
            + one_hot(_get_attr(clinical, "gender"), SEX_CATEGORIES)
            + one_hot(_get_attr(clinical, "race"), RACE_CATEGORIES)
            + one_hot(_get_attr(clinical, "ethnicity"), ETHNICITY_CATEGORIES)
        )

    def _expression(self, expression_event: Any) -> List[float]:
        """Parses the stored expression string into floats."""
        raw = str(_get_attr(expression_event, "expression"))
        values = [float(v) for v in raw.split(",")]
        return values[: self.n_genes] if self.n_genes is not None else values

    def _labels(self, survival_days: float, event: int) -> Optional[Dict[str, Any]]:
        """Builds the label fields, or returns None if the sample is unusable."""
        if self.label_type == "time_to_event":
            return {
                "duration": [survival_days / self.time_divisor],
                "event": [float(event)],
            }
        if event == 1 and survival_days <= self.horizon_days:
            return {"label": 1}
        if survival_days >= self.horizon_days:
            return {"label": 0}
        return None  # censored before the horizon: outcome unknown

    def __call__(self, patient: Patient) -> List[Dict[str, Any]]:
        """Generates at most one sample for a patient.

        Args:
            patient: A PyHealth ``Patient`` from ``TCGAPanCancerDataset``.

        Returns:
            A list with one sample dict, or an empty list if the patient
            lacks a required table or a usable label.
        """
        clinical = self._first_event(patient, "clinical")
        if clinical is None:
            return []

        survival_days = _get_attr(clinical, "survival_days")
        event = _get_attr(clinical, "event")
        age = _get_attr(clinical, "age_at_diagnosis_years")
        if _is_missing(survival_days) or _is_missing(event) or _is_missing(age):
            return []
        survival_days = float(survival_days)
        if survival_days <= 0:
            return []  # survival models need strictly positive durations
        labels = self._labels(survival_days, int(float(event)))
        if labels is None:
            return []

        groups: Dict[str, Any] = {}
        if "demographics" in self.features:
            groups["demographics"] = self._demographics(clinical)
        if "cancer_type" in self.features:
            groups["cancer_type"] = one_hot(
                _get_attr(clinical, "project_id"), TCGA_PROJECTS + ["other"]
            )
        if "expression" in self.features:
            expression_event = self._first_event(patient, "expression")
            if expression_event is None:
                return []
            groups["expression"] = self._expression(expression_event)
        if "report" in self.features:
            report_event = self._first_event(patient, "reports")
            text = (
                None
                if report_event is None
                else _get_attr(report_event, "report_text")
            )
            if _is_missing(text):
                return []
            groups["report"] = str(text)

        sample: Dict[str, Any] = {"patient_id": patient.patient_id}
        if self.concat_features:
            sample["features"] = [v for name in self.features for v in groups[name]]
        else:
            sample.update(groups)
        sample.update(labels)
        return [sample]
