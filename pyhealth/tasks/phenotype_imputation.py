"""Phenotype imputation task for ML-assisted GWAS.

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

Description:
    Predict a target phenotype from biomarkers. Train on the labeled cohort
    (people with a measured phenotype), then use the model to fill in
    (impute) the phenotype for the unlabeled cohort (people who only have
    biomarkers). The imputed phenotype can then be used in a GWAS, as
    studied in the paper above.
"""

from typing import Any, ClassVar

from .base_task import BaseTask

COHORTS = ("labeled", "unlabeled")


class PhenotypeImputation(BaseTask):
    """Biomarkers -> target phenotype (a regression task).

    Works with :class:`~pyhealth.datasets.GWASProxySimDataset`. Run the task
    twice: once with ``cohort="labeled"`` to get training samples, and once
    with ``cohort="unlabeled"`` to get the people whose phenotype will be
    imputed.

    Args:
        cohort: ``"labeled"`` or ``"unlabeled"``. Only people of this cohort
            produce samples.

    Attributes:
        task_name (str): Name of the task.
        input_schema (dict[str, str]): ``biomarkers`` is a tensor of numbers.
        output_schema (dict[str, str]): ``phenotype`` is a real number.

    Note:
        Unlabeled people have no measured phenotype. Their sample gets the
        placeholder label 0.0 only because PyHealth samples need a label. The
        value is meaningless: use the model's prediction for them, never the
        label. The patient id of each sample identifies the person.

    Examples:
        >>> from pyhealth.datasets import GWASProxySimDataset
        >>> from pyhealth.tasks import PhenotypeImputation
        >>> dataset = GWASProxySimDataset(root="/path/to/empty_folder")
        >>> samples = dataset.set_task(PhenotypeImputation(cohort="labeled"))
        >>> samples[0]["biomarkers"].shape
        torch.Size([5])
    """

    task_name: str = "PhenotypeImputation"
    input_schema: ClassVar[dict[str, str]] = {"biomarkers": "tensor"}
    output_schema: ClassVar[dict[str, str]] = {"phenotype": "regression"}

    def __init__(self, cohort: str = "labeled") -> None:
        super().__init__()
        if cohort not in COHORTS:
            raise ValueError(f"cohort must be one of {COHORTS}, got '{cohort}'")
        self.cohort = cohort

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Turns one person into at most one sample.

        Args:
            patient: A person from :class:`GWASProxySimDataset`.

        Returns:
            A list with one sample (``patient_id``, ``biomarkers``,
            ``phenotype``), or an empty list if the person belongs to the
            other cohort, has no biomarkers, or (labeled cohort) has no
            phenotype.
        """
        samples: list[dict[str, Any]] = []
        for event in patient.get_events(event_type="individuals"):
            if getattr(event, "cohort", None) != self.cohort:
                continue

            text = str(getattr(event, "biomarkers", "") or "")
            if text == "" or text == "nan":
                continue
            biomarkers = [float(value) for value in text.split(";")]

            if self.cohort == "labeled":
                raw = getattr(event, "phenotype", None)
                if raw is None or str(raw) in ("", "nan", "None"):
                    continue
                phenotype = float(raw)
            else:
                phenotype = 0.0  # placeholder, see the class note

            samples.append(
                {
                    "patient_id": patient.patient_id,
                    "biomarkers": biomarkers,
                    "phenotype": phenotype,
                }
            )
        return samples
