from datetime import datetime
from typing import ClassVar

from pyhealth.data.data import Patient

from .base_task import BaseTask

# Part of the cache key of the tasks that label stays with categorize_los, so that
# samples cached while day 14 was still in category 8 are rebuilt.
_LOS_CATEGORY_CACHE_VERSION = "two_week_boundary_v1"


def categorize_los(days: int):
    """Categorizes length of stay into 10 categories.

    One for ICU stays shorter than a day, seven day-long categories for each day of
    the first week, one for stays of over one week but less than two,
    and one for stays of over two weeks.

    These are the bins of the MIMIC-III benchmark of Harutyunyan et al. (2019):
    0-1, 1-2, ..., 7-8, 8-14 and 14+ days, each including its lower bound. A stay
    of exactly two weeks is therefore in the last category.

    Args:
        days: int, length of stay in whole days (a partial day is dropped)

    Returns:
        category: int, category of length of stay

    Examples:
        >>> from pyhealth.tasks.length_of_stay_prediction import categorize_los
        >>> [categorize_los(days) for days in (0, 1, 7, 8, 13, 14, 30)]
        [0, 1, 7, 8, 8, 9, 9]
    """
    # ICU stays shorter than a day
    if days < 1:
        return 0
    # each day of the first week
    elif 1 <= days <= 7:
        return days
    # stays of over one week but less than two
    elif 7 < days < 14:
        return 8
    # stays of two weeks or more
    else:
        return 9


class LengthOfStayPredictionMIMIC3(BaseTask):
    """Task for predicting length of stay using MIMIC-III dataset.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset`.

    Length of stay prediction aims at predicting the length of stay (in days) of the
    current hospital visit based on the clinical information from the visit
    (e.g., conditions and procedures).

    Attributes:
        task_name (str): The name of the task.
        input_schema (Dict[str, str]): The schema for input data, which includes:
            - conditions: A list of condition codes.
            - procedures: A list of procedure codes.
            - drugs: A list of drug codes.
        output_schema (Dict[str, str]): The schema for output data, which includes:
            - los: A multi-class label for length of stay category.

    Note that we define the task as a multi-class classification task with 10 categories.
    Prescriptions with missing (``None`` or empty) NDC codes are filtered out before
    dropping admissions without drug codes; :class:`LengthOfStayRegressionMIMIC3`
    inherits this filter as well.

    Examples:
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> mimic3_base = MIMIC3Dataset(
        ...    root="/srv/local/data/physionet.org/files/mimiciii/1.4",
        ...    tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        ...    code_mapping={"ICD9CM": "CCSCM"},
        ... )
        >>> from pyhealth.tasks import LengthOfStayPredictionMIMIC3
        >>> task = LengthOfStayPredictionMIMIC3()
        >>> mimic3_sample = mimic3_base.set_task(task)
        >>> mimic3_sample.samples[0]
        [{'visit_id': '130744', 'patient_id': '103', 'conditions': [['42', '109', '19', '122', '98', '663', '58', '51']], 'procedures': [['1']], 'drugs': [['...']], 'los': 4}]
    """

    task_name: str = "LengthOfStayPredictionMIMIC3"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def __init__(self, code_mapping: dict[str, tuple[str, str]] | None = None):
        super().__init__(code_mapping=code_mapping)
        self.cache_version = _LOS_CATEGORY_CACHE_VERSION

    def __call__(self, patient: Patient) -> list[dict]:
        samples = []

        # Get all admissions
        admissions = patient.get_events(event_type="admissions")
        if len(admissions) == 0:
            return []

        # Process each admission
        for admission in admissions:
            # Get diagnosis codes using hadm_id
            diagnoses_events = patient.get_events(
                event_type="diagnoses_icd",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            conditions = [event.icd9_code for event in diagnoses_events]

            # Get procedure codes using hadm_id
            procedures_events = patient.get_events(
                event_type="procedures_icd",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            procedures = [event.icd9_code for event in procedures_events]

            # Get prescriptions using hadm_id
            prescriptions_events = patient.get_events(
                event_type="prescriptions",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            drugs = [event.ndc for event in prescriptions_events if event.ndc]

            # Exclude visits without condition, procedure, or drug code
            if len(conditions) * len(procedures) * len(drugs) == 0:
                continue

            # Calculate length of stay
            # admission.timestamp is the admit time (from the timestamp column)
            # admission.dischtime is the discharge time (from attributes)
            admit_time = admission.timestamp
            discharge_time = datetime.strptime(admission.dischtime, "%Y-%m-%d %H:%M:%S")
            los_days = (discharge_time - admit_time).days
            los_category = categorize_los(los_days)

            # TODO: should also exclude visit with age < 18
            samples.append(
                {
                    "visit_id": admission.hadm_id,
                    "patient_id": patient.patient_id,
                    "conditions": conditions,
                    "procedures": procedures,
                    "drugs": drugs,
                    "los": los_category,
                }
            )
        # no cohort selection
        return samples


class LengthOfStayPredictionMIMIC4(BaseTask):
    """Task for predicting length of stay using MIMIC-IV dataset.

    Works with :class:`~pyhealth.datasets.MIMIC4Dataset`.

    Length of stay prediction aims at predicting the length of stay (in days) of the
    current hospital visit based on the clinical information from the visit
    (e.g., conditions and procedures).

    Attributes:
        task_name (str): The name of the task.
        input_schema (Dict[str, str]): The schema for input data, which includes:
            - conditions: A list of condition codes.
            - procedures: A list of procedure codes.
            - drugs: A list of drug codes.
        output_schema (Dict[str, str]): The schema for output data, which includes:
            - los: A multi-class label for length of stay category.

    Note that we define the task as a multi-class classification task with 10 categories.
    Prescriptions with missing (``None`` or empty) NDC codes are filtered out before
    dropping admissions without drug codes; :class:`LengthOfStayRegressionMIMIC4`
    inherits this filter as well.

    Examples:
        >>> from pyhealth.datasets import MIMIC4Dataset
        >>> mimic4_base = MIMIC4Dataset(
        ...     root="/srv/local/data/physionet.org/files/mimiciv/2.0/hosp",
        ...     tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        ...     code_mapping={"ICD10PROC": "CCSPROC"},
        ... )
        >>> from pyhealth.tasks import LengthOfStayPredictionMIMIC4
        >>> task = LengthOfStayPredictionMIMIC4()
        >>> mimic4_sample = mimic4_base.set_task(task)
        >>> mimic4_sample.samples[0]
        [{'visit_id': '130744', 'patient_id': '103', 'conditions': [['42', '109', '19', '122', '98', '663', '58', '51']], 'procedures': [['1']], 'drugs': [['...']], 'los': 2}]
    """

    task_name: str = "LengthOfStayPredictionMIMIC4"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def __init__(self, code_mapping: dict[str, tuple[str, str]] | None = None):
        super().__init__(code_mapping=code_mapping)
        self.cache_version = _LOS_CATEGORY_CACHE_VERSION

    def __call__(self, patient: Patient) -> list[dict]:
        samples = []

        # Get all admissions
        admissions = patient.get_events(event_type="admissions")
        if len(admissions) == 0:
            return []

        # Process each admission
        for admission in admissions:
            # Get diagnosis codes using hadm_id
            diagnoses_events = patient.get_events(
                event_type="diagnoses_icd",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            # Combine icd_version and icd_code (e.g., "9_4011" or "10_I10")
            conditions = [
                f"{event.icd_version}_{event.icd_code}" for event in diagnoses_events
            ]

            # Get procedure codes using hadm_id
            procedures_events = patient.get_events(
                event_type="procedures_icd",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            procedures = [
                f"{event.icd_version}_{event.icd_code}" for event in procedures_events
            ]

            # Get prescriptions using hadm_id
            prescriptions_events = patient.get_events(
                event_type="prescriptions",
                filters=[("hadm_id", "==", admission.hadm_id)],
            )
            drugs = [event.ndc for event in prescriptions_events if event.ndc]

            # Exclude visits without condition, procedure, or drug code
            if len(conditions) * len(procedures) * len(drugs) == 0:
                continue

            # Calculate length of stay
            # admission.timestamp is the admit time (from the timestamp column)
            # admission.dischtime is the discharge time (from attributes)
            admit_time = admission.timestamp
            discharge_time = datetime.strptime(admission.dischtime, "%Y-%m-%d %H:%M:%S")
            los_days = (discharge_time - admit_time).days
            los_category = categorize_los(los_days)

            # TODO: should also exclude visit with age < 18
            samples.append(
                {
                    "visit_id": admission.hadm_id,
                    "patient_id": patient.patient_id,
                    "conditions": conditions,
                    "procedures": procedures,
                    "drugs": drugs,
                    "los": los_category,
                }
            )
        # no cohort selection
        return samples


class LengthOfStayRegressionMIMIC4(LengthOfStayPredictionMIMIC4):
    """Length of stay in days on MIMIC-IV, as a regression target.

    Same visits and inputs as :class:`LengthOfStayPredictionMIMIC4`, with the label
    ``los`` the stay's duration in days (a fraction for partial days) instead of one
    of ten categories. Visits whose discharge precedes admission are left out.

    Note:
        As in the classification task, the inputs include the visit's own diagnosis
        and procedure codes, which are assigned at discharge. Results therefore
        describe retrospective prediction, not prediction at admission. This
        subclass intentionally inherits the ``if event.ndc`` filter from
        :class:`LengthOfStayPredictionMIMIC4`, removing prescriptions with missing
        NDC codes and excluding admissions that have no valid drug codes remaining
        (for example, 21 to 18 visits on ``mimic4demo``).

    Attributes:
        output_schema (Dict): ``los`` as a z-scored regression label, with the
            statistics learned on the training split.

    Examples:
        >>> from pyhealth.datasets import MIMIC4Dataset
        >>> dataset = MIMIC4Dataset(  # doctest: +SKIP
        ...     ehr_root="/data/mimiciv/3.1",
        ...     ehr_tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        ... )
        >>> samples = dataset.set_task(LengthOfStayRegressionMIMIC4())  # doctest: +SKIP
    """

    task_name: str = "LengthOfStayRegressionMIMIC4"
    output_schema: ClassVar[dict] = {"los": ("regression", {"normalization": "zscore"})}

    def __call__(self, patient: Patient) -> list[dict]:
        days = {}
        for admission in patient.get_events(event_type="admissions"):
            discharge = datetime.strptime(admission.dischtime, "%Y-%m-%d %H:%M:%S")
            days[admission.hadm_id] = (discharge - admission.timestamp).total_seconds() / 86400.0

        return [
            {**sample, "los": days[sample["visit_id"]]}
            for sample in super().__call__(patient)
            if days[sample["visit_id"]] >= 0
        ]


class LengthOfStayPredictioneICU(BaseTask):
    """Task for predicting length of stay using eICU dataset.

    Works with :class:`~pyhealth.datasets.eICUDataset`.

    Length of stay prediction aims at predicting the length of stay (in days) of the
    current ICU stay based on the clinical information from the stay
    (e.g., diagnoses, physical exams, and medications).

    In eICU, timestamps are stored as minute-offsets from ICU admission.
    The ICU length of stay is computed directly from ``unitdischargeoffset``
    (minutes from ICU admission to ICU discharge).

    Attributes:
        task_name (str): The name of the task.
        input_schema (Dict[str, str]): The schema for input data, which includes:
            - conditions: A list of diagnosis strings.
            - procedures: A list of physical exam values.
            - drugs: A list of drug names.
        output_schema (Dict[str, str]): The schema for output data, which includes:
            - los: A multi-class label for length of stay category.

    Note that we define the task as a multi-class classification task with 10 categories.

    Examples:
        >>> from pyhealth.datasets import eICUDataset
        >>> from pyhealth.tasks import LengthOfStayPredictioneICU
        >>> dataset = eICUDataset(
        ...     root="/path/to/eicu-crd/2.0",
        ...     tables=["diagnosis", "medication", "physicalexam"],
        ... )
        >>> task = LengthOfStayPredictioneICU()
        >>> sample_dataset = dataset.set_task(task)
    """

    task_name: str = "LengthOfStayPredictioneICU"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def __init__(self, code_mapping: dict[str, tuple[str, str]] | None = None):
        super().__init__(code_mapping=code_mapping)
        self.cache_version = _LOS_CATEGORY_CACHE_VERSION

    def __call__(self, patient: Patient) -> list[dict]:
        samples = []

        # In the new BaseDataset, each row of the patient table is an ICU stay.
        # The patient table has timestamp=null in the YAML, so we use
        # get_events(event_type="patient") to iterate over ICU stays.
        patient_stays = patient.get_events(event_type="patient")
        if len(patient_stays) == 0:
            return []

        for stay in patient_stays:
            stay_id = str(getattr(stay, "patientunitstayid", ""))
            if not stay_id:
                continue

            # --- Diagnoses ---
            # YAML: diagnosis table has attributes [patientunitstayid,
            #        diagnosisoffset, diagnosisstring, icd9code, diagnosispriority]
            diagnosis_events = patient.get_events(
                event_type="diagnosis",
                filters=[("patientunitstayid", "==", stay_id)],
            )
            conditions = [
                getattr(event, "diagnosisstring", "")
                for event in diagnosis_events
                if getattr(event, "diagnosisstring", None)
            ]

            # --- Physical exams (used as "procedures") ---
            # YAML: physicalexam table has attributes [patientunitstayid,
            #        physicalexamvalue]
            physicalexam_events = patient.get_events(
                event_type="physicalexam",
                filters=[("patientunitstayid", "==", stay_id)],
            )
            procedures = [
                getattr(event, "physicalexamvalue", "")
                for event in physicalexam_events
                if getattr(event, "physicalexamvalue", None)
            ]

            # --- Medications ---
            # YAML: medication table has attributes [patientunitstayid,
            #        drugstartoffset, drugstopoffset, drugname, ...]
            medication_events = patient.get_events(
                event_type="medication",
                filters=[("patientunitstayid", "==", stay_id)],
            )
            drugs = [
                getattr(event, "drugname", "")
                for event in medication_events
                if getattr(event, "drugname", None)
            ]

            # Exclude stays without condition, procedure, or drug code
            if len(conditions) * len(procedures) * len(drugs) == 0:
                continue

            # --- Length of stay ---
            # unitdischargeoffset is the number of minutes from ICU admission
            # to ICU discharge. This directly gives us the ICU LOS.
            unit_discharge_offset = getattr(stay, "unitdischargeoffset", None)
            if unit_discharge_offset is None:
                continue

            try:
                los_minutes = int(unit_discharge_offset)
            except (ValueError, TypeError):
                continue

            los_days = los_minutes // (60 * 24)
            los_category = categorize_los(los_days)

            samples.append(
                {
                    "visit_id": stay_id,
                    "patient_id": patient.patient_id,
                    "conditions": conditions,
                    "procedures": procedures,
                    "drugs": drugs,
                    "los": los_category,
                }
            )
        # no cohort selection
        return samples


class LengthOfStayPredictionOMOP(BaseTask):
    """Task for predicting length of stay using OMOP dataset.

    Works with :class:`~pyhealth.datasets.OMOPDataset`.

    Length of stay prediction aims at predicting the length of stay (in days) of the
    current hospital visit based on the clinical information from the visit
    (e.g., conditions and procedures).

    Attributes:
        task_name (str): The name of the task.
        input_schema (Dict[str, str]): The schema for input data, which includes:
            - conditions: A list of condition codes.
            - procedures: A list of procedure codes.
            - drugs: A list of drug codes.
        output_schema (Dict[str, str]): The schema for output data, which includes:
            - los: A multi-class label for length of stay category.

    Note that we define the task as a multi-class classification task with 10 categories.

    Examples:
        >>> from pyhealth.datasets import OMOPDataset
        >>> omop_base = OMOPDataset(
        ...     root="/path/to/omop/data",
        ...     tables=["condition_occurrence", "procedure_occurrence", "drug_exposure"],
        ... )
        >>> from pyhealth.tasks import LengthOfStayPredictionOMOP
        >>> task = LengthOfStayPredictionOMOP()
        >>> omop_sample = omop_base.set_task(task)
    """

    task_name: str = "LengthOfStayPredictionOMOP"
    input_schema: ClassVar[dict[str, str]] = {
        "conditions": "sequence",
        "procedures": "sequence",
        "drugs": "sequence",
    }
    output_schema: ClassVar[dict[str, str]] = {"los": "multiclass"}

    def __init__(self, code_mapping: dict[str, tuple[str, str]] | None = None):
        super().__init__(code_mapping=code_mapping)
        self.cache_version = _LOS_CATEGORY_CACHE_VERSION

    def __call__(self, patient: Patient) -> list[dict]:
        samples = []

        # Get all visit occurrences
        visit_occurrences = patient.get_events(event_type="visit_occurrence")
        if len(visit_occurrences) == 0:
            return []

        # Process each visit
        for visit in visit_occurrences:
            # Get condition codes
            condition_events = patient.get_events(
                event_type="condition_occurrence",
                filters=[("visit_occurrence_id", "==", visit.visit_occurrence_id)],
            )
            conditions = [event.condition_concept_id for event in condition_events]

            # Get procedure codes
            procedure_events = patient.get_events(
                event_type="procedure_occurrence",
                filters=[("visit_occurrence_id", "==", visit.visit_occurrence_id)],
            )
            procedures = [event.procedure_concept_id for event in procedure_events]

            # Get drug exposures
            drug_events = patient.get_events(
                event_type="drug_exposure",
                filters=[("visit_occurrence_id", "==", visit.visit_occurrence_id)],
            )
            drugs = [event.drug_concept_id for event in drug_events]

            # Exclude visits without condition, procedure, or drug code
            if len(conditions) * len(procedures) * len(drugs) == 0:
                continue

            # Calculate length of stay
            admit_time = datetime.strptime(
                visit.visit_start_datetime, "%Y-%m-%d %H:%M:%S"
            )
            discharge_time = datetime.strptime(
                visit.visit_end_datetime, "%Y-%m-%d %H:%M:%S"
            )
            los_days = (discharge_time - admit_time).days
            los_category = categorize_los(los_days)

            # TODO: should also exclude visit with age < 18
            samples.append(
                {
                    "visit_id": visit.visit_occurrence_id,
                    "patient_id": patient.patient_id,
                    "conditions": conditions,
                    "procedures": procedures,
                    "drugs": drugs,
                    "los": los_category,
                }
            )
        # no cohort selection
        return samples


if __name__ == "__main__":
    from pyhealth.datasets import MIMIC3Dataset

    base_dataset = MIMIC3Dataset(
        root="/srv/local/data/physionet.org/files/mimiciii/1.4",
        tables=["DIAGNOSES_ICD", "PROCEDURES_ICD", "PRESCRIPTIONS"],
        dev=True,
    )
    task = LengthOfStayPredictionMIMIC3()
    sample_dataset = base_dataset.set_task(task)
    sample_dataset.stats()
    print(sample_dataset.samples[0] if sample_dataset.samples else "No samples")

    from pyhealth.datasets import MIMIC4Dataset

    base_dataset = MIMIC4Dataset(
        root="/srv/local/data/physionet.org/files/mimiciv/2.0/hosp",
        tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
        dev=True,
    )
    task = LengthOfStayPredictionMIMIC4()
    sample_dataset = base_dataset.set_task(task)
    sample_dataset.stats()
    print(sample_dataset.samples[0] if sample_dataset.samples else "No samples")

    from pyhealth.datasets import eICUDataset

    base_dataset = eICUDataset(
        root="/srv/local/data/physionet.org/files/eicu-crd/2.0",
        tables=["diagnosis", "medication", "physicalExam"],
        dev=True,
    )
    task = LengthOfStayPredictioneICU()
    sample_dataset = base_dataset.set_task(task)
    sample_dataset.stats()
    print(sample_dataset.samples[0] if sample_dataset.samples else "No samples")

    from pyhealth.datasets import OMOPDataset

    base_dataset = OMOPDataset(
        root="/srv/local/data/zw12/pyhealth/raw_data/synpuf1k_omop_cdm_5.2.2",
        tables=["condition_occurrence", "procedure_occurrence", "drug_exposure"],
        dev=True,
    )
    task = LengthOfStayPredictionOMOP()
    sample_dataset = base_dataset.set_task(task)
    sample_dataset.stats()
    print(sample_dataset.samples[0] if sample_dataset.samples else "No samples")


class LengthOfStayRegressionMIMIC3(LengthOfStayPredictionMIMIC3):
    """Length of stay in days on MIMIC-III, as a regression target.

    Same visits and inputs as :class:`LengthOfStayPredictionMIMIC3`, with the label
    ``los`` the stay's duration in days (a fraction for partial days) instead of one
    of ten categories. Visits whose discharge precedes admission are left out.

    Note:
        As in the classification task, the inputs include the visit's own diagnosis
        and procedure codes, which are assigned at discharge. Results therefore
        describe retrospective prediction, not prediction at admission. This
        subclass intentionally inherits the ``if event.ndc`` filter from
        :class:`LengthOfStayPredictionMIMIC3`, removing prescriptions with missing
        NDC codes and excluding admissions that have no valid drug codes remaining.

    Attributes:
        output_schema (Dict): ``los`` as a z-scored regression label, with the
            statistics learned on the training split.

    Examples:
        >>> samples = dataset.set_task(LengthOfStayRegressionMIMIC3())  # doctest: +SKIP
    """

    task_name: str = "LengthOfStayRegressionMIMIC3"
    output_schema: ClassVar[dict] = {"los": ("regression", {"normalization": "zscore"})}

    def __call__(self, patient: Patient) -> list[dict]:
        days = {}
        for admission in patient.get_events(event_type="admissions"):
            discharge = datetime.strptime(admission.dischtime, "%Y-%m-%d %H:%M:%S")
            days[admission.hadm_id] = (discharge - admission.timestamp).total_seconds() / 86400.0

        return [
            {**sample, "los": days[sample["visit_id"]]}
            for sample in super().__call__(patient)
            if days[sample["visit_id"]] >= 0
        ]


class LengthOfStayRegressioneICU(LengthOfStayPredictioneICU):
    """ICU length of stay in days on eICU, as a regression target.

    Same stays and inputs as :class:`LengthOfStayPredictioneICU`, with the label ``los``
    the ICU stay's duration in days (a fraction for partial days, from
    ``unitdischargeoffset``, minutes from ICU admission to ICU discharge) instead of
    one of ten categories. Stays with a negative or missing duration are left out.

    Note:
        As in the classification task, the inputs include diagnoses, physical exams
        and medications charted during the stay, so results describe retrospective
        prediction, not prediction at admission.

    Attributes:
        output_schema (Dict): ``los`` as a z-scored regression label, with the
            statistics learned on the training split.

    Examples:
        >>> samples = dataset.set_task(LengthOfStayRegressioneICU())  # doctest: +SKIP
    """

    task_name: str = "LengthOfStayRegressioneICU"
    output_schema: ClassVar[dict] = {"los": ("regression", {"normalization": "zscore"})}

    def __call__(self, patient: Patient) -> list[dict]:
        days = {}
        for stay in patient.get_events(event_type="patient"):
            stay_id = str(getattr(stay, "patientunitstayid", ""))
            try:
                days[stay_id] = int(getattr(stay, "unitdischargeoffset", None)) / (60.0 * 24.0)
            except (ValueError, TypeError):
                continue

        return [
            {**sample, "los": days[sample["visit_id"]]}
            for sample in super().__call__(patient)
            if days.get(sample["visit_id"], -1.0) >= 0
        ]
