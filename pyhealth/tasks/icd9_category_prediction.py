import re
from typing import Any, ClassVar

import polars as pl

from pyhealth.data import Patient
from pyhealth.processors import MultiLabelProcessor
from pyhealth.tasks import BaseTask

# 19 categories (KeyClass paper)
# 45 categories (ablation)
CATEGORY_SCHEMES = {
    19: {  
        "non_letter": [
            (1, 139), (140, 239), (240, 279), (280, 289), (290, 319), (320, 359),
            (360, 389), (390, 459), (460, 519), (520, 579), (580, 629), (630, 679),
            (680, 709), (710, 739), (740, 759), (760, 779), (800, 899),
        ],
        "e": [(0, 999)],
        "v": [(1, 99)],
    },
    45: {  # ablation
        "non_letter": [
            (1, 41), (42, 79), (80, 139), (140, 169), (170, 199), (200, 209), (210, 239),
            (240, 248), (249, 250), (251, 279), (280, 289), (290, 302), (303, 305), (306, 319),
            (320, 349), (350, 359), (360, 389), (390, 399), (400, 409), (410, 414), (415, 429),
            (430, 439), (440, 459), (460, 489), (490, 519), (520, 539), (540, 569), (570, 579),
            (580, 599), (600, 629), (630, 679), (680, 709), (710, 739), (740, 759), (760, 779),
            (800, 869), (870, 959), (960, 989), (990, 999),
        ],
        "e": [(0, 929), (930, 949), (950, 999)],
        "v": [(1, 19), (20, 39), (40, 91)],
    },
}
_active = CATEGORY_SCHEMES[19]
# Changes to the category scheme can be made by calling set_category_scheme(ablation=True) to use 45 categories instead of 19.
def set_category_scheme(ablation=False):
    """Selects which category scheme the rest of this module uses.

    Args:
        ablation (bool): If True, use the 45-category ablation scheme. If False,
            use the 19-category scheme from the KeyClass paper.

    Examples:
        >>> set_category_scheme(ablation=True)
        >>> get_num_categories()
        45
        >>> set_category_scheme(ablation=False)
    """
    global _active
    _active = CATEGORY_SCHEMES[45 if ablation else 19]

def get_num_categories():
    """Returns the number of categories in the active scheme.

    Returns:
        int: 19 for the default scheme, 45 for the ablation scheme.

    Examples:
        >>> set_category_scheme(ablation=False)
        >>> get_num_categories()
        19
    """
    return len(_active["non_letter"]) + len(_active["e"]) + len(_active["v"])

def icd9_to_category(code):
    """Maps one ICD-9 code to a category id under the active scheme.

    Ids run in order: numeric codes first, then E codes, then V codes.

    Args:
        code (str): An ICD-9 code, either as stored in MIMIC form (``"4019"``) or PyHealth's form (``"401.9"``). E and
        V codes are accepted (``"E8798"``, ``"V053"``).

    Returns:
        Optional[int]: The category id, or None if the code falls outside every
        range of the active scheme (always 780-799).

    Raises:
        ValueError: If the numeric part of the code cannot be parsed.

    Examples:
        >>> icd9_to_category("4019") is not None
        True
        >>> icd9_to_category("7999") is None
        True
    """
    base = code.split(".")[0]  
    nl, e, v = _active["non_letter"], _active["e"], _active["v"]
    if base.startswith("E"):
        n, ranges, offset = int(base[1:4]), e, len(nl)
    elif base.startswith("V"):
        n, ranges, offset = int(base[1:3]), v, len(nl) + len(e)
    else:
        n, ranges, offset = int(base[:3]), nl, 0
    for i, (lo, hi) in enumerate(ranges):
        if lo <= n <= hi:
            return offset + i
    return None 

class FixedMultiLabelProcessor(MultiLabelProcessor):
    """Multilabel processor whose vocabulary is always every category id.

    PyHealth normally builds the label vocabulary from the training samples. A
    category that never appears there would be dropped and the label vectors
    would come out too narrow, so this processor ignores the samples.

    Examples:
        >>> set_category_scheme(ablation=False)
        >>> processor = FixedMultiLabelProcessor()
        >>> processor.fit([], "labels")
        >>> len(processor.label_vocab)
        19
    """
    def fit(self, samples, field):
        """Sets the vocabulary to every category id of the active scheme.

        Args:
            samples: Training samples. Ignored.
            field (str): Name of the label field. Ignored.
        """
        self.label_vocab = {i: i for i in range(get_num_categories())}

_deidentifier_regex = re.compile(r"\[\*\*.*?\*\*\]")

class ICD9CategoryPrediction(BaseTask):
    """Task for predicting ICD-9 categories from MIMIC-III discharge summaries.

    Each hospital admission with least one discharge summary and one ICD-9 code become one sample. 
    The text is the admission's discharge summaries joined together with MIMIC  placeholders removed. 
    The label is the set of ICD-9 categories for that admission. The default is the 19 categories from the KeyClass paper. Call
    ``set_category_scheme(ablation=True)`` before creating the task to use 45.

    Attributes:
        task_name (str): Name of the task. ``__init__`` adds the category count, so the 19- and 45-category caches stay separate.
        input_schema (Dict[str, Any]): ``{"text": "raw"}``.
        output_schema (Dict[str, Any]): ``{"labels": FixedMultiLabelProcessor}``.

    Examples:
        >>> set_category_scheme(ablation=True)
        >>> task = ICD9CategoryPrediction()
        >>> task.task_name
        'icd9_category_prediction_45cat'
    """
    task_name = "icd9_category_prediction"
    input_schema: ClassVar[dict[str, Any]] = {"text": "raw"}
    output_schema: ClassVar[dict[str, Any]] = {"labels": FixedMultiLabelProcessor}

    def __init__(self):
        """Initializes the task.
        """
        super().__init__()
        ICD9CategoryPrediction.task_name = f"icd9_category_prediction_{get_num_categories()}cat"

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Creates one sample per valid hospital visit of a patient.

        A visit is not valid if it has no discharge summary, no ICD-9 codes, or no
        code that maps to a category.

        Args:
            patient (Patient): Patient object.

        Returns:
            List[Dict[str, Any]]: One dictionary per visit with the keys
            ``patient_id``, ``visit_id``, ``text`` (cleaned discharge summaries)
            and ``labels`` (sorted category ids).
        """
        records = []
        visit_ids = patient.data_source["admissions/hadm_id"].drop_nulls().unique().to_list()
        for visit_id in visit_ids:
            dc_notes = patient.data_source.filter((pl.col("noteevents/hadm_id") == visit_id) & (pl.col("noteevents/category") == "Discharge summary"))
            if len(dc_notes) == 0:
                continue
            dc_summary_string = "\n\n".join(dc_notes["noteevents/text"].to_list())
            dc_summary_clean = _deidentifier_regex.sub(" ",dc_summary_string)
            dx_rows = patient.data_source.filter(pl.col("diagnoses_icd/hadm_id") == visit_id)
            icd9_codes = dx_rows["diagnoses_icd/icd9_code"].drop_nulls().to_list()
            if len(icd9_codes) == 0:
                continue
            visit_categories = set()
            for code in icd9_codes:
                try:
                    category = icd9_to_category(code)
                except ValueError:
                    continue
                if category is not None:
                    visit_categories.add(category)
            if len(visit_categories) == 0:
                continue
            records.append({
                "patient_id": patient.patient_id,
                "visit_id": visit_id,
                "text": dc_summary_clean,
                "labels": sorted(visit_categories),
                })
   
        return records
