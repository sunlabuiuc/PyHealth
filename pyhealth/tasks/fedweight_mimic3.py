"""ICU mortality on MIMIC-III with FedWeight's features, for testing on MIMIC-III.

Contributor: Rohit C Subhash (GitHub: @mysteryyoi), external contributor, no NetID

Paper:
    Zhu H., Bai J., Li N., et al. FedWeight: mitigating covariate shift of
    federated learning on electronic health records data through patients
    re-weighting. npj Digital Medicine 8, 286 (2025).
    https://doi.org/10.1038/s41746-025-01661-8

The paper's cross-dataset experiment trains a federated model on eICU
hospitals and tests it on MIMIC-III. :class:`FedWeightMortalityMIMIC3` builds
MIMIC-III samples with the features of
:class:`~pyhealth.tasks.FedWeightMortalityEICU`: the same demographic tokens,
the same twelve labs in the same order and units, and the drugs as the eICU
HICL codes, matched by name (:func:`eicu_drug_codes`). Processed with the eICU
samples' processors, MIMIC-III becomes one more site for
:func:`~pyhealth.models.fedweight.train_fedweight`. See
``examples/fedweight_mimic3.py``.

This module imports the eICU task's window, age and BMI bins, its binning and
number-parsing helpers and its schemas on purpose. MIMIC-III samples go
through the eICU-fitted processors, so the two feature spaces must be
identical, and a change to the eICU features should change both tasks.
"""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from collections.abc import Collection, Iterable, Mapping, Sequence
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, ClassVar

import polars as pl

from .base_task import BaseTask
from .fedweight_eicu import (
    AGE_EDGES,
    BMI_EDGES,
    WINDOW_MINUTES,
    FedWeightMortalityEICU,
    _bin,
    _number,
)

#: ``labevents`` item IDs of the eICU task's twelve labs, keyed by their eICU
#: names in the same order (:data:`~pyhealth.tasks.fedweight_eicu.DEFAULT_LABS`)
#: and measured in the same units. They are the chemistry and hematology
#: items; MIMIC-III measures lactate only in blood gas.
MIMIC3_LAB_ITEMS: dict[str, tuple[str, ...]] = {
    "BUN": ("51006",),  # Urea Nitrogen
    "creatinine": ("50912",),
    "glucose": ("50931",),
    "sodium": ("50983",),
    "potassium": ("50971",),
    "chloride": ("50902",),
    "bicarbonate": ("50882",),
    "calcium": ("50893",),  # Calcium, Total
    "Hgb": ("51222",),
    "WBC x 1000": ("51301", "51300"),  # White Blood Cells, WBC Count
    "platelets x 1000": ("51265",),
    "lactate": ("50813",),
}

# chartevents items of height (factor to cm) and weight (factor to kg), from
# both CareVue and MetaVision.
_HEIGHT_CM = {
    "226730": 1.0,
    "3485": 1.0,
    "920": 2.54,
    "1394": 2.54,
    "3486": 2.54,
    "4187": 2.54,
    "226707": 2.54,
}
_WEIGHT_KG = {
    "226512": 1.0,
    "224639": 1.0,
    "762": 1.0,
    "763": 1.0,
    "226531": 0.45359237,
}
_DAY = timedelta(days=1)

_BRACKETS = re.compile(r"\([^)]*\)|\[[^\]]*\]")
# Words for the form, route or packaging of a drug, not the drug itself.
_FORM_WORDS = frozenset(
    {
        # forms
        "tab", "tabs", "tablet", "tablets", "tbcr", "tbec", "cap", "caps",
        "capsule", "inj", "injection", "soln", "solution", "susp", "suspension",
        "syrup", "elix", "cream", "oint", "ointment", "gel", "patch", "powder",
        "pwd", "neb", "inh", "liquid", "conc", "concentrate", "chew", "odt",
        "crys", "er", "xr", "sr", "dr", "ec", "hcl",
        # routes
        "iv", "ivpb", "po", "pr", "sl", "sq", "subq", "im", "top", "oral",
        "intravenous", "piggyback", "bolus", "drip", "infusion",
        # packaging and diluents
        "premix", "mbp", "in", "ns", "d5w", "vial", "bag", "syringe", "pf",
        "ud", "kit", "adult", "pediatric",
    }
)  # fmt: skip
# Fluids that MIMIC-III names by abbreviation.
_FLUIDS = {
    "ns": "sodium chloride",
    "1/2 ns": "sodium chloride",
    "lr": "lactated ringers",
    "sw": "sterile water",
}
_DEXTROSE = re.compile(r"^d\d+")  # D5W, D10W, D5 1/2NS
_LEADING_STRENGTH = re.compile(r"^[\d.%/\s]+")  # "0.9% Sodium Chloride"


def normalize_drug_name(name: str | None) -> str | None:
    """Strips the strength, form and route from a drug name.

    Used on eICU's ``medication.drugname`` and, through
    :func:`mimic3_drug_name`, on MIMIC-III's ``prescriptions.drug``, so both
    datasets name a drug the same way.

    Args:
        name: A raw drug name.

    Returns:
        The lower-case name, or ``None`` if nothing is left.

    Examples:
        >>> normalize_drug_name("ACETAMINOPHEN 325 MG PO TABS")
        'acetaminophen'
        >>> normalize_drug_name("SODIUM CHLORIDE 0.9 % IV : 1000 ML")
        'sodium chloride'
        >>> normalize_drug_name("1000 ML") is None
        True
    """
    if name is None or not str(name).strip():
        return None
    text = _BRACKETS.sub(" ", str(name).lower())
    text = re.split(r"[0-9:/,;]", text, maxsplit=1)[0]
    words = [
        word
        for word in re.split(r"[\s\-]+", text)
        if word.isalpha() and word not in _FORM_WORDS
    ]
    return " ".join(words) or None


def mimic3_drug_name(drug: str | None) -> str | None:
    """Normalizes a MIMIC-III ``prescriptions.drug`` like an eICU drug name.

    Spells out the fluids that MIMIC-III names by abbreviation (NS, LR, SW,
    D5W), drops a leading strength and applies :func:`normalize_drug_name`.

    Args:
        drug: A raw MIMIC-III drug name.

    Returns:
        The lower-case name, or ``None`` if nothing is left.

    Examples:
        >>> mimic3_drug_name("0.9% Sodium Chloride")
        'sodium chloride'
        >>> mimic3_drug_name("D5W")
        'dextrose'
        >>> mimic3_drug_name("Metoprolol Tartrate")
        'metoprolol tartrate'
    """
    text = str(drug or "").strip().lower()
    if not text:
        return None
    if text in _FLUIDS:
        return _FLUIDS[text]
    if _DEXTROSE.match(text):
        return "dextrose"
    return normalize_drug_name(_LEADING_STRENGTH.sub("", text))


def harmonize_drug_name(
    name: str, vocabulary: Collection[str], min_length: int = 3
) -> str | None:
    """Finds the vocabulary drug that a name refers to.

    The paper maps both datasets' drugs to one reference panel. Here a name in
    the vocabulary maps to itself; any other maps to the longest vocabulary
    name it contains as whole words, so "heparin flush" maps to "heparin" and
    "potassium chloride replacement" to "potassium chloride".

    Args:
        name: A normalized drug name.
        vocabulary: The normalized drug names to map onto.
        min_length: Shortest vocabulary name, in characters, that a part of
            ``name`` may match.

    Returns:
        The vocabulary name, or ``None`` if no part of ``name`` matches.

    Examples:
        >>> harmonize_drug_name("heparin flush", {"aspirin", "heparin"})
        'heparin'
        >>> harmonize_drug_name("olanzapine", {"aspirin", "heparin"}) is None
        True
    """
    if name in vocabulary:
        return name
    words = name.split()
    best = None
    for start in range(len(words)):
        for end in range(start + 1, len(words) + 1):
            part = " ".join(words[start:end])
            if (
                len(part) >= min_length
                and (best is None or len(part) > len(best))
                and part in vocabulary
            ):
                best = part
    return best


def mimic3_ethnicity(ethnicity: str | None) -> str | None:
    """Maps ``admissions.ethnicity`` to the eICU task's five groups.

    Args:
        ethnicity: A MIMIC-III ethnicity, e.g. ``"BLACK/AFRICAN AMERICAN"``.

    Returns:
        One of :data:`~pyhealth.tasks.fedweight_eicu.ETHNICITIES`, or ``None``
        for other and unknown ethnicities.

    Examples:
        >>> mimic3_ethnicity("HISPANIC/LATINO - PUERTO RICAN")
        'Hispanic'
        >>> mimic3_ethnicity("UNKNOWN/NOT SPECIFIED") is None
        True
    """
    text = str(ethnicity or "").strip().upper()
    prefixes = {
        "WHITE": "Caucasian",
        "BLACK": "African American",
        "HISPANIC": "Hispanic",
        "SOUTH AMERICAN": "Hispanic",
        "ASIAN": "Asian",
        "AMERICAN INDIAN": "Native American",
    }
    for prefix, group in prefixes.items():
        if text.startswith(prefix):
            return group
    return None


def eicu_drug_codes(root: str | Path, min_share: float = 0.5) -> dict[str, str]:
    """Maps drug names to the HICL codes of the eICU task's drug tokens.

    Reads eICU's ``medication`` table and, for each normalized drug name
    (:func:`normalize_drug_name`), finds the HICL code that most of its
    rows carry, as :class:`~pyhealth.tasks.FedWeightMortalityEICU` writes it
    (``"2812"`` for ``drug:2812``). A name is kept only if that code covers at
    least ``min_share`` of its rows, which leaves out names shared by unrelated
    codes. It uses no patient information, only which names go with which
    codes: a drug dictionary.

    Args:
        root: The eICU folder, with ``medication.csv`` or
            ``medication.csv.gz``.
        min_share: The share of a name's rows that its code must cover.

    Returns:
        ``{normalized name: HICL code}``, for :class:`FedWeightMortalityMIMIC3`.

    Raises:
        FileNotFoundError: If ``root`` has no medication table.
        ValueError: If ``min_share`` is not in ``(0, 1]``.

    Examples:
        >>> codes = eicu_drug_codes("/path/to/eicu-crd/2.0")  # doctest: +SKIP
        >>> codes["acetaminophen"]  # doctest: +SKIP
        '1866'
    """
    if not 0 < min_share <= 1:
        raise ValueError(f"min_share must be in (0, 1], got {min_share}.")
    folder = Path(root)
    path = next(
        (
            folder / name
            for name in ("medication.csv", "medication.csv.gz")
            if (folder / name).exists()
        ),
        None,
    )
    if path is None:
        raise FileNotFoundError(f"No medication.csv or medication.csv.gz in {root}.")
    columns = ["drugname", "drughiclseqno", "drugordercancelled"]
    table = pl.read_csv(path, columns=columns, infer_schema_length=0).select(columns)
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for name, hicl, cancelled in table.iter_rows():
        code = _number(hicl)
        drug = normalize_drug_name(name)
        if cancelled == "Yes" or code is None or code <= 0 or drug is None:
            continue
        counts[drug][str(int(code))] += 1
    codes = {}
    for drug in sorted(counts):
        code, count = min(counts[drug].items(), key=lambda item: (-item[1], item[0]))
        if count >= min_share * sum(counts[drug].values()):
            codes[drug] = code
    return codes


def _time(value: Any) -> datetime | None:
    """Reads a timestamp that the loader may keep as text."""
    if isinstance(value, datetime):
        return value
    if value is None or not str(value).strip():
        return None
    try:
        return datetime.fromisoformat(str(value).strip())
    except ValueError:
        return None


def _id(value: Any) -> str | None:
    """Reads an ID that the loader may keep as an int, a float or text."""
    number = _number(value)
    return None if number is None else str(int(number))


class FedWeightMortalityMIMIC3(BaseTask):
    """ICU mortality after 48 hours on MIMIC-III, with the eICU task's features.

    Works with :class:`~pyhealth.datasets.MIMIC3Dataset` loaded with the
    ``prescriptions`` and ``labevents`` tables, and ``chartevents`` for the
    BMI. It mirrors :class:`~pyhealth.tasks.FedWeightMortalityEICU`: each
    adult ICU stay (``icustays``) that lasts at least 48 hours, with the
    patient alive at 48 hours, is a sample. Its features come from those
    first 48 hours and the label is whether the patient died in the ICU, that
    is, whether ``admissions.deathtime`` falls within the stay, as in the
    in-ICU mortality of the MIMIC-III benchmark (Harutyunyan et al.,
    Scientific Data 2019). That benchmark also counts a date of death
    (``patients.dod``) within the stay; a date alone cannot tell a death in
    the ICU from one later that day, so it is not used here.

    * ``codes``: the eICU task's demographic tokens (age, sex, BMI and
      ethnicity, in the same bins and groups) and the drugs, as
      ``drug:<HICL code>`` through ``drug_codes``. BMI comes from the first
      height and weight charted within a day of ICU admission; without
      ``chartevents`` the token is left out, as the eICU task does when the
      height or weight is unknown.
    * ``labs``: the mean of each lab over the window, in the eICU task's
      order and units (:data:`MIMIC3_LAB_ITEMS`).
    * ``hospital_id``: ``site``, so that MIMIC-III forms one site.

    Where MIMIC-III differs from eICU:

    * Prescriptions have a start date but no time, so a prescription counts
      only if its whole date lies before the 48 hours end: it is dated from
      the day of ICU admission up to the day before the window ends, and it
      belongs to the stay's admission. One dated on the day the window ends
      may have started after it, so it is left out, along with the drugs
      truly started earlier that day. One dated on the day of ICU admission
      counts even if it started before the admission, which is still before
      the prediction time.
    * MIMIC-III includes newborns, so stays of patients under 18 are left
      out. Ages over 89 are shifted in MIMIC-III; they fall in the top bin, as
      in eICU.

    Args:
        drug_codes: ``{normalized drug name: HICL code}`` from
            :func:`eicu_drug_codes`. Each prescription is normalized with
            :func:`mimic3_drug_name`, matched to a name with
            :func:`harmonize_drug_name` and written as ``drug:<HICL code>``;
            prescriptions that match no name are left out. Without it, drugs
            are ``drug:<normalized name>``, for use within MIMIC-III only.
        codes: Codes to keep, e.g. the eICU samples' vocabulary, so the
            samples can be processed with the eICU processors (a ``multi_hot``
            processor rejects codes it was not fitted on). ``None`` keeps all.
        lab_items: ``{lab name: labevents item IDs}``, in feature order.
        site: Every sample's ``hospital_id``.

    Attributes:
        task_name (str): The name of the task.
        input_schema (dict[str, Any]): A copy of the eICU task's: ``codes``
            (multi-hot) and ``labs`` (standardized tensor).
        output_schema (dict[str, str]): A copy of the eICU task's:
            ``mortality``, binary.

    Raises:
        ValueError: If ``lab_items`` is empty or a lab has no item IDs.

    Examples:
        >>> from pyhealth.tasks import FedWeightMortalityMIMIC3
        >>> task = FedWeightMortalityMIMIC3(drug_codes={"heparin": "9496"})
        >>> task.labs[:3]
        ('BUN', 'creatinine', 'glucose')
        >>> from pyhealth.datasets import MIMIC3Dataset
        >>> dataset = MIMIC3Dataset(  # doctest: +SKIP
        ...     root="/path/to/mimic-iii/1.4",
        ...     tables=["prescriptions", "labevents", "chartevents"],
        ... )
        >>> samples = dataset.set_task(  # doctest: +SKIP
        ...     task,
        ...     input_processors=eicu_samples.input_processors,
        ...     output_processors=eicu_samples.output_processors,
        ... )
    """

    task_name: str = "FedWeightMortalityMIMIC3"
    # Equal to the eICU task's schemas, so its processors fit these samples,
    # but copies, so that changing one task's dict leaves the other's alone.
    input_schema: ClassVar[dict[str, Any]] = copy.deepcopy(
        FedWeightMortalityEICU.input_schema
    )
    output_schema: ClassVar[dict[str, str]] = copy.deepcopy(
        FedWeightMortalityEICU.output_schema
    )

    def __init__(
        self,
        drug_codes: Mapping[str, str] | None = None,
        codes: Iterable[str] | None = None,
        lab_items: Mapping[str, Sequence[str | int]] = MIMIC3_LAB_ITEMS,
        site: str = "MIMIC-III",
    ) -> None:
        if not lab_items:
            raise ValueError("lab_items needs at least one lab.")
        empty = [name for name, items in lab_items.items() if not items]
        if empty:
            raise ValueError(f"Labs without item IDs: {empty}.")
        # Rebuild samples cached before the prescription cutoff changed.
        self.cache_version = "prescription_cutoff_v1"
        # Sorted, so that the task's cache key does not depend on input order.
        self.drug_codes = (
            None
            if drug_codes is None
            else {name: str(code) for name, code in sorted(drug_codes.items())}
        )
        self.codes = None if codes is None else tuple(sorted({str(c) for c in codes}))
        self.lab_items = {
            name: tuple(str(item) for item in items)
            for name, items in lab_items.items()
        }
        self.labs = tuple(self.lab_items)
        self.site = str(site)

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        """Builds one sample per eligible ICU stay of the patient.

        Args:
            patient: A patient of a :class:`~pyhealth.datasets.MIMIC3Dataset`.

        Returns:
            Samples with ``patient_id``, ``visit_id`` (the ICU stay),
            ``hospital_id``, ``codes``, ``labs`` and ``mortality``.
        """
        people = patient.get_events(event_type="patients")
        if not people:
            return []
        dob = _time(getattr(people[0], "dob", None))
        gender = str(getattr(people[0], "gender", None) or "").strip().upper()
        sex = {"M": "Male", "F": "Female"}.get(gender)
        if dob is None or sex is None:
            return []
        admissions = {
            _id(getattr(admission, "hadm_id", None)): admission
            for admission in patient.get_events(event_type="admissions")
        }
        keep = None if self.codes is None else set(self.codes)
        samples = []
        for stay in patient.get_events(event_type="icustays"):
            sample = self._sample(patient, stay, admissions, dob, sex)
            if sample is None:
                continue
            if keep is not None:
                sample["codes"] = [code for code in sample["codes"] if code in keep]
            samples.append({"patient_id": patient.patient_id, **sample})
        return samples

    def _sample(
        self,
        patient: Any,
        stay: Any,
        admissions: Mapping[str | None, Any],
        dob: datetime,
        sex: str,
    ) -> dict[str, Any] | None:
        """Builds the sample of one stay, or ``None`` if it is not eligible."""
        stay_id = _id(getattr(stay, "icustay_id", None))
        hadm_id = _id(getattr(stay, "hadm_id", None))
        intime = _time(getattr(stay, "timestamp", None))
        outtime = _time(getattr(stay, "outtime", None))
        admission = admissions.get(hadm_id)
        if None in (stay_id, hadm_id, intime, outtime, admission):
            return None
        end = intime + timedelta(minutes=WINDOW_MINUTES)
        death = _time(getattr(admission, "deathtime", None))
        age = (intime - dob).days / 365.25
        if outtime < end or age < 18 or (death is not None and death < end):
            return None

        codes = [f"age:{_bin(age, AGE_EDGES)}", f"sex:{sex}"]
        bmi = self._bmi(patient, intime)
        if bmi is not None:
            codes.append(f"bmi:{_bin(bmi, BMI_EDGES)}")
        ethnicity = mimic3_ethnicity(getattr(admission, "ethnicity", None))
        if ethnicity is not None:
            codes.append(f"ethnicity:{ethnicity}")
        codes.extend(sorted(self._drugs(patient, hadm_id, intime, end)))
        return {
            "visit_id": stay_id,
            "hospital_id": self.site,
            "codes": codes,
            "labs": self._labs(patient, intime, end),
            "mortality": int(death is not None and intime <= death <= outtime),
        }

    def _drug_token(self, drug: Any) -> str | None:
        name = mimic3_drug_name(drug)
        if name is None:
            return None
        if self.drug_codes is None:
            return f"drug:{name}"
        match = harmonize_drug_name(name, self.drug_codes)
        return None if match is None else f"drug:{self.drug_codes[match]}"

    def _drugs(
        self, patient: Any, hadm_id: str, intime: datetime, end: datetime
    ) -> set[str]:
        """Drug tokens of the stay's prescriptions dated before the window ends.

        A date with no time could be any moment of that day, so a prescription
        dated on the day ``end`` falls in is left out: it may have started
        after ``end``.
        """
        midnight = intime.replace(hour=0, minute=0, second=0, microsecond=0)
        last_day = end.replace(hour=0, minute=0, second=0, microsecond=0)
        tokens = set()
        for event in patient.get_events(
            event_type="prescriptions", start=midnight, end=last_day
        ):
            if event.timestamp >= last_day:
                continue
            if _id(getattr(event, "hadm_id", None)) != hadm_id:
                continue
            token = self._drug_token(getattr(event, "drug", None))
            if token is not None:
                tokens.add(token)
        return tokens

    def _labs(self, patient: Any, intime: datetime, end: datetime) -> list[float]:
        """Mean of each lab over the window, ``nan`` where none was taken."""
        names = {item: name for name, items in self.lab_items.items() for item in items}
        values: dict[str, list[float]] = {name: [] for name in self.lab_items}
        for event in patient.get_events(event_type="labevents", start=intime, end=end):
            name = names.get(_id(getattr(event, "itemid", None)))
            value = _number(getattr(event, "valuenum", None))
            if name is not None and value is not None and event.timestamp < end:
                values[name].append(value)
        return [
            sum(found) / len(found) if found else math.nan
            for found in values.values()
        ]

    @staticmethod
    def _bmi(patient: Any, intime: datetime) -> float | None:
        """BMI from the first height and weight charted within a day of
        ICU admission, ``None`` if either is missing."""
        height = weight = None
        for event in patient.get_events(
            event_type="chartevents", start=intime - _DAY, end=intime + _DAY
        ):
            item = _id(getattr(event, "itemid", None))
            value = _number(getattr(event, "valuenum", None))
            if value is None or value <= 0:
                continue
            if height is None and item in _HEIGHT_CM:
                height = value * _HEIGHT_CM[item]
            elif weight is None and item in _WEIGHT_KG:
                weight = value * _WEIGHT_KG[item]
        if height is None or weight is None:
            return None
        return weight / (height / 100) ** 2
