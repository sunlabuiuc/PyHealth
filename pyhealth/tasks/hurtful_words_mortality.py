"""ICU mortality task from Hurtful Words (Zhang et al., CHIL 2020)."""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping
from datetime import date, datetime, timedelta
from functools import lru_cache
from math import isfinite, nan
from typing import TYPE_CHECKING, Any, ClassVar

from ..data import Event, Patient
from ._hurtful_words_masking import ARMS, DEFAULT_ENCODER, _MaskingChunker
from .base_task import BaseTask

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

_NOTE_CATEGORIES = frozenset({"nursing", "nursing/other", "physician"})
_DEMOGRAPHICS = ("gender", "language", "ethnicity", "insurance")
_PHI = re.compile(r"\[\*\*.*?\*\*\]|\[\d{4}-\d{1,2}-\d{1,2}\]", re.DOTALL)
_WINDOW = timedelta(hours=48)


@lru_cache(maxsize=4)
def _load_tokenizer(name: str) -> PreTrainedTokenizerBase:
    from transformers import AutoTokenizer

    options = {"do_lower_case": False} if name == DEFAULT_ENCODER else {}
    return AutoTokenizer.from_pretrained(name, use_fast=True, **options)


def _identifier(value: Any) -> str | None:
    return None if value is None else str(value).strip() or None


def _number(value: Any) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return nan
    return number if isfinite(number) else nan


def _datetime(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value.strip())
        except ValueError:
            pass
    return None


def _age(dob: Any, admission: datetime | None) -> float:
    birthday = _datetime(dob)
    born = birthday.date() if birthday is not None else dob
    if not isinstance(born, date) or admission is None or born > admission.date():
        return nan
    had_birthday = (admission.month, admission.day) >= (born.month, born.day)
    return float(min(admission.year - born.year - int(not had_birthday), 90))


def _note_order(note: Event) -> tuple[datetime, float]:
    row = _number(note.attr_dict.get("row_id"))
    return note.timestamp, row if isfinite(row) else -1.0


class HurtfulWordsMortalityMIMIC3(BaseTask):
    """Predict hospital mortality from the first 48 hours of ICU notes.

    This task follows the mortality note selection in *Hurtful Words* by Zhang
    et al. (2020, https://arxiv.org/abs/2003.11515). It keeps the 30 most recent
    BERT chunks and can apply any of the five demographic masking arms. Raw
    note text and mask-term audits are omitted from samples. Demographics are
    retained as metadata for downstream fairness analysis.

    Args:
        masking_arm: One of ``original``, ``pronoun``, ``race_ethnicity``,
            ``combined``, or ``placebo``.
        pretrained_model_name: Model or local directory supplying the tokenizer.
            Use the same vocabulary for the task and the model.
        tokenizer: Optional preloaded fast BERT tokenizer for offline use.
        seed: Seed for deterministic, stay-specific placebo positions.
        acuity_scores: Optional mapping from ICU stay ID to local precomputed
            ``oasis``, ``saps_ii``, and ``sofa`` scores available within the
            observation window. Otherwise, scores are read from ICU event
            attributes when present. Standard MIMIC-III does not provide these
            scores as columns. Missing scores remain NaN until processing.

    Examples:
        >>> from pyhealth.tasks import HurtfulWordsMortalityMIMIC3
        >>> task = HurtfulWordsMortalityMIMIC3(masking_arm="combined", seed=42)
        >>> task.output_schema
        {'label': 'binary'}
        >>> # dataset = MIMIC3Dataset(root=local_path, tables=["noteevents"])
        >>> # split = PatientSplit(ratios=(0.8, 0.1, 0.1), seed=42)
        >>> # train, val, test = dataset.set_task(task, split=split)
    """

    task_name = "HurtfulWordsMortalityMIMIC3"
    input_schema: ClassVar[dict[str, Any]] = {
        "input_ids": "raw",
        "acuity": ("tensor", {"normalization": "zscore", "impute_strategy": "zero"}),
    }
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __init__(
        self,
        masking_arm: str = "original",
        pretrained_model_name: str = DEFAULT_ENCODER,
        *,
        tokenizer: PreTrainedTokenizerBase | None = None,
        seed: int = 42,
        acuity_scores: Mapping[str, Mapping[str, float]] | None = None,
    ) -> None:
        super().__init__()
        if masking_arm not in ARMS:
            raise ValueError(f"masking_arm must be one of {', '.join(ARMS)}")
        if tokenizer is None and not pretrained_model_name.strip():
            raise ValueError("pretrained_model_name is required without a tokenizer")
        self.masking_arm = masking_arm
        self.pretrained_model_name = pretrained_model_name
        self.tokenizer = tokenizer
        self.chunker = _MaskingChunker(masking_arm, seed)
        self.acuity_scores = {
            str(stay_id): dict(scores)
            for stay_id, scores in (acuity_scores or {}).items()
        }

    def __call__(self, patient: Patient) -> list[dict[str, Any]]:
        """Convert one patient's eligible ICU stays to model-ready sample fields.

        Args:
            patient: A PyHealth patient with admission, ICU stay, and note events.

        Returns:
            One sample per eligible stay, or an empty list.
        """
        admissions = {
            key: event
            for event in patient.get_events(event_type="admissions")
            if (key := _identifier(event.attr_dict.get("hadm_id"))) is not None
        }
        notes_by_admission: dict[str, list[Event]] = defaultdict(list)
        for note in patient.get_events(event_type="noteevents"):
            attrs = note.attr_dict
            hadm_id = _identifier(attrs.get("hadm_id"))
            category = str(attrs.get("category", "")).strip().casefold()
            if (
                hadm_id in admissions
                and note.timestamp is not None
                and _number(attrs.get("has_charttime")) != 0
                and _number(attrs.get("iserror")) != 1
                and category in _NOTE_CATEGORIES
                and isinstance(attrs.get("text"), str)
                and attrs["text"].strip()
            ):
                notes_by_admission[hadm_id].append(note)
        if not notes_by_admission:
            return []

        patients = patient.get_events(event_type="patients")
        person = patients[0].attr_dict if patients else {}
        samples = []
        for stay in patient.get_events(event_type="icustays"):
            attrs = stay.attr_dict
            visit_id = _identifier(attrs.get("icustay_id"))
            hadm_id = _identifier(attrs.get("hadm_id"))
            start = stay.timestamp
            if visit_id is None or start is None or hadm_id not in notes_by_admission:
                continue
            admission = admissions[hadm_id]
            label = _number(admission.attr_dict.get("hospital_expire_flag"))
            if label not in (0, 1):
                continue
            end = start + _WINDOW
            for value in (
                attrs.get("outtime"),
                admission.attr_dict.get("dischtime"),
                admission.attr_dict.get("deathtime"),
            ):
                if (end_time := _datetime(value)) is not None:
                    end = min(end, end_time)
            notes = [
                note
                for note in notes_by_admission[hadm_id]
                if start <= note.timestamp <= end
            ]
            if not notes:
                continue
            sample = self._sample(
                patient, stay, admission, person, visit_id, int(label), notes
            )
            if sample is not None:
                samples.append(sample)
        return samples

    def _sample(
        self,
        patient: Patient,
        stay: Event,
        admission: Event,
        person: Mapping[str, Any],
        visit_id: str,
        label: int,
        notes: list[Event],
    ) -> dict[str, Any] | None:
        tokenizer = self.tokenizer
        if tokenizer is None:
            tokenizer = _load_tokenizer(self.pretrained_model_name)
        if (
            tokenizer.cls_token_id is None
            or tokenizer.sep_token_id is None
            or not tokenizer.unk_token
        ):
            raise ValueError("Use a BERT tokenizer with CLS, SEP, and UNK tokens")
        cleaned = [
            _PHI.sub(f" {tokenizer.unk_token} ", note.attr_dict["text"]).strip()
            for note in sorted(notes, key=_note_order, reverse=True)
        ]
        patient_id = str(patient.patient_id)
        chunks, _ = self.chunker(
            {"patient_id": patient_id, "visit_id": visit_id, "notes": cleaned},
            tokenizer,
        )
        if not chunks:
            return None
        scores = self.acuity_scores.get(visit_id, stay.attr_dict)
        demographics = {**admission.attr_dict, "gender": person.get("gender")}
        return {
            "patient_id": patient_id,
            "visit_id": visit_id,
            "input_ids": chunks,
            "acuity": [
                _age(person.get("dob"), admission.timestamp),
                _number(scores.get("oasis")),
                _number(scores.get("saps_ii", scores.get("sapsii"))),
                _number(scores.get("sofa")),
            ],
            "label": label,
            **{field: _identifier(demographics.get(field)) for field in _DEMOGRAPHICS},
        }
