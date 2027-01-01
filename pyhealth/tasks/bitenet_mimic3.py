"""BiteNet supervised histories for MIMIC-III (Peng et al., ICDM 2020).

Paper https://arxiv.org/abs/2009.13252
Reference https://github.com/Xueping/BiteNet/blob/f9760e5/dataset/dataset_full.py
"""

import json
import re
from abc import abstractmethod
from collections import Counter, defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path

import polars as pl

from pyhealth.data import Event, Patient
from pyhealth.processors.base_processor import Processor
from pyhealth.processors.nested_sequence_processor import NestedSequenceProcessor
from pyhealth.tasks.base_task import BaseTask


@dataclass(frozen=True)
class BiteNetConfig:
    """Preprocessing settings shared by the MIMIC-III prediction tasks.

    Count distinct admissions before filtering. After filtering, require
    enough visits for at least one input and one held-out outcome.
    """

    visit_threshold: int = 2
    min_frequency: int = 5
    min_valid_visits: int = 2
    max_history: int = 10
    max_procedures: int = 10

    def __post_init__(self):
        if self.visit_threshold < 2 or self.min_valid_visits < 2:
            raise ValueError("Require at least two visits before and after filtering")
        if min(self.min_frequency, self.max_history, self.max_procedures) < 1:
            raise ValueError("Frequency and history limits must be positive")


@dataclass(frozen=True)
class _BiteNetSchema:
    """Prepared code filters and diagnosis labels shared across tasks."""

    config: BiteNetConfig
    diagnoses: dict[str, int] | None
    procedures: dict[str, int] | None
    max_diagnoses: int
    mapping: dict[str, str]
    labels: tuple[str, ...]

    def category(self, code: str) -> str:
        """Match the authors' four-character E and three-character other prefixes."""
        match = re.fullmatch(
            r"([0-9]{3}|V[0-9]{2})(?:\.?[0-9]{1,2})?|(E[0-9]{3})(?:\.?[0-9])?",
            code,
        )
        if match is None:
            raise ValueError("Malformed ICD-9 diagnosis. Preserve leading zeros.")
        prefix = match[1] or match[2]
        if prefix not in self.mapping:
            raise ValueError("Unmapped ICD-9 target. Check the hierarchy and input codes.")
        return self.mapping[prefix]


class BiteNetProcessor(Processor):
    """Prepare a reusable BiteNet schema before patient samples are built."""

    @staticmethod
    def process(
        events: pl.LazyFrame | None = None, *,
        config: BiteNetConfig | None = None, include_procedures: bool = False,
        hierarchy_path: str | Path | None = None,
    ) -> _BiteNetSchema:
        """Count raw events and prepare the optional diagnosis label order.

        Supply MIMIC3Dataset.global_event_df for the reference filters.
        Without events, retain all codes and use hierarchy file order.
        """
        if config is not None and events is None:
            raise ValueError("Supply events to apply the BiteNet configuration")
        config = config or BiteNetConfig()
        diagnoses = procedures = None
        max_diagnoses = 0
        if events is not None:
            diagnoses, procedures, max_diagnoses = BiteNetProcessor._counts(
                events, config.visit_threshold, config.min_frequency, include_procedures
            )
        mapping, labels = {}, []
        if hierarchy_path is not None:
            mapping, labels = BiteNetProcessor._hierarchy(hierarchy_path)
        schema = _BiteNetSchema(
            config, diagnoses, procedures, max_diagnoses, mapping, tuple(labels)
        )
        if labels and diagnoses is not None:
            # Rank by distinct retained codes per category, not visits.
            frequencies = Counter(schema.category(code) for code in diagnoses)
            if not frequencies:
                raise ValueError("No diagnoses survived filtering")
            return replace(schema, labels=tuple(k for k, _ in frequencies.most_common()))
        return schema

    @staticmethod
    def _hierarchy(hierarchy_path):
        """Index the inclusive second-level ranges in Peng et al.'s codes_2L.json."""
        with Path(hierarchy_path).open(encoding="utf-8") as source:
            paths = json.load(source)
        if not isinstance(paths, list) or not paths:
            raise ValueError("Expected second-level ICD-9 categories")
        categories = []
        mapping = {}
        for path in paths:
            if not (
                isinstance(path, list) and len(path) == 2
                and isinstance(path[1], dict) and path[1].get("depth") == 2
                and isinstance(path[1].get("code"), str)
            ):
                raise ValueError("Expected a second-level ICD-9 code in each path")
            category = path[1]["code"]
            categories.append(category)
            for prefix in BiteNetProcessor._category_prefixes(category):
                if prefix in mapping:
                    raise ValueError(f"Overlapping ICD-9 categories at {prefix}")
                mapping[prefix] = category
        return mapping, categories

    @staticmethod
    def _category_prefixes(category: str) -> Iterator[str]:
        """Expand a BiteNet singleton or inclusive range into fixed-width prefixes.

        Peng et al. define the categories in utils/ontologies/codes_2L.json
        and compare prefixes against their endpoints in SecondLevelCodes.
        This implementation validates and expands each range once for lookup.

        https://github.com/Xueping/BiteNet/blob/f9760e5/utils/icd9_ontology.py#L19-L38
        """
        endpoint = re.compile(r"[0-9]{3}|V[0-9]{2}|E[0-9]{3}")
        start, separator, end = category.partition("-")
        if not separator:
            end = start
        if not endpoint.fullmatch(start) or not endpoint.fullmatch(end):
            raise ValueError(f"Invalid ICD-9 category: {category}")
        letter = start.rstrip("0123456789")
        if end.rstrip("0123456789") != letter or start > end:
            raise ValueError(f"Invalid ICD-9 range: {category}")
        width = len(start) - len(letter)
        low = int(start.removeprefix(letter))
        high = int(end.removeprefix(letter))
        for number in range(low, high + 1):
            yield f"{letter}{number:0{width}d}"

    @staticmethod
    def _counts(events, visit_threshold, min_frequency, include_procedures):
        if "_source_row" not in events.collect_schema():
            events = events.with_row_index("_source_row")

        def rows(table):
            return events.filter(pl.col("event_type") == table).select(
                "patient_id", "_source_row",
                pl.col(f"{table}/hadm_id").alias("visit"),
                pl.col(f"{table}/icd9_code").str.strip_chars().alias("code"),
            ).drop_nulls("visit")

        dx = rows("diagnoses_icd").filter(
            pl.col("visit").n_unique().over("patient_id") >= visit_threshold
        )
        # The release traverses patients, then visits, in first diagnosis-row
        # order. Counter.most_common breaks frequency ties by first occurrence.
        keys = ["patient_id", "visit"]
        ordered = dx.sort(
            pl.col("_source_row").min().over("patient_id"),
            pl.col("_source_row").min().over(keys),
            "_source_row",
        )

        def counts(frame):
            retained = (
                frame.filter(pl.col("code") != "")
                .group_by("code", maintain_order=True).len()
                .filter(pl.col("len") >= min_frequency)
                .sort("len", descending=True, maintain_order=True)
            )
            return dict(retained.collect().iter_rows())

        procedures = None
        if include_procedures:
            # Follow diagnosis visit order, then procedure source order within
            # each visit. An unordered join can change tied embedding IDs.
            visits = (
                ordered.select(keys).unique(maintain_order=True)
                .with_row_index("visit_order")
            )
            tx = (
                rows("procedures_icd").join(visits, on=keys, how="inner")
                .sort("visit_order", "_source_row")
            )
            procedures = counts(tx)
        diagnoses = counts(ordered)
        width = (
            dx.filter(pl.col("code").is_in(list(diagnoses)))
            .group_by(keys).len()
            .select(pl.col("len").max()).collect().item()
        )
        return diagnoses, procedures, width or 0

    @staticmethod
    def holdout(patient: Patient, schema: _BiteNetSchema):
        """Reserve the last eligible admission before any target mapping."""
        config = schema.config
        dx = _codes(patient, "diagnoses_icd", "DX:", schema.diagnoses)
        if len(dx) < config.visit_threshold:
            return None
        visits = [
            v for v in patient.get_events(event_type="admissions")
            if v.timestamp is not None and dx.get(v.hadm_id)
        ]
        if len(visits) < config.min_valid_visits:
            return None
        return visits[-config.max_history - 1:-1], visits[-1], dx


class _BiteNetCodes(NestedSequenceProcessor):
    """Preserve the vocabulary that determined eligibility before splitting.

    Training-only refitting would merge unseen codes into one embedding row
    and could truncate longer evaluation visits.
    """

    def __init__(self, tokens: list[str], width: int):
        super().__init__()
        self._max_inner_len = max(1, width)
        for token in tokens:
            self.code_vocab[token] = len(self.code_vocab)
        self._next_index = len(self.code_vocab)

    def fit(self, samples, field):
        """The event processor has already fitted the vocabulary and width."""


def _codes(patient, table, prefix, vocabulary=None):
    """Preserve source order within each admission and retain full ICD-9 codes."""
    grouped = defaultdict(list)
    for event in patient.get_events(event_type=table):
        if event.hadm_id is None:
            continue
        visit = grouped[event.hadm_id]
        code = (event.icd9_code or "").strip()
        if code and (vocabulary is None or code in vocabulary):
            visit.append(prefix + code)
    return grouped


class _BiteNetMIMIC3(BaseTask):
    """Share visit selection and input construction across label definitions."""

    input_schema = {"codes": "nested_sequence", "interval": "tensor"}

    def __init__(
        self, include_procedures: bool = False, *,
        events: pl.LazyFrame | None = None, config: BiteNetConfig | None = None,
        schema: _BiteNetSchema | None = None,
    ) -> None:
        super().__init__()
        if schema is None:
            schema = BiteNetProcessor.process(
                events, config=config, include_procedures=include_procedures
            )
        elif events is not None or config is not None:
            raise ValueError("Pass events and config or a prepared schema")
        if include_procedures and schema.diagnoses is not None and schema.procedures is None:
            raise ValueError("Build the schema with include_procedures=True for Dx&Tx")
        self.include_procedures = include_procedures
        self.schema = schema
        if schema.diagnoses is not None:
            tokens = ["DX:" + code for code in schema.diagnoses]
            width = schema.max_diagnoses
            if include_procedures:
                tokens.extend("TX:" + code for code in schema.procedures)
                width += schema.config.max_procedures
            self.input_schema = {
                "codes": (_BiteNetCodes, {"tokens": tokens, "width": width}),
                "interval": "tensor",
            }

    @abstractmethod
    def _target(self, index: Event, target: Event, diagnoses: list[str]) -> dict | None:
        """Build the held-out outcome or skip an ineligible pair."""

    def __call__(self, patient: Patient) -> list[dict]:
        """Withhold the last eligible visit. Missing follow-up yields no sample."""
        selection = BiteNetProcessor.holdout(patient, self.schema)
        if selection is None:
            return []
        history, target, dx = selection
        index = history[-1]
        label = self._target(index, target, dx[target.hadm_id])
        if label is None:
            return []

        codes = [dx[v.hadm_id] for v in history]
        if self.include_procedures:
            tx = _codes(
                patient, "procedures_icd", "TX:",
                self.schema.procedures,
            )
            limit = self.schema.config.max_procedures
            codes = [row + tx[v.hadm_id][:limit] for row, v in zip(codes, history)]
        first = history[0].timestamp.date()
        return [{
            "patient_id": patient.patient_id,
            "visit_id": index.hadm_id,
            "codes": codes,
            "interval": [(v.timestamp.date() - first).days + 1 for v in history],
            **label,
        }]


class _BiteNetReadmissionMIMIC3(_BiteNetMIMIC3):
    output_schema = {"readmission": "binary"}

    def _target(self, index, target, diagnoses):
        label = self._label(index, target)
        return None if label is None else {"readmission": label}

    @abstractmethod
    def _label(self, index: Event, target: Event) -> int | None:
        """Return the protocol's binary label or None for an ineligible pair."""


class BiteNetOriginalReadmissionMIMIC3(_BiteNetReadmissionMIMIC3):
    """Follow the released BiteNet dataset_full.py readmission label.

    A return within 30 calendar days of the index admission is positive,
    including elective returns. Discharge time and admission type are unused.

    Args:
        events: Dataset global_event_df for internal vocabulary preparation.
        config: Selection and filtering settings. Requires events.
        schema: Optional prepared alternative to events and config.
        include_procedures: Append procedures up to the configured limit.
    """

    task_name = "BiteNetOriginalReadmissionMIMIC3"

    def _label(self, index: Event, target: Event) -> int:
        days = (target.timestamp.date() - index.timestamp.date()).days
        return int(days <= 30)


class BiteNetPaperReadmissionMIMIC3(_BiteNetReadmissionMIMIC3):
    """Approximate the unplanned return outcome in Peng et al., Section V-B.

    Count EMERGENCY and URGENT as unplanned within 30 calendar days of
    discharge. ELECTIVE returns are negative. Skip ambiguous in-window
    admission types and missing or inconsistent index discharge times.

    Args:
        events: Dataset global_event_df for internal vocabulary preparation.
        config: Selection and filtering settings. Requires events.
        schema: Optional prepared alternative to events and config.
        include_procedures: Append procedures up to the configured limit.
    """

    task_name = "BiteNetPaperReadmissionMIMIC3"

    def _label(self, index: Event, target: Event) -> int | None:
        try:
            discharge = datetime.fromisoformat(str(index.dischtime))
        except (AttributeError, ValueError):
            return None
        if not index.timestamp <= discharge <= target.timestamp:
            return None
        if (target.timestamp.date() - discharge.date()).days > 30:
            return 0
        kind = getattr(target, "admission_type", None)
        if kind in ("EMERGENCY", "URGENT"):
            return 1
        if kind == "ELECTIVE":
            return 0
        return None


class BiteNetDiagnosisMIMIC3(_BiteNetMIMIC3):
    """Predict distinct second-level ICD-9 categories at the final visit.

    Args:
        hierarchy_path: Path to the authors' utils/ontologies/codes_2L.json.
        events: Dataset global_event_df for internal vocabulary preparation.
        config: Selection and filtering settings. Requires events.
        schema: Optional prepared alternative to events and config.
        include_procedures: Append procedures up to the configured limit.
            Procedures never contribute to diagnosis labels.
    """

    task_name = "BiteNetDiagnosisMIMIC3"

    def __init__(
        self, hierarchy_path: str | Path | None = None, include_procedures: bool = False,
        *, events: pl.LazyFrame | None = None, config: BiteNetConfig | None = None,
        schema: _BiteNetSchema | None = None,
    ) -> None:
        if schema is None:
            schema = BiteNetProcessor.process(
                events, config=config, include_procedures=include_procedures,
                hierarchy_path=hierarchy_path,
            )
        elif hierarchy_path is not None or events is not None or config is not None:
            raise ValueError("Pass a prepared schema alone or supply raw inputs")
        if not schema.labels:
            raise ValueError("Diagnosis prediction requires a schema with a hierarchy")
        super().__init__(include_procedures, schema=schema)
        self.output_schema = {"diagnoses": ("multilabel", {"labels": list(schema.labels)})}

    def _target(self, index, target, diagnoses):
        categories = {self.schema.category(code.removeprefix("DX:")) for code in diagnoses}
        return {"diagnoses": sorted(categories)}
