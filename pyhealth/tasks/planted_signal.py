# Author: Yuzhe Zhao
# Description: Synthetic EHR planted-signal task with ground-truth feature masks.

from __future__ import annotations

import os
import tempfile
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
import torch

from .base_task import BaseTask
from .task_card import FeatureInfo, TaskCard

if TYPE_CHECKING:
    from ..datasets.sample_dataset import SampleDataset
    from ..datasets.splitter import Split

PLANTED_SIGNAL_COMPLEXITIES: tuple[str, ...] = (
    "single",
    "conjunctive",
    "temporal_order",
)
_SIGNAL_COUNTS: dict[str, int] = {"single": 1, "conjunctive": 2, "temporal_order": 2}
_COMPLEXITY_SALTS: dict[str, int] = {
    "single": 101,
    "conjunctive": 202,
    "temporal_order": 303,
}
_CONFIG_YAML = """version: "1.0"
tables:
  events:
    file_path: "events.parquet"
    patient_id: "patient_id"
    timestamp: "timestamp"
    timestamp_format: "%Y-%m-%d %H:%M:%S"
    attributes:
      - "visit_id"
      - "codes"
      - "planted_positions"
      - "label"
      - "signal_complexity"
"""


def _validate_complexity(complexity: Any) -> str:
    """Validates that ``complexity`` names a supported planted-signal rule."""
    if not isinstance(complexity, str) or complexity not in PLANTED_SIGNAL_COMPLEXITIES:
        raise ValueError(f"Unknown complexity {complexity!r}.")
    return complexity


def _validate_int(value: Any, name: str, minimum: int | None = None) -> int:
    """Validates a strict ``int`` parameter (rejecting ``bool``) and lower bound."""
    if type(value) is not int:
        raise TypeError(f"{name} must be an int.")
    if minimum is not None and value < minimum:
        raise ValueError(name)
    return value


def _validate_generator_args(
    complexity: Any,
    n_patients: Any,
    seq_len_range: Any,
    vocab_size: Any,
    seed: Any,
) -> tuple[str, int, tuple[int, int], int, int]:
    """Validates synthetic cohort generation arguments."""
    checked_comp = _validate_complexity(complexity)
    checked_patients = _validate_int(n_patients, "n_patients", 2)
    if (
        isinstance(seq_len_range, (str, bytes))
        or not isinstance(seq_len_range, Sequence)
        or len(seq_len_range) != 2
    ):
        raise ValueError("Invalid seq_len_range.")
    min_len = _validate_int(seq_len_range[0], "seq_len_range[0]")
    max_len = _validate_int(seq_len_range[1], "seq_len_range[1]")
    if min_len < 2 or max_len < min_len:
        raise ValueError("Expected 2 <= min_len <= max_len.")
    checked_vocab = _validate_int(vocab_size, "vocab_size", 2)
    checked_seed = _validate_int(seed, "seed")
    return (
        checked_comp,
        checked_patients,
        (min_len, max_len),
        checked_vocab,
        checked_seed,
    )


def _opaque_vocab(
    complexity: str, vocab_size: int, seed: int
) -> tuple[list[str], list[str]]:
    """Generates shuffled opaque ``C###`` signal and noise code vocabularies."""
    num_signals = _SIGNAL_COUNTS[complexity]
    total_codes = vocab_size + num_signals
    width = max(3, len(str(total_codes - 1)))
    code_pool = [f"C{idx:0{width}d}" for idx in range(total_codes)]
    seed_seq = np.random.SeedSequence(
        [abs(seed), vocab_size, _COMPLEXITY_SALTS[complexity], 0x51A17E]
    )
    permuted = [
        code_pool[int(idx)]
        for idx in np.random.default_rng(seed_seq).permutation(total_codes)
    ]
    return permuted[:num_signals], permuted[num_signals:]


def _build_records(
    complexity: str,
    n_patients: int,
    seq_len_range: tuple[int, int],
    vocab_size: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Synthesizes balanced patient records with hard-negative decoys and true masks."""
    rng = np.random.default_rng(seed)
    min_len, max_len = seq_len_range
    signal_codes, noise_codes = _opaque_vocab(complexity, vocab_size, seed)
    num_pos = n_patients // 2
    labels = np.array([1] * num_pos + [0] * (n_patients - num_pos), dtype=np.int64)
    rng.shuffle(labels)
    records: list[dict[str, Any]] = []
    neg_cursor = 0
    for idx in range(n_patients):
        patient_id = f"patient_{idx:04d}"
        seq_len = int(rng.integers(min_len, max_len + 1))
        codes = [
            noise_codes[int(code_idx)]
            for code_idx in rng.integers(0, vocab_size, size=seq_len)
        ]
        label = int(labels[idx])
        planted_pos: list[int] = []
        if complexity == "single" and label == 1:
            pos = int(rng.integers(0, seq_len))
            codes[pos] = signal_codes[0]
            planted_pos = [pos]
        elif complexity == "conjunctive":
            if label == 1:
                pos_a, pos_b = (
                    int(pos) for pos in rng.choice(seq_len, size=2, replace=False)
                )
                codes[pos_a] = signal_codes[0]
                codes[pos_b] = signal_codes[1]
                planted_pos = sorted([pos_a, pos_b])
            else:
                neg_bucket, neg_cursor = neg_cursor % 3, neg_cursor + 1
                if neg_bucket < 2:
                    codes[int(rng.integers(0, seq_len))] = signal_codes[neg_bucket]
        elif complexity == "temporal_order":
            if label == 1:
                late_pos = int(rng.integers(1, seq_len))
                codes[0] = signal_codes[0]
                codes[late_pos] = signal_codes[1]
                planted_pos = [0, late_pos]
            else:
                neg_bucket, neg_cursor = neg_cursor % 6, neg_cursor + 1
                if neg_bucket < 3:
                    codes[0] = signal_codes[1]
                    codes[int(rng.integers(1, seq_len))] = signal_codes[0]
                elif neg_bucket == 3:
                    codes[0] = signal_codes[0]
                elif neg_bucket == 4:
                    codes[int(rng.integers(1, seq_len))] = signal_codes[1]
        planted_mask = torch.zeros(seq_len, dtype=torch.bool)
        planted_mask[planted_pos] = True
        records.append(
            {
                "patient_id": patient_id,
                "timestamp": "2024-01-01 08:00:00",
                "visit_id": f"{patient_id}_v0",
                "codes": codes,
                "planted_positions": planted_pos,
                "label": label,
                "signal_complexity": complexity,
                "planted_feature_mask": planted_mask,
            }
        )
    return records


def _atomic_write(dest: Path, writer: Callable[[Path], Any]) -> None:
    """Writes ``dest`` via a sibling temporary file and atomic rename."""
    file_desc, tmp_name = tempfile.mkstemp(
        dir=dest.parent, prefix=f".{dest.name}.", suffix=".tmp"
    )
    os.close(file_desc)
    tmp_path = Path(tmp_name)
    try:
        writer(tmp_path)
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def generate_planted_signal_ehr(
    root: Path | str,
    complexity: str = "single",
    n_patients: int = 200,
    seq_len_range: tuple[int, int] = (8, 14),
    vocab_size: int = 32,
    seed: int = 42,
) -> Path:
    """Writes deterministic synthetic planted-signal EHR files to ``root``.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pyhealth.tasks.planted_signal import generate_planted_signal_ehr
        >>> with tempfile.TemporaryDirectory() as tmp:
        ...     out = generate_planted_signal_ehr(Path(tmp) / "e", "conjunctive", 12)
        ...     sorted(p.name for p in out.iterdir())
        ['config.yaml', 'events.csv', 'events.parquet']
    """
    gen_args = _validate_generator_args(
        complexity, n_patients, seq_len_range, vocab_size, seed
    )
    root_dir = Path(root)
    root_dir.mkdir(parents=True, exist_ok=True)
    columns = (
        "patient_id",
        "timestamp",
        "visit_id",
        "codes",
        "planted_positions",
        "label",
        "signal_complexity",
    )
    scalar_keys = (
        "patient_id",
        "timestamp",
        "visit_id",
        "label",
        "signal_complexity",
    )
    rows = [
        {
            **{key: str(record[key]) for key in scalar_keys},
            "codes": "|".join(record["codes"]),
            "planted_positions": "|".join(map(str, record["planted_positions"]))
            or "none",
        }
        for record in _build_records(*gen_args)
    ]
    csv_lines = [
        ",".join(columns),
        *(",".join(row[col] for col in columns) for row in rows),
    ]
    csv_text = "\n".join(csv_lines) + "\n"
    for filename, payload in (("events.csv", csv_text), ("config.yaml", _CONFIG_YAML)):
        _atomic_write(
            root_dir / filename, lambda path, txt=payload: path.write_text(txt, "utf-8")
        )
    table_df = pl.DataFrame(rows, schema=dict.fromkeys(columns, pl.String))
    _atomic_write(root_dir / "events.parquet", table_df.write_parquet)
    return root_dir


def create_planted_signal_dataset(
    complexity: str = "single",
    n_patients: int = 120,
    seq_len_range: tuple[int, int] = (8, 12),
    vocab_size: int = 32,
    seed: int = 42,
    split: Split | None = None,
) -> SampleDataset | tuple[SampleDataset, ...]:
    """Builds an in-memory :class:`~pyhealth.datasets.SampleDataset` (train-fit split).

    Examples:
        >>> from pyhealth.datasets import PatientSplit
        >>> from pyhealth.tasks.planted_signal import create_planted_signal_dataset
        >>> split = PatientSplit((0.7, 0.15, 0.15), seed=42)
        >>> splits = create_planted_signal_dataset("single", 20, split=split)
        >>> sum(len(ds) for ds in splits), "planted_feature_mask" in splits[0][0]
        (20, True)
    """
    from ..datasets.sample_dataset import SampleBuilder, create_sample_dataset

    gen_args = _validate_generator_args(
        complexity, n_patients, seq_len_range, vocab_size, seed
    )
    task = PlantedSignalTask(complexity=gen_args[0])
    sample_keys = ("patient_id", "visit_id", "codes", "label", "planted_feature_mask")
    samples = [
        {key: record[key] for key in sample_keys}
        for record in _build_records(*gen_args)
    ]
    dataset_kwargs = {
        "input_schema": task.input_schema,
        "output_schema": task.output_schema,
        "dataset_name": "PlantedSignalEHR",
        "task_name": task.task_name,
    }
    if split is None:
        return create_sample_dataset(samples=samples, **dataset_kwargs)
    builder = SampleBuilder(task.input_schema, task.output_schema)
    builder.fit(samples, split=split)
    assert builder.split_indices is not None
    full_dataset = create_sample_dataset(
        samples=samples,
        **dataset_kwargs,
        input_processors=builder.input_processors,
        output_processors=builder.output_processors,
    )
    return tuple(
        full_dataset.subset(indices.tolist()) for indices in builder.split_indices
    )


class PlantedSignalTask(BaseTask):
    """Planted-signal binary task with ground-truth feature masks (RQ2).

    See https://pyhealth.readthedocs.io/en/latest/research/rq2_llm_interpreters.html.

    Examples:
        >>> import polars as pl
        >>> from datetime import datetime
        >>> from pyhealth.data import Patient
        >>> from pyhealth.tasks.planted_signal import PlantedSignalTask
        >>> df = pl.DataFrame({
        ...     "event_type": ["events"], "timestamp": [datetime(2024, 1, 1, 8)],
        ...     "events/visit_id": ["v0"], "events/codes": ["C004|C011|C002"],
        ...     "events/planted_positions": ["1"], "events/label": ["1"]})
        >>> task = PlantedSignalTask("single")
        >>> out = task(Patient("p0", df))
        >>> out[0]["planted_feature_mask"].tolist()
        [False, True, False]
    """

    def __init__(self, complexity: str = "single") -> None:
        self.complexity = _validate_complexity(complexity)
        self.task_name = f"planted_signal_{self.complexity}"
        self.input_schema = {"codes": "sequence"}
        self.output_schema = {"label": "binary"}
        super().__init__()

    def task_card(self) -> TaskCard:
        """Returns a :class:`~pyhealth.tasks.TaskCard` describing the planted rule.

        Examples:
            >>> from pyhealth.tasks.planted_signal import PlantedSignalTask
            >>> PlantedSignalTask("conjunctive").task_card().outcome["text"]
            'binary clinical outcome triggered by the planted feature rule'
        """
        rule_notes = {
            "single": "Positive iff the latent trigger token appears.",
            "conjunctive": "Positive iff both latent causal tokens co-occur.",
            "temporal_order": "Positive iff onset at index 0 precedes progression.",
        }[self.complexity]
        return TaskCard(
            population=("Synthetic cohort", "Balanced."),
            prediction_time=("End of sequence", "Observed before scoring."),
            outcome=(
                "binary clinical outcome triggered by the planted feature rule",
                rule_notes,
            ),
            horizon=("Index encounter", rule_notes),
            features={
                "codes": FeatureInfo("Opaque code stream", "events", "", "C000..")
            },
            notes=rule_notes,
        )

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        samples: list[dict[str, Any]] = []
        expected_count = _SIGNAL_COUNTS[self.complexity]
        for event in patient.get_events("events"):
            attr_dict = getattr(event, "attr_dict", {})
            if "signal_complexity" in attr_dict:
                cohort_comp = str(event["signal_complexity"] or "").strip()
                if (
                    cohort_comp
                    and cohort_comp.lower() not in {"none", "nan"}
                    and cohort_comp != self.complexity
                ):
                    raise ValueError("Cohort does not match task complexity.")
            raw_codes = event["codes"]
            codes = (
                []
                if raw_codes is None
                else [token for token in str(raw_codes).split("|") if token]
            )
            if not codes:
                continue
            planted_pos: list[int] = []
            pos_str = str(event["planted_positions"] or "").strip()
            if pos_str and pos_str.lower() not in {"none", "nan"}:
                for part in pos_str.split("|"):
                    pos = int(part.strip())
                    if not (0 <= pos < len(codes)):
                        raise ValueError(f"Position {pos} out of bounds.")
                    planted_pos.append(pos)
            if len(set(planted_pos)) != len(planted_pos):
                raise ValueError("Duplicate positions.")
            label = int(event["label"])
            if label not in (0, 1):
                raise ValueError("Expected binary label.")
            if label == 0 and planted_pos:
                raise ValueError("Negative with planted.")
            if label == 1 and len(planted_pos) != expected_count:
                raise ValueError(f"Requires {expected_count}.")
            if (
                label == 1
                and self.complexity == "temporal_order"
                and not (planted_pos[0] == 0 < planted_pos[1])
            ):
                raise ValueError("Expected 0 == p0 < p1.")
            planted_mask = torch.zeros(len(codes), dtype=torch.bool)
            planted_mask[planted_pos] = True
            samples.append(
                {
                    "patient_id": str(patient.patient_id),
                    "visit_id": str(event["visit_id"]),
                    "codes": codes,
                    "label": label,
                    "planted_feature_mask": planted_mask,
                }
            )
        return samples
