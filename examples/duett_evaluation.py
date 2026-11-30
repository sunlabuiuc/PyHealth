"""Metrics and held-out evaluation helpers for the DuETT reproduction.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

from __future__ import annotations

import hashlib
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import torch
from numpy.typing import ArrayLike
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

from pyhealth.datasets import SampleDataset, create_sample_dataset, get_dataloader
from pyhealth.models import BaseModel
from pyhealth.tasks import DuETTPreprocessor, build_duett_sample

METRIC_ESTIMATOR = "sklearn.average_precision_score"
INPUTS = ("values", "counts", "bin_times", "static")


def fingerprint(path: Path) -> str:
    """Hash large archives without holding a second copy in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024**2), b""):
            digest.update(chunk)
    return digest.hexdigest()


def binary_scores(y_true: ArrayLike, y_prob: ArrayLike) -> dict:
    """Global cohort AP and AUROC; AP is not trapezoidal PR integration.

    Accept vectors or single-column arrays. Undefined single-class AUROC is
    rejected explicitly rather than silently reporting a number or JSON NaN.
    """
    labels, probabilities = _binary_vectors(y_true, y_prob)
    return {
        "pr_auc": float(average_precision_score(labels, probabilities)),
        "roc_auc": float(roc_auc_score(labels, probabilities)),
    }


def _binary_vectors(
    y_true: ArrayLike, y_prob: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    labels, probabilities = np.asarray(y_true), np.asarray(y_prob)
    for name, array in (("labels", labels), ("probabilities", probabilities)):
        if array.ndim != 1 and not (array.ndim == 2 and array.shape[1] == 1):
            raise ValueError(f"{name} must be a vector or single-column array")
    labels = labels.reshape(-1)
    probabilities = probabilities.reshape(-1).astype(np.float64)
    if not len(labels) or labels.shape != probabilities.shape:
        raise ValueError("Nonempty labels and probabilities must have equal length")
    if not np.isfinite(labels).all() or set(labels.tolist()) != {0, 1}:
        raise ValueError("Evaluation requires both binary label classes")
    if not np.isfinite(probabilities).all() or np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError("Probabilities must be finite and in [0, 1]")
    return labels.astype(np.int64), probabilities


def save_predictions(
    path: Path, patient_ids: ArrayLike, y_true: ArrayLike, y_prob: ArrayLike
) -> dict:
    """Save auditable patient-level probabilities and PR/ROC curve coordinates."""
    labels, probabilities = _binary_vectors(y_true, y_prob)
    ids = np.asarray(patient_ids, dtype=str)
    if ids.shape != labels.shape or len(set(ids.tolist())) != len(ids):
        raise ValueError("Patient IDs must be unique and align with predictions")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, patient_ids=ids, y_true=labels, y_prob=probabilities)
    precision, recall, pr_thresholds = precision_recall_curve(labels, probabilities)
    fpr, tpr, roc_thresholds = roc_curve(labels, probabilities)
    np.savez_compressed(
        path.with_name(path.stem + "_curves.npz"),
        precision=precision,
        recall=recall,
        pr_thresholds=pr_thresholds,
        fpr=fpr,
        tpr=tpr,
        roc_thresholds=roc_thresholds,
    )
    return binary_scores(labels, probabilities)


def load_arrays(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    validate_arrays(arrays)
    return arrays


def validate_arrays(arrays: dict) -> None:
    ids, values, counts = arrays["patient_ids"], arrays["values"], arrays["counts"]
    if ids.ndim != 1 or not len(ids) or len(set(ids.tolist())) != len(ids):
        raise ValueError("Nonempty unique patient IDs are required")
    if values.ndim != 3 or values.shape != counts.shape or len(values) != len(ids):
        raise ValueError(
            "Value/count tensors must have aligned (patient, time, event) shapes"
        )
    if arrays["mortality"].shape != ids.shape:
        raise ValueError("Labels must align with patient IDs")
    _binary_vectors(arrays["mortality"], np.full(len(ids), 0.5))
    if arrays["bin_times"].shape != values.shape[:2]:
        raise ValueError("Bin times must align with patient/time axes")
    if arrays["static"].ndim != 2 or len(arrays["static"]) != len(ids):
        raise ValueError("Static features must align with patients")
    if any(not np.isfinite(arrays[key]).all() for key in INPUTS):
        raise ValueError("Preprocessed inputs must be finite")
    if np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError("Raw counts must be nonnegative integers")
    if np.any(values[counts == 0] != 0):
        raise ValueError("Missing normalized values must remain zero-filled")


def array_dataset(
    arrays: dict, reference: SampleDataset | None = None
) -> SampleDataset:
    """Reuse training-fitted processors when building held-out datasets."""
    samples = [
        {
            "patient_id": str(pid),
            "mortality": int(arrays["mortality"][i]),
            **{key: arrays[key][i].copy() for key in INPUTS},
        }
        for i, pid in enumerate(arrays["patient_ids"])
    ]
    fitted = (
        {}
        if reference is None
        else {
            "input_processors": reference.input_processors,
            "output_processors": reference.output_processors,
        }
    )
    return create_sample_dataset(
        samples, dict.fromkeys(INPUTS, "tensor"), {"mortality": "binary"}, **fitted
    )


@torch.no_grad()
def predict_binary(
    model: BaseModel, dataset: SampleDataset, batch_size: int = 32
) -> tuple[list, list, list]:
    """Evaluate with dropout disabled; metrics are computed after all batches."""
    model.eval()
    ids, labels, probabilities = [], [], []
    for batch in get_dataloader(
        dataset, batch_size=batch_size, shuffle=False, seed=2020
    ):
        output = model(**batch)
        ids.extend(batch["patient_id"])
        labels.extend(output["y_true"].reshape(-1).cpu().tolist())
        probabilities.extend(output["y_prob"].reshape(-1).cpu().tolist())
    _binary_vectors(labels, probabilities)
    return ids, labels, probabilities


def tree_features(arrays: dict, count_mode: str) -> np.ndarray:
    """Time-major values, raw counts/presence, then static; zero imputation.

    Inputs are already normalized by the clean training-fitted preprocessor.
    Missing values/statics remain zero, i.e. their standardized training mean;
    the separate count/presence block distinguishes missing dynamic values.
    Constant bin timestamps carry no patient information and are excluded.
    """
    if count_mode not in ("counts", "presence"):
        raise ValueError("count_mode must be counts or presence")
    counts = arrays["counts"]
    observed = counts if count_mode == "counts" else (counts > 0)
    return np.concatenate(
        [
            arrays["values"].reshape(len(counts), -1),
            observed.reshape(len(counts), -1),
            arrays["static"],
        ],
        axis=1,
    ).astype(np.float32)


def tree_dataset(
    arrays: dict, count_mode: str, reference: SampleDataset | None = None
) -> SampleDataset:
    features = tree_features(arrays, count_mode)
    samples = [
        {
            "patient_id": str(pid),
            "features": features[i],
            "mortality": int(arrays["mortality"][i]),
        }
        for i, pid in enumerate(arrays["patient_ids"])
    ]
    fitted = (
        {}
        if reference is None
        else {
            "input_processors": reference.input_processors,
            "output_processors": reference.output_processors,
        }
    )
    return create_sample_dataset(
        samples, {"features": "tensor"}, {"mortality": "binary"}, **fitted
    )


def rebuild_test(
    raw_records: dict,
    prep: DuETTPreprocessor,
    ids: Iterable[str],
    rate: float,
    seed: int,
) -> dict:
    """Drop raw observations before binning, retaining even emptied patients.

    Each record supplies minutes/parameters/raw_values, raw static descriptors
    and mortality. The existing pure builder keys its RNG by patient/seed,
    so a condition is generated once and passed unchanged to both A and C.
    No preprocessing fit is performed here.
    """
    samples = []
    for pid in ids:
        record = raw_records[str(pid)]
        dynamic = build_duett_sample(
            record["minutes"],
            record["parameters"],
            record["raw_values"],
            n_bins=prep.n_bins,
            observation_hours=prep.observation_hours,
            variables=prep.variables,
            missingness_rate=rate,
            corruption_seed=seed,
            patient_id=str(pid),
            keep_empty=True,
        )
        samples.append(
            prep.transform(
                {
                    "patient_id": str(pid),
                    "mortality": record["mortality"],
                    "static": record["static"],
                    **dynamic,
                }
            )
        )
    arrays = {key: np.stack([sample[key] for sample in samples]) for key in INPUTS}
    arrays.update(
        patient_ids=np.asarray(ids, dtype=str),
        mortality=np.asarray(
            [sample["mortality"] for sample in samples], dtype=np.int64
        ),
    )
    validate_arrays(arrays)
    return arrays


def summarize_conditions(rows: list[dict]) -> list[dict]:
    """Spread across corruption seeds only; clean evaluation appears once."""
    groups = defaultdict(list)
    for row in rows:
        groups[(row["run_id"], row["missingness_rate"])].append(row)
    summaries = []
    for (run_id, rate), entries in sorted(groups.items()):
        seeds = [entry["corruption_seed"] for entry in entries]
        if len(set(seeds)) != len(seeds) or (rate == 0 and seeds != [None]):
            raise ValueError("Duplicate conditions or repeated clean seeds")
        if rate > 0 and (
            None in seeds or any(not isinstance(seed, int) for seed in seeds)
        ):
            raise ValueError("Corrupted evaluations require integer corruption seeds")
        summary = {
            "run_id": run_id,
            "missingness_rate": rate,
            "corruption_seeds": seeds,
            "n": len(entries),
        }
        for metric in ("pr_auc", "roc_auc"):
            values = np.array([entry[metric] for entry in entries])
            if not np.isfinite(values).all():
                raise ValueError("Nonfinite evaluation metrics")
            summary.update(
                {
                    f"{metric}_mean": float(values.mean()),
                    f"{metric}_std": float(values.std(ddof=1))
                    if len(values) > 1
                    else None,
                    f"{metric}_min": float(values.min()),
                    f"{metric}_max": float(values.max()),
                }
            )
        summaries.append(summary)
    return summaries


def paired_differences(rows: list[dict]) -> list[dict]:
    """A minus C on identical corrupted inputs; no significance claim."""
    paired = defaultdict(dict)
    for row in rows:
        if row["run_id"] in ("A", "C"):
            key = (row["missingness_rate"], row["corruption_seed"])
            if row["run_id"] in paired[key]:
                raise ValueError("Duplicate paired condition")
            paired[key][row["run_id"]] = row
    differences = []
    for (rate, seed), pair in paired.items():
        if (
            set(pair) != {"A", "C"}
            or pair["A"]["test_data_sha256"] != pair["C"]["test_data_sha256"]
        ):
            raise ValueError("A/C must share the same evaluated test inputs")
        differences.append(
            {
                "run_id": "A_minus_C",
                "missingness_rate": rate,
                "corruption_seed": seed,
                **{
                    metric: pair["A"][metric] - pair["C"][metric]
                    for metric in ("pr_auc", "roc_auc")
                },
            }
        )
    return summarize_conditions(differences)
