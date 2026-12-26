"""Automated label audits for PyHealth benchmark tasks (RQ4, BTY-102).

Checks emitted task labels against their clinical definitions and inputs across
three dimensions:

- :func:`check_prevalence`: class counts, positive rates, degeneracy, missing
  classes and prevalence bounds.
- :func:`check_label_direction`: compares emitted task labels against a
  declarative clinical-definition oracle on raw source patient records,
  detecting inverted binary labels, definition mismatches and silent coercion
  of missing or undefined source statuses.
- :func:`check_input_fixed_labels`: detects samples whose label is fixed or
  trivially determined by inputs (identical input profiles, zero-entropy single
  tokens, ``None`` entries in coded sequences and strong sequence-length
  shortcuts).

:func:`audit_task_labels` runs all checks on one ``(dataset, task)`` pair, and
:func:`run_demo_label_audits` audits the bundled open demo suites. Reports hold
field names, task metadata and aggregate counts only—never patient IDs or
patient values—so they can be published directly under
``leaderboard/research/rq4/``.
"""

from __future__ import annotations

import logging
import math
import tempfile
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from ..data import Patient

logger = logging.getLogger(__name__)

AuditCheckName = Literal[
    "prevalence",
    "label_direction",
    "exact_input_determinism",
    "token_determinism",
    "null_inputs",
    "length_shortcut",
    "null_patient_ids",
]
AuditSeverity = Literal["info", "warning", "error"]
AuditStatus = Literal["pass", "flag", "not_checked"]

LabelOracle = Callable[[Patient, Mapping[str, Any]], Any]


@dataclass(frozen=True)
class LabelAuditFinding:
    """Aggregate result of one label-audit check on one field or task.

    Reports only aggregate counts and field names (never patient IDs or raw
    patient values).

    Examples:
        >>> f = LabelAuditFinding("prevalence", "mortality", "pass", "info", 20, 0, "ok")
        >>> f.to_dict()["status"]
        'pass'
    """

    check: AuditCheckName
    field: str
    status: AuditStatus
    severity: AuditSeverity
    n_checked: int
    n_flagged: int
    detail: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize finding to a JSON-compatible dictionary."""
        return {
            "check": self.check,
            "field": self.field,
            "status": self.status,
            "severity": self.severity,
            "n_checked": int(self.n_checked),
            "n_flagged": int(self.n_flagged),
            "detail": self.detail,
        }


@dataclass
class LabelAuditReport:
    """Aggregate label-audit report for a single ``(dataset, task)`` pair.

    Examples:
        >>> rep = LabelAuditReport("demo_task", "demo_ds", "y", "binary", 10, 5)
        >>> rep.passed
        True
    """

    task_name: str
    dataset_name: str
    label_key: str
    label_mode: str
    n_samples: int
    n_patients: int
    prevalence: dict[str, Any] = field(default_factory=dict)
    findings: list[LabelAuditFinding] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def flagged(self) -> list[LabelAuditFinding]:
        """Findings with ``status == 'flag'``."""
        return [f for f in self.findings if f.status == "flag"]

    @property
    def errors(self) -> list[LabelAuditFinding]:
        """Flagged findings with ``severity == 'error'``."""
        return [
            f
            for f in self.findings
            if f.status == "flag" and f.severity == "error"
        ]

    @property
    def passed(self) -> bool:
        """True when no error-level findings were raised and samples exist.

        Warning-level findings (such as cohort-definition mismatches or length
        shortcuts) are still surfaced in :attr:`flagged` and ``n_flagged`` even
        when ``passed`` is True.
        """
        return self.n_samples > 0 and len(self.errors) == 0

    def to_dict(self) -> dict[str, Any]:
        """Serialize report to an aggregate-only JSON-compatible dictionary."""
        return {
            "task_name": self.task_name,
            "dataset_name": self.dataset_name,
            "label_key": self.label_key,
            "label_mode": self.label_mode,
            "n_samples": int(self.n_samples),
            "n_patients": int(self.n_patients),
            "passed": self.passed,
            "n_flagged": len(self.flagged),
            "n_errors": len(self.errors),
            "prevalence": self.prevalence,
            "findings": [f.to_dict() for f in self.findings],
            "notes": list(self.notes),
        }


def _extract_scalar(value: Any, mode: str | None = None) -> Any:
    if mode == "multilabel":
        return value
    if hasattr(value, "numel") and value.numel() == 1:
        return value.item()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (int, float)):
        return value[0]
    return value


def _infer_label_key_and_mode(task: Any) -> tuple[str, str]:
    schema = getattr(task, "output_schema", None)
    if not isinstance(schema, Mapping) or not schema:
        raise ValueError(
            f"Task {type(task).__name__} has no non-empty output_schema."
        )
    # Multi-output survival tasks expose separate 'duration' and 'event' keys.
    if "duration" in schema and "event" in schema:
        return "duration,event", "survival"
    label_key = next(iter(schema))
    raw_mode = schema[label_key]
    mode = raw_mode[0] if isinstance(raw_mode, tuple) else str(raw_mode)
    if mode == "tensor":
        mode = "regression"
    return str(label_key), mode


def check_prevalence(
    samples: Sequence[Mapping[str, Any]],
    label_key: str,
    mode: str = "binary",
    *,
    expected_classes: Sequence[Any] | None = None,
    min_class_count: int = 2,
    prevalence_bounds: tuple[float, float] | None = None,
) -> tuple[dict[str, Any], list[LabelAuditFinding]]:
    """Audit label prevalence, class balance and class support.

    Args:
        samples: Raw task samples (each a mapping containing ``label_key``).
        label_key: Name of the target label field.
        mode: Task output mode (``"binary"``, ``"multiclass"``,
            ``"multilabel"``, ``"regression"`` or ``"survival"``).
        expected_classes: Optional expected class values for binary or
            multiclass tasks.
        min_class_count: Minimum count per observed class before raising a
            low-support warning.
        prevalence_bounds: Optional ``(low, high)`` expected positive-rate
            interval for binary or survival event indicators.

    Returns:
        Tuple of ``(prevalence_summary_dict, findings_list)``.

    Examples:
        >>> summary, findings = check_prevalence([{"y": 0}, {"y": 1}, {"y": 0}, {"y": 1}], "y")
        >>> summary["positive_rate"]
        0.5
    """
    n = len(samples)
    findings: list[LabelAuditFinding] = []
    if n == 0:
        findings.append(
            LabelAuditFinding(
                check="prevalence",
                field=label_key,
                status="flag",
                severity="error",
                n_checked=0,
                n_flagged=0,
                detail="Task produced 0 samples.",
            )
        )
        return {"n_samples": 0}, findings

    if mode == "survival" and label_key == "duration,event":
        raw_labels = [
            (_extract_scalar(s["duration"]), _extract_scalar(s["event"]))
            for s in samples
        ]
    else:
        raw_labels = [_extract_scalar(s[label_key], mode=mode) for s in samples]

    if mode == "multilabel":
        n_empty = sum(
            1 for y in raw_labels if y is None or len(list(y)) == 0
        )
        code_counts: Counter[Any] = Counter()
        lengths = []
        for y in raw_labels:
            items = list(y) if y is not None else []
            lengths.append(len(items))
            code_counts.update(items)
        summary: dict[str, Any] = {
            "n_samples": n,
            "n_unique_labels": len(code_counts),
            "mean_labels_per_sample": round(float(np.mean(lengths)), 4),
            "n_empty_label_samples": int(n_empty),
        }
        if n_empty > 0:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="warning",
                    n_checked=n,
                    n_flagged=n_empty,
                    detail=f"{n_empty}/{n} samples have an empty multilabel set.",
                )
            )
        elif n < min_class_count:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="warning",
                    n_checked=n,
                    n_flagged=n,
                    detail=f"Only {n} multilabel sample(s) produced on dataset.",
                )
            )
        else:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="pass",
                    severity="info",
                    n_checked=n,
                    n_flagged=0,
                    detail=(
                        f"{n} samples, {len(code_counts)} unique labels, "
                        f"mean {summary['mean_labels_per_sample']:.2f} labels/sample."
                    ),
                )
            )
        return summary, findings

    if mode == "survival" or (
        isinstance(raw_labels[0], tuple) and len(raw_labels[0]) == 2
    ):
        durations = [float(y[0]) for y in raw_labels]
        events = [int(y[1]) for y in raw_labels]
        event_rate = float(np.mean([e == 1 for e in events]))
        n_neg_dur = sum(1 for d in durations if not math.isfinite(d) or d < 0)
        summary = {
            "n_samples": n,
            "event_counts": {str(k): int(v) for k, v in sorted(Counter(events).items())},
            "event_rate": round(event_rate, 6),
            "median_duration": round(float(np.median(durations)), 4),
            "n_nonfinite_or_negative_duration": int(n_neg_dur),
        }
        if n_neg_dur > 0:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="error",
                    n_checked=n,
                    n_flagged=n_neg_dur,
                    detail=f"{n_neg_dur}/{n} survival samples have negative or non-finite duration.",
                )
            )
        if len(set(events)) < 2:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="error",
                    n_checked=n,
                    n_flagged=n,
                    detail=f"Survival event indicator is degenerate (only {sorted(set(events))}).",
                )
            )
        elif prevalence_bounds is not None and not (
            prevalence_bounds[0] <= event_rate <= prevalence_bounds[1]
        ):
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="warning",
                    n_checked=n,
                    n_flagged=n,
                    detail=(
                        f"Event rate {event_rate:.3f} outside expected bounds "
                        f"[{prevalence_bounds[0]:.3f}, {prevalence_bounds[1]:.3f}]."
                    ),
                )
            )
        elif not findings:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="pass",
                    severity="info",
                    n_checked=n,
                    n_flagged=0,
                    detail=f"Event rate {event_rate:.3f} ({sum(e == 1 for e in events)}/{n}).",
                )
            )
        return summary, findings

    if mode == "regression":
        arr = np.asarray(raw_labels, dtype=float)
        n_bad = int(np.sum(~np.isfinite(arr)))
        finite = arr[np.isfinite(arr)]
        summary = {
            "n_samples": n,
            "n_nonfinite": n_bad,
            "mean": round(float(np.mean(finite)), 6) if len(finite) else None,
            "std": round(float(np.std(finite)), 6) if len(finite) else None,
            "min": round(float(np.min(finite)), 6) if len(finite) else None,
            "max": round(float(np.max(finite)), 6) if len(finite) else None,
        }
        if n_bad > 0 or (len(finite) > 0 and float(np.std(finite)) == 0.0):
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="error",
                    n_checked=n,
                    n_flagged=n_bad if n_bad > 0 else n,
                    detail=(
                        f"{n_bad} non-finite targets."
                        if n_bad > 0
                        else "Regression target has zero variance."
                    ),
                )
            )
        else:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="pass",
                    severity="info",
                    n_checked=n,
                    n_flagged=0,
                    detail=f"Mean={summary['mean']:.3f}, std={summary['std']:.3f}.",
                )
            )
        return summary, findings

    # Binary or multiclass
    counts = Counter(raw_labels)
    class_counts = {str(k): int(v) for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))}
    summary = {
        "n_samples": n,
        "n_classes_observed": len(counts),
        "class_counts": class_counts,
    }
    if mode == "binary":
        n_pos = int(sum(v for k, v in counts.items() if k == 1))
        pos_rate = n_pos / n
        summary["positive_count"] = n_pos
        summary["positive_rate"] = round(pos_rate, 6)
        invalid_vals = [k for k in counts if k not in (0, 1)]
        if invalid_vals:
            n_inv = sum(counts[k] for k in invalid_vals)
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="error",
                    n_checked=n,
                    n_flagged=n_inv,
                    detail=f"Binary label contains non-binary values: {invalid_vals}.",
                )
            )

    if len(counts) < 2:
        findings.append(
            LabelAuditFinding(
                check="prevalence",
                field=label_key,
                status="flag",
                severity="error",
                n_checked=n,
                n_flagged=n,
                detail=f"Single-class degeneracy: observed only {list(counts.keys())}.",
            )
        )
    else:
        if expected_classes is not None:
            missing = [c for c in expected_classes if c not in counts]
            if missing:
                findings.append(
                    LabelAuditFinding(
                        check="prevalence",
                        field=label_key,
                        status="flag",
                        severity="warning",
                        n_checked=len(expected_classes),
                        n_flagged=len(missing),
                        detail=(
                            f"Missing {len(missing)}/{len(expected_classes)} expected "
                            f"classes on dataset: {missing}."
                        ),
                    )
                )
        rare = {k: v for k, v in counts.items() if v < min_class_count}
        if rare:
            findings.append(
                LabelAuditFinding(
                    check="prevalence",
                    field=label_key,
                    status="flag",
                    severity="warning",
                    n_checked=len(counts),
                    n_flagged=len(rare),
                    detail=(
                        f"{len(rare)} observed class(es) have fewer than "
                        f"{min_class_count} samples: {dict(rare)}."
                    ),
                )
            )
        if mode == "binary" and prevalence_bounds is not None:
            pr = summary["positive_rate"]
            if not (prevalence_bounds[0] <= pr <= prevalence_bounds[1]):
                findings.append(
                    LabelAuditFinding(
                        check="prevalence",
                        field=label_key,
                        status="flag",
                        severity="warning",
                        n_checked=n,
                        n_flagged=n,
                        detail=(
                            f"Positive rate {pr:.3f} outside expected bounds "
                            f"[{prevalence_bounds[0]:.3f}, {prevalence_bounds[1]:.3f}]."
                        ),
                    )
                )

    if not findings:
        if mode == "binary":
            detail = (
                f"Positive rate {summary['positive_rate']:.3f} "
                f"({summary['positive_count']}/{n})."
            )
        else:
            detail = f"{len(counts)} classes observed across {n} samples."
        findings.append(
            LabelAuditFinding(
                check="prevalence",
                field=label_key,
                status="pass",
                severity="info",
                n_checked=n,
                n_flagged=0,
                detail=detail,
            )
        )
    return summary, findings


def check_label_direction(
    patients: Sequence[Patient],
    task: Callable[[Patient], Sequence[Mapping[str, Any]]],
    expected_fn: LabelOracle,
    *,
    label_key: str,
    mode: str = "binary",
) -> LabelAuditFinding:
    """Verify emitted task labels against a raw-record clinical definition oracle.

    ``expected_fn(patient, sample)`` returns the label implied by the task's
    documented clinical definition, or ``None`` when the source record is
    missing, undefined or violates the documented cohort definition (e.g., an
    unknown discharge status silently coerced to ``0``, or a same-hospital
    ICU transfer emitted by a "next hospital visit" mortality task).

    Args:
        patients: Sequence of :class:`~pyhealth.data.Patient` records.
        task: Callable mapping a patient to its raw sample dicts.
        expected_fn: Oracle returning the expected label or ``None`` if
            undefined/ineligible.
        label_key: Name of the target label key in each emitted sample.
        mode: Output mode (``"binary"``, ``"multiclass"``, etc.).

    Returns:
        A :class:`LabelAuditFinding` summarizing direction/definition matches.

    Examples:
        >>> finding = check_label_direction([], lambda p: [], lambda p, s: 0, label_key="y")
        >>> finding.status
        'not_checked'
    """
    n_checked = 0
    n_mismatch = 0
    n_inverted = 0
    n_undefined = 0

    for patient in patients:
        for sample in task(patient):
            n_checked += 1
            emitted = _extract_scalar(sample[label_key], mode=mode)
            expected = expected_fn(patient, sample)
            if expected is None:
                n_undefined += 1
            elif emitted != expected:
                n_mismatch += 1
                if (
                    mode == "binary"
                    and emitted in (0, 1)
                    and expected in (0, 1)
                    and int(emitted) == 1 - int(expected)
                ):
                    n_inverted += 1

    if n_checked == 0:
        return LabelAuditFinding(
            check="label_direction",
            field=label_key,
            status="not_checked",
            severity="warning",
            n_checked=0,
            n_flagged=0,
            detail="No samples available to verify label direction.",
        )

    n_flagged = n_mismatch + n_undefined
    if n_flagged == 0:
        return LabelAuditFinding(
            check="label_direction",
            field=label_key,
            status="pass",
            severity="info",
            n_checked=n_checked,
            n_flagged=0,
            detail=f"All {n_checked} emitted labels match the source-record definition.",
        )

    parts = []
    if n_inverted > 0 and n_inverted == n_mismatch and n_mismatch > n_checked / 2:
        parts.append(
            f"likely INVERTED binary label ({n_inverted}/{n_checked} exact complements)"
        )
    elif n_mismatch > 0:
        parts.append(f"{n_mismatch}/{n_checked} labels disagree with source definition")
    if n_undefined > 0:
        parts.append(
            f"{n_undefined}/{n_checked} samples have undefined/ineligible source "
            "definition (e.g. missing status coerced or cohort mismatch)"
        )

    severity: AuditSeverity = "error" if n_mismatch > 0 else "warning"
    return LabelAuditFinding(
        check="label_direction",
        field=label_key,
        status="flag",
        severity=severity,
        n_checked=n_checked,
        n_flagged=n_flagged,
        detail="; ".join(parts) + ".",
    )


def _canonicalize_value(val: Any) -> Any:
    if isinstance(val, list):
        return tuple(_canonicalize_value(x) for x in val)
    if isinstance(val, tuple):
        return tuple(_canonicalize_value(x) for x in val)
    if isinstance(val, np.ndarray):
        return tuple(np.round(val.ravel().astype(float), 6).tolist())
    if hasattr(val, "detach"):
        arr = val.detach().cpu().numpy()
        return tuple(np.round(arr.ravel().astype(float), 6).tolist())
    return val


def _iter_sequence_tokens(val: Any) -> list[Any] | None:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], np.ndarray):
        # Timeseries (timestamps, values_array): not a discrete token sequence
        return None
    if isinstance(val, (list, tuple)):
        if not val:
            return []
        if isinstance(val[0], (list, tuple)):
            return [tok for sub in val for tok in sub]
        if any(isinstance(x, (np.ndarray, dict, set)) or hasattr(x, "detach") for x in val):
            return None
        return list(val)
    return None


def _sequence_length(val: Any) -> int | None:
    if isinstance(val, tuple) and len(val) == 2 and isinstance(val[1], np.ndarray):
        return len(val[0])
    toks = _iter_sequence_tokens(val)
    return len(toks) if toks is not None else None


def check_input_fixed_labels(
    samples: Sequence[Mapping[str, Any]],
    input_keys: Sequence[str],
    label_key: str,
    *,
    mode: str = "binary",
    min_group_size: int = 2,
    min_token_support: int = 3,
    length_corr_threshold: float = 0.5,
    length_auc_threshold: float = 0.85,
    null_check: bool = True,
) -> list[LabelAuditFinding]:
    """Detect samples whose label is fixed or trivially determined by inputs.

    Checks four failure modes using aggregate counts only:
    1. ``null_inputs``: ``None`` tokens inside coded sequence inputs.
    2. ``exact_input_determinism``: duplicate identical input profiles that
       deterministically fix one label (or carry conflicting labels).
    3. ``token_determinism``: individual tokens appearing in at least
       ``min_token_support`` samples whose conditional label is 100% constant
       on the minority class (zero conditional entropy).
    4. ``length_shortcut``: sequence length alone strongly predicts the label
       (``|Spearman rho| >= length_corr_threshold`` or binary length AUROC
       ``>= length_auc_threshold``).

    Examples:
        >>> samples = [{"c": ["a"], "y": 0}, {"c": ["b", "c"], "y": 1}]
        >>> [f.check for f in check_input_fixed_labels(samples, ["c"], "y")]
        ['exact_input_determinism', 'length_shortcut']
    """
    n = len(samples)
    if n == 0 or not input_keys:
        return []

    findings: list[LabelAuditFinding] = []
    if mode == "survival" and label_key == "duration,event":
        labels = [
            (_extract_scalar(s["duration"]), _extract_scalar(s["event"]))
            for s in samples
        ]
    else:
        labels = [_extract_scalar(s[label_key], mode=mode) for s in samples]

    # 1. Null tokens inside sequence inputs
    if null_check:
        for key in input_keys:
            n_with_null = 0
            n_seq_checked = 0
            for s in samples:
                toks = _iter_sequence_tokens(s.get(key))
                if toks is None:
                    continue
                n_seq_checked += 1
                if any(tok is None for tok in toks):
                    n_with_null += 1
            if n_with_null > 0:
                findings.append(
                    LabelAuditFinding(
                        check="null_inputs",
                        field=key,
                        status="flag",
                        severity="error",
                        n_checked=n_seq_checked,
                        n_flagged=n_with_null,
                        detail=(
                            f"{n_with_null}/{n_seq_checked} samples contain None "
                            f"values inside sequence field '{key}'."
                        ),
                    )
                )

    # 2. Exact identical input profile determinism / label conflicts
    # Only hash discrete/small inputs cleanly
    if mode in ("binary", "multiclass"):
        sig_to_labels: dict[Any, list[Any]] = defaultdict(list)
        for s, y in zip(samples, labels):
            try:
                sig = tuple((k, _canonicalize_value(s.get(k))) for k in input_keys)
                hash(sig)
            except TypeError:
                sig = None
            if sig is not None:
                sig_to_labels[sig].append(y)

        pure_groups = [
            ys
            for ys in sig_to_labels.values()
            if len(ys) >= min_group_size and len(set(ys)) == 1
        ]
        conflict_groups = [
            ys
            for ys in sig_to_labels.values()
            if len(ys) >= min_group_size and len(set(ys)) > 1
        ]
        n_pure_samples = sum(len(ys) for ys in pure_groups)
        n_conflict_samples = sum(len(ys) for ys in conflict_groups)
        if conflict_groups:
            findings.append(
                LabelAuditFinding(
                    check="exact_input_determinism",
                    field=",".join(input_keys),
                    status="flag",
                    severity="warning",
                    n_checked=n,
                    n_flagged=n_conflict_samples,
                    detail=(
                        f"{len(conflict_groups)} identical-input group(s) "
                        f"({n_conflict_samples}/{n} samples) have conflicting labels."
                    ),
                )
            )
        elif pure_groups:
            findings.append(
                LabelAuditFinding(
                    check="exact_input_determinism",
                    field=",".join(input_keys),
                    status="flag",
                    severity="warning",
                    n_checked=n,
                    n_flagged=n_pure_samples,
                    detail=(
                        f"{len(pure_groups)} identical-input group(s) "
                        f"({n_pure_samples}/{n} samples) map deterministically "
                        "to a single label."
                    ),
                )
            )
        else:
            findings.append(
                LabelAuditFinding(
                    check="exact_input_determinism",
                    field=",".join(input_keys),
                    status="pass",
                    severity="info",
                    n_checked=n,
                    n_flagged=0,
                    detail="No duplicate identical input profiles found.",
                )
            )

    # 3. Single-token zero-entropy determinism (minority-class fixation)
    if mode == "binary" and set(labels) == {0, 1}:
        counts = Counter(labels)
        minority = 1 if counts[1] <= counts[0] else 0
        min_rate = counts[minority] / n
        for key in input_keys:
            tok_samples: dict[Any, list[int]] = defaultdict(list)
            for idx, (s, y) in enumerate(zip(samples, labels)):
                toks = _iter_sequence_tokens(s.get(key))
                if toks is None:
                    continue
                for tok in set(toks):
                    if tok is not None:
                        tok_samples[tok].append(idx)
            eligible_toks = [
                (tok, idxs)
                for tok, idxs in tok_samples.items()
                if len(idxs) >= min_token_support
            ]
            n_tests = max(1, len(eligible_toks))
            pure_tok_indices: set[int] = set()
            n_pure_toks = 0
            for tok, idxs in eligible_toks:
                ys = [labels[i] for i in idxs]
                # Bonferroni-corrected binomial upper bound for deterministic minority tokens
                if all(y == minority for y in ys) and (min_rate ** len(idxs)) * n_tests < 0.05:
                    n_pure_toks += 1
                    pure_tok_indices.update(idxs)
            if n_pure_toks > 0:
                findings.append(
                    LabelAuditFinding(
                        check="token_determinism",
                        field=key,
                        status="flag",
                        severity="warning",
                        n_checked=len(eligible_toks),
                        n_flagged=n_pure_toks,
                        detail=(
                            f"{n_pure_toks} token(s) in '{key}' (support >= "
                            f"{min_token_support}) deterministically imply class "
                            f"{minority} across {len(pure_tok_indices)}/{n} samples "
                            f"(Bonferroni-adjusted p < 0.05 across {n_tests} tokens; "
                            f"base rate {min_rate:.3f})."
                        ),
                    )
                )

    # 4. Sequence-length shortcut check (catches full-visit LOS leakage & censoring)
    if mode in ("binary", "multiclass", "regression"):
        try:
            y_num = np.asarray(labels, dtype=float)
            valid_y = bool(np.all(np.isfinite(y_num)) and len(np.unique(y_num)) >= 2)
        except (TypeError, ValueError):
            valid_y = False
        if valid_y:
            for key in input_keys:
                lens = []
                ok = True
                for s in samples:
                    seq_len = _sequence_length(s.get(key))
                    if seq_len is None:
                        ok = False
                        break
                    lens.append(seq_len)
                if not ok or len(set(lens)) < 2:
                    continue
                lens_arr = np.asarray(lens, dtype=float)
                rho = float(spearmanr(lens_arr, y_num).statistic)
                auc = None
                if mode == "binary" and set(labels) == {0, 1}:
                    raw_auc = float(roc_auc_score(y_num, lens_arr))
                    auc = max(raw_auc, 1.0 - raw_auc)
                flagged_rho = math.isfinite(rho) and abs(rho) >= length_corr_threshold
                flagged_auc = auc is not None and auc >= length_auc_threshold
                if flagged_rho or flagged_auc:
                    extra = f", length AUROC={auc:.3f}" if auc is not None else ""
                    findings.append(
                        LabelAuditFinding(
                            check="length_shortcut",
                            field=key,
                            status="flag",
                            severity="warning",
                            n_checked=n,
                            n_flagged=n,
                            detail=(
                                f"Sequence length of '{key}' strongly tracks "
                                f"'{label_key}' (Spearman rho={rho:+.3f}{extra})."
                            ),
                        )
                    )

    return findings


def audit_task_labels(
    dataset: Any,
    task: Any,
    *,
    expected_fn: LabelOracle | None = None,
    expected_classes: Sequence[Any] | None = None,
    min_class_count: int = 2,
    prevalence_bounds: tuple[float, float] | None = None,
    min_token_support: int = 3,
    length_corr_threshold: float = 0.5,
) -> LabelAuditReport:
    """Run all label-audit checks on one PyHealth ``(dataset, task)`` pair.

    Iterates raw patient records from ``dataset`` without writing any patient
    identifiers or raw clinical values into the returned report.

    Examples:
        >>> report = audit_task_labels(dataset, task)  # doctest: +SKIP
        >>> report.passed  # doctest: +SKIP
        True
    """
    label_key, label_mode = _infer_label_key_and_mode(task)
    input_keys = list(getattr(task, "input_schema", {}).keys())
    task_name = getattr(task, "task_name", type(task).__name__)
    dataset_name = getattr(dataset, "dataset_name", type(dataset).__name__)

    raw_pids = list(dataset.unique_patient_ids)
    null_pids = sum(1 for pid in raw_pids if pid is None)
    valid_pids = [pid for pid in raw_pids if pid is not None]

    # Mirror BaseDataset.set_task / leakage.check_task by applying task.pre_filter
    # to dataset.global_event_df when available.
    if hasattr(dataset, "global_event_df") and hasattr(task, "pre_filter"):
        import polars as pl

        filtered_events = task.pre_filter(dataset.global_event_df)
        filtered_df = (
            filtered_events.filter(pl.col("patient_id").is_not_null())
            .collect(engine="streaming")
        )
        by_pid = filtered_df.partition_by("patient_id", as_dict=True)
        patients = [
            Patient(pid, by_pid[(pid,)])
            for pid in valid_pids
            if (pid,) in by_pid
        ]
    else:
        patients = [dataset.get_patient(pid) for pid in valid_pids]
    samples: list[dict[str, Any]] = []
    sample_patients: set[Any] = set()
    for patient in patients:
        emitted = task(patient)
        if emitted:
            sample_patients.add(patient.patient_id)
            samples.extend(emitted)

    findings: list[LabelAuditFinding] = []
    notes: list[str] = []

    if null_pids > 0:
        findings.append(
            LabelAuditFinding(
                check="null_patient_ids",
                field="patient_id",
                status="flag",
                severity="warning",
                n_checked=len(raw_pids),
                n_flagged=null_pids,
                detail=(
                    f"{null_pids}/{len(raw_pids)} unique patient_id entries "
                    "in dataset are None and were skipped."
                ),
            )
        )

    prevalence, prev_findings = check_prevalence(
        samples,
        label_key,
        mode=label_mode,
        expected_classes=expected_classes,
        min_class_count=min_class_count,
        prevalence_bounds=prevalence_bounds,
    )
    findings.extend(prev_findings)

    if expected_fn is not None:
        findings.append(
            check_label_direction(
                patients,
                task,
                expected_fn,
                label_key=label_key,
                mode=label_mode,
            )
        )
    else:
        notes.append("No source-record label_direction oracle supplied.")

    findings.extend(
        check_input_fixed_labels(
            samples,
            input_keys,
            label_key,
            mode=label_mode,
            min_token_support=min_token_support,
            length_corr_threshold=length_corr_threshold,
        )
    )

    return LabelAuditReport(
        task_name=task_name,
        dataset_name=dataset_name,
        label_key=label_key,
        label_mode=label_mode,
        n_samples=len(samples),
        n_patients=len(sample_patients),
        prevalence=prevalence,
        findings=findings,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Declarative clinical-definition oracles for bundled PyHealth demo tasks
# ---------------------------------------------------------------------------


def _mimic_next_visit_mortality_oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
    admissions = patient.get_events(event_type="admissions")
    hadm = sample.get("hadm_id") or sample.get("visit_id")
    for i in range(len(admissions) - 1):
        if admissions[i].hadm_id == hadm:
            flag = getattr(admissions[i + 1], "hospital_expire_flag", None)
            if flag in (0, 1, "0", "1"):
                return int(flag)
            return None
    return None


def _mimic_readmission_oracle(window_days: int = 15) -> LabelOracle:
    """Return an oracle for consecutive-admission readmission within ``window_days``.

    Compares consecutive raw ``admissions`` events directly, matching the
    default ``ReadmissionPredictionMIMIC3`` and ``ReadmissionPredictionMIMIC4``
    configurations without custom ``min_gap`` stay grouping.
    """

    def _oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
        admissions = patient.get_events(event_type="admissions")
        vid = sample.get("visit_id")
        for i in range(len(admissions) - 1):
            if admissions[i].hadm_id == vid:
                disch = admissions[i].dischtime
                try:
                    dt = datetime.strptime(disch, "%Y-%m-%d %H:%M:%S")
                except ValueError:
                    dt = datetime.strptime(disch, "%Y-%m-%d")
                gap = (admissions[i + 1].timestamp - dt).total_seconds()
                if gap < 0:
                    return None
                return int(gap < window_days * 86400)
        return None

    return _oracle


def _independent_los_bucket(days: int) -> int:
    """Independent 10-class LOS bucketing (0: <1d, 1..7: days 1..7, 8: 8..14d, 9: >14d)."""
    if days < 1:
        return 0
    if days <= 7:
        return days
    if days <= 14:
        return 8
    return 9


def _independent_eicu_stay_order(stay: Any) -> tuple[int, int, int]:
    """Independent eICU chronological stay sort key (year, hospital stay, unit visit)."""
    out: list[int] = []
    for attr in ("hospitaldischargeyear", "patienthealthsystemstayid", "unitvisitnumber"):
        val = getattr(stay, attr, None)
        try:
            out.append(int(float(val)) if val is not None else 0)
        except (ValueError, TypeError, OverflowError):
            out.append(0)
    return (out[0], out[1], out[2])


def _mimic_los_oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
    admissions = patient.get_events(event_type="admissions")
    vid = sample.get("visit_id")
    for adm in admissions:
        if adm.hadm_id == vid:
            dt = datetime.strptime(adm.dischtime, "%Y-%m-%d %H:%M:%S")
            days = (dt - adm.timestamp).days
            if days < 0:
                return None
            return _independent_los_bucket(days)
    return None


def _mimic4_ihm_oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
    admissions = patient.get_events(event_type="admissions")
    vid = sample.get("admission_id") or sample.get("visit_id") or sample.get("hadm_id")
    for adm in admissions:
        if adm.hadm_id == vid:
            flag = getattr(adm, "hospital_expire_flag", None)
            if flag in (0, 1, "0", "1"):
                return int(flag)
            return None
    return None


def _eicu_next_hospital_mortality_oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
    """Checks documented definition: death in the NEXT hospital visit.

    Returns ``None`` when consecutive ICU stays belong to the SAME hospital
    stay (``patienthealthsystemstayid`` identical) or when
    ``hospitaldischargestatus`` is neither ``"Alive"`` nor ``"Expired"``.
    """
    stays = sorted(
        patient.get_events(event_type="patient"), key=_independent_eicu_stay_order
    )
    vid = str(sample.get("visit_id", ""))
    for i in range(len(stays) - 1):
        if str(getattr(stays[i], "patientunitstayid", "")) == vid:
            curr_hosp = getattr(stays[i], "patienthealthsystemstayid", None)
            next_hosp = getattr(stays[i + 1], "patienthealthsystemstayid", None)
            if curr_hosp is not None and curr_hosp == next_hosp:
                return None
            status = getattr(stays[i + 1], "hospitaldischargestatus", None)
            if status not in ("Alive", "Expired"):
                return None
            return int(status == "Expired")
    return None


def _eicu_los_oracle(patient: Patient, sample: Mapping[str, Any]) -> int | None:
    vid = str(sample.get("visit_id", ""))
    for stay in patient.get_events(event_type="patient"):
        if str(getattr(stay, "patientunitstayid", "")) == vid:
            off = getattr(stay, "unitdischargeoffset", None)
            if off is None:
                return None
            mins = int(off)
            if mins < 0:
                return None
            return _independent_los_bucket(mins // (60 * 24))
    return None


def run_demo_label_audits(
    resources_dir: str | Path,
    *,
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run the RQ4 label-audit suite across PyHealth's bundled demo datasets.

    Audits ``mimic3demo``, ``mimic4demo``, ``eicudemo`` and ``support2`` using
    only open test-resource data and returns an aggregate-only dictionary
    suitable for writing to ``leaderboard/research/rq4/label_audit/result.json``.
    ``n_tasks_passed`` counts tasks with no error-level findings (tasks with
    warning-level issues only still have ``passed=True``), ``n_tasks_clean``
    counts tasks with zero flagged findings (no warning- or error-level
    findings; passing checks still record ``status="pass"`` entries), and
    ``n_tasks_flagged`` counts tasks with at least one flagged finding. Raises
    ``FileNotFoundError`` if none of the bundled demo dataset directories exist
    under ``resources_dir``.

    Examples:
        >>> report = run_demo_label_audits("test-resources/core")  # doctest: +SKIP
        >>> report["bounty"]  # doctest: +SKIP
        'BTY-102'
    """
    from ..datasets import (
        MIMIC3Dataset,
        MIMIC4EHRDataset,
        Support2Dataset,
        eICUDataset,
    )
    from ..tasks import (
        DrugRecommendationEICU,
        InHospitalMortalityMIMIC4,
        LengthOfStayPredictioneICU,
        LengthOfStayPredictionMIMIC3,
        LengthOfStayPredictionMIMIC4,
        MortalityPredictionEICU,
        MortalityPredictionEICU2,
        MortalityPredictionMIMIC3,
        MortalityPredictionMIMIC4,
        NextVisitDiagnosisPredictionMIMIC3,
        NextVisitDiagnosisPredictionMIMIC4,
        ReadmissionPredictionEICU,
        ReadmissionPredictionMIMIC3,
        ReadmissionPredictionMIMIC4,
        SurvivalTimeToEventSupport2,
    )

    res = Path(resources_dir)
    tmp_ctx = tempfile.TemporaryDirectory(prefix="pyhealth_label_audit_") if cache_dir is None else None
    croot = Path(cache_dir) if cache_dir is not None else Path(tmp_ctx.name)  # type: ignore[union-attr]

    try:
        reports: list[LabelAuditReport] = []

        # 1. MIMIC-III demo
        if (res / "mimic3demo").is_dir():
            m3 = MIMIC3Dataset(
                root=str(res / "mimic3demo"),
                tables=["diagnoses_icd", "procedures_icd", "prescriptions"],
                cache_dir=str(croot / "mimic3demo"),
            )
            reports.append(
                audit_task_labels(
                    m3,
                    MortalityPredictionMIMIC3(),
                    expected_fn=_mimic_next_visit_mortality_oracle,
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    m3,
                    ReadmissionPredictionMIMIC3(),
                    expected_fn=_mimic_readmission_oracle(15),
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    m3,
                    LengthOfStayPredictionMIMIC3(),
                    expected_fn=_mimic_los_oracle,
                    expected_classes=tuple(range(10)),
                )
            )
            reports.append(
                audit_task_labels(m3, NextVisitDiagnosisPredictionMIMIC3())
            )

        # 2. MIMIC-IV demo
        if (res / "mimic4demo").is_dir():
            m4 = MIMIC4EHRDataset(
                root=str(res / "mimic4demo"),
                tables=["diagnoses_icd", "procedures_icd", "prescriptions", "labevents"],
                cache_dir=str(croot / "mimic4demo"),
            )
            reports.append(
                audit_task_labels(
                    m4,
                    MortalityPredictionMIMIC4(),
                    expected_fn=_mimic_next_visit_mortality_oracle,
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    m4,
                    ReadmissionPredictionMIMIC4(),
                    expected_fn=_mimic_readmission_oracle(15),
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    m4,
                    LengthOfStayPredictionMIMIC4(),
                    expected_fn=_mimic_los_oracle,
                    expected_classes=tuple(range(10)),
                )
            )
            reports.append(
                audit_task_labels(
                    m4,
                    InHospitalMortalityMIMIC4(),
                    expected_fn=_mimic4_ihm_oracle,
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(m4, NextVisitDiagnosisPredictionMIMIC4())
            )

        # 3. eICU demo
        if (res / "eicudemo").is_dir():
            eicu = eICUDataset(
                root=str(res / "eicudemo"),
                tables=["diagnosis", "medication", "treatment", "physicalexam", "admissiondx"],
                cache_dir=str(croot / "eicudemo"),
            )
            reports.append(
                audit_task_labels(
                    eicu,
                    MortalityPredictionEICU(),
                    expected_fn=_eicu_next_hospital_mortality_oracle,
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    eicu,
                    MortalityPredictionEICU2(),
                    expected_fn=_eicu_next_hospital_mortality_oracle,
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    eicu,
                    ReadmissionPredictionEICU(),
                    expected_classes=(0, 1),
                )
            )
            reports.append(
                audit_task_labels(
                    eicu,
                    LengthOfStayPredictioneICU(),
                    expected_fn=_eicu_los_oracle,
                    expected_classes=tuple(range(10)),
                )
            )
            reports.append(
                audit_task_labels(eicu, DrugRecommendationEICU())
            )

        # 4. SUPPORT2 demo
        if (res / "support2").is_dir():
            sup = Support2Dataset(
                root=str(res / "support2"),
                tables=["support2"],
                cache_dir=str(croot / "support2"),
            )
            reports.append(
                audit_task_labels(sup, SurvivalTimeToEventSupport2())
            )

        if not reports:
            raise FileNotFoundError(
                f"No bundled demo dataset directories (mimic3demo, mimic4demo, "
                f"eicudemo, support2) found under {res}."
            )

        n_passed = sum(1 for r in reports if r.passed)
        n_flagged_tasks = sum(1 for r in reports if r.flagged)
        n_clean_tasks = len(reports) - n_flagged_tasks
        return {
            "protocol": "rq4_label_audit",
            "bounty": "BTY-102",
            "n_tasks_audited": len(reports),
            "n_tasks_passed": n_passed,
            "n_tasks_clean": n_clean_tasks,
            "n_tasks_flagged": n_flagged_tasks,
            "tasks": [r.to_dict() for r in reports],
        }
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
