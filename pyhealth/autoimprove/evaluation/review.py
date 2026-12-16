"""Clinician review flags and approval decisions for a run."""

from __future__ import annotations

import math
import time
from typing import Any

from pyhealth.tasks.task_card import DIRECTIONS

from .records import Trial


def _direction(code: str | None) -> str:
    if code is None:
        return "-"
    words = {
        "+": "higher → more risk",
        "-": "higher → less risk",
        "u": "U-shaped",
        "": "none",
        "flat": "flat",
    }
    return words.get(code, DIRECTIONS.get(code, str(code)))


def flags_for(
    card,
    explanation,
    test,
    suspicious=(),
    features=(),
    fold_events=None,
    min_events=10,
    signal=None,
) -> list[dict[str, str]]:
    """Items for clinician review, from the task card, explanation and test.

    Engineered features are also flagged when they have no clinical
    rationale (proposed by random search) or were ``suspicious``: alone they
    predicted the outcome almost perfectly, which usually means leakage.
    ``features`` are the selection's engineered specs; those without a
    rationale are flagged whether or not ``explanation`` is given.
    ``signal`` is the comparison with chance
    (:func:`~pyhealth.autoimprove.evaluation.selection.signal_check`); a run whose
    baseline or selection does not beat chance gets a ``no_signal`` flag.

    Examples:
        >>> [f["id"] for f in flags_for(None, None, None)]
        ['no_task_card']
        >>> spec = {"name": "count_90d__visits", "rationale": "none: random"}
        >>> [f["id"] for f in flags_for(None, None, None, features=[spec])]
        ['no_task_card', 'no_rationale:count_90d__visits']
        >>> [f["id"] for f in flags_for(None, None, None, fold_events=[7, 6, 7])]
        ['no_task_card', 'few_events']
        >>> weak = {"no_signal": True, "detail": "The baseline is not above chance."}
        >>> [f["id"] for f in flags_for(None, None, None, signal=weak)]
        ['no_signal', 'no_task_card']
    """
    out = []
    if signal and signal.get("no_signal"):
        out.append({"id": "no_signal", "kind": "signal", "detail": signal["detail"]})
    if card is None:
        out.append({
            "id": "no_task_card",
            "kind": "task",
            "detail": (
                "No task card: the cohort, outcome and features have "
                "no recorded clinical rationale."
            ),
        })
    if fold_events and min(fold_events) < min_events:
        out.append({
            "id": "few_events",
            "kind": "data",
            "detail": (
                f"The cross-validation folds have "
                f"{', '.join(map(str, fold_events))} positive "
                f"samples (fewer than {min_events} per fold), so one "
                "lucky fold can carry a trial's whole gain. Fewer "
                "folds do not fix this; treat the search's gains as "
                "unconfirmed and confirm them on more events."
            ),
        })
    for f in (explanation or {}).get("features", []):
        if f["check"] == "opposite":
            out.append({
                "id": f"direction:{f['name']}",
                "kind": "direction",
                "detail": (
                    f"{f['name']}: learned {_direction(f['learned'])}, "
                    f"expected {_direction(f['expected'])}. Possible causes: "
                    "a wrong expectation, confounding by indication, overlap "
                    "with a related feature (e.g. the lowest and highest "
                    "value of one measure), a coding artifact, a data error "
                    "or leakage."
                ),
            })
        elif f.get("engineered") and str(f.get("rationale", "")).startswith("none"):
            out.append({
                "id": f"no_rationale:{f['name']}",
                "kind": "rationale",
                "detail": (
                    f"{f['name']} was proposed without a clinical "
                    "rationale (random search); keep it only if a "
                    "clinician can justify it."
                ),
            })
        elif card is not None and not f["in_card"]:
            out.append({
                "id": f"no_rationale:{f['name']}",
                "kind": "rationale",
                "detail": (
                    f"{f['name']} is a top feature with no entry in "
                    "the task card's dictionary."
                ),
            })
    # The selection's engineered features without a rationale are flagged
    # even when explain() has not run, so the review gate holds them back.
    seen = {f["id"] for f in out}
    for spec in features:
        flag_id = f"no_rationale:{spec['name']}"
        if str(spec.get("rationale", "")).startswith("none") and flag_id not in seen:
            seen.add(flag_id)
            out.append({
                "id": flag_id,
                "kind": "rationale",
                "detail": (
                    f"{spec['name']} was proposed without a clinical "
                    "rationale (random search); keep it only if a "
                    "clinician can justify it."
                ),
            })
    for name in suspicious:
        out.append({
            "id": f"suspicion:{name}",
            "kind": "leakage",
            "detail": (
                f"{name} alone predicts the outcome almost perfectly: "
                "check that it cannot see the outcome."
            ),
        })
    clinical = (test or {}).get("best", {}).get("clinical")
    if clinical:
        cal = clinical["calibration"]
        slope, oe = cal.get("calibration_slope"), cal.get("oe_ratio")
        known = [x for x in (slope, oe) if x is not None and math.isfinite(x)]
        if any(not 0.8 <= x <= 1.25 for x in known):
            def fmt(x) -> str:
                return f"{x:.2f}" if x is not None and math.isfinite(x) else "n/a"

            out.append({
                "id": "calibration",
                "kind": "calibration",
                "detail": (
                    f"Calibration slope {fmt(slope)}, observed / "
                    f"expected {fmt(oe)}: recalibrate before reading "
                    "predictions as risks."
                ),
            })
        for attribute, sub in clinical.get("subgroups", {}).items():
            gap = sub["max_gap"].get("roc_auc")
            if gap is not None and math.isfinite(gap) and gap >= 0.1:
                out.append({
                    "id": f"subgroup_gap:{attribute}",
                    "kind": "fairness",
                    "detail": (
                        f"ROC-AUC differs by {gap:.2f} between "
                        f"{attribute} groups."
                    ),
                })
    return out


def flags(state) -> list[dict[str, Any]]:
    """Items a clinician should decide on before the model is used.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.flags`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> [f["id"] for f in flags(improver.state)]  # doctest: +SKIP
    """
    review = state.store.read_json("review.json") or {}
    best = state.result().best
    suspicious = sorted({
        name for t in state.trials for name in t.suspicious
        if best is not None and name in {s["name"] for s in best.features}
    })
    return [
        {**flag, "review": review.get(flag["id"])}
        for flag in flags_for(
            state.task_card,
            state.store.read_json("explain.json"),
            state.store.read_json("test.json"),
            suspicious,
            features=best.features if best else (),
            fold_events=state._fold_events(),
            min_events=state.min_events_per_fold,
            signal=state.store.read_json("signal.json"),
        )
    ]


def held_back(state, best: Trial | None) -> set[str]:
    """Engineered features of the selection with an open review flag.

    Examples:
        >>> held_back(improver.state, improver.result().best)  # doctest: +SKIP
        {'count_90d__visits'}
    """
    if best is None or not best.features:
        return set()
    names = {s["name"] for s in best.features}
    held = set()
    for flag in flags(state):
        kind, _, name = flag["id"].partition(":")
        if (
            kind in ("direction", "no_rationale", "suspicion")
            and name in names
            and (flag.get("review") or {}).get("decision") != "approved"
        ):
            held.add(name)
    return held


def approve(
    state,
    flag_id: str,
    reviewer: str,
    note: str = "",
    decision: str = "approved",
) -> dict[str, Any]:
    """Records a clinician's decision on a flag in ``review.json``.

    Backs :meth:`~pyhealth.autoimprove.AutoImprover.approve`; see there.
    ``state`` is the run's :class:`RunState`.

    Examples:
        >>> approve(improver.state, "direction:spo2_min", "Dr. A", "known artifact")  # doctest: +SKIP
    """
    if not state.run_dir:
        raise ValueError("approve needs a run_dir to record the decision")
    if decision not in ("approved", "rejected"):
        raise ValueError("decision must be 'approved' or 'rejected'")
    known = {flag["id"] for flag in flags(state)}
    if flag_id not in known:
        raise ValueError(f"no flag {flag_id!r}; current flags: {sorted(known)}")
    review = state.store.read_json("review.json") or {}
    review[flag_id] = {
        "decision": decision,
        "reviewer": reviewer,
        "note": note,
        "date": time.strftime("%Y-%m-%d"),
    }
    state.store.write_json("review.json", review)
    return review[flag_id]
