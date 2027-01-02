"""Disposable synthetic task substitute for testing the parent process only."""

import json
import os
import random
from pathlib import Path

import paired as p

task = Path(__file__).parent.name
assert task in p.m.TASKS and __name__ == "__main__"
root = Path(__file__).parents[2]
assert (root / "synthetic-only").is_file()
assert os.environ["RQ3_MODE"] == "demo" and not os.environ["CUDA_VISIBLE_DEVICES"]
assert Path.cwd() == Path(os.environ["TMPDIR"])
case = (root / "case").read_text()
dest = Path(os.environ["RQ3_OUT"])
stage = Path(os.environ["RQ3_STAGE"])
assert dest == stage / (task + ".json")
enabled = "RQ3_INTERVALS" in os.environ
assert enabled == (case != "point")
if enabled:
    path = Path(os.environ["RQ3_INTERVALS"])
    assert (
        path == stage / (task + ".intervals.json")
        and path.is_absolute()
        and not path.exists()
    )
log = root / "log"
(log / task).touch(exist_ok=False)
rng = random.Random(22)
names = p.m.TASKS[task]
reverse = {v: k for k, v in p.NAMES.items()}
directions = (p.m.DOMAINS, p.m.DOMAINS[::-1])
fits = []
rows = []
pairs = []
frozen = []
calls = [0, 0]


def fake_fit():
    calls[0] += 1
    return rng.random()


def fake_predict(phase, model):
    calls[1] += 1
    return tuple((q, q % 2, (model + q + phase) / 10) for q in range(4))


for s, t in directions:
    for seed in p.m.SEEDS:
        model = fake_fit()
        fit = {"source": s, "target": t, "seed": seed, "fit_id": f"{task}-{s}-{seed}"}
        fits.append(fit)
        record = dict(fit, state_verified=True, checks={"fixed": True})
        for j, role in enumerate(p.m.SPLITS):
            frozen.append((stage.name, fake_predict(j, model)))
            scores = {k: 0.25 + 0.125 * j + 0.03125 * i for i, k in enumerate(names)}
            if task == "mortality" and s == "mimic4" and seed == 2024 and j == 0:
                scores["auroc"] = scores["auprc"] = None
            rows.append(
                dict(
                    fit,
                    task=task,
                    split=role,
                    metrics=scores,
                    reasons={},
                    steps=4,
                    prefix_logit_max_delta=0,
                    metric_max_delta=0,
                )
            )
            if task == "los":
                record[role] = {
                    "valid_hours": 4,
                    "metrics_hours": {"hour_" + k: v for k, v in scores.items()},
                }
            elif task == "kidney":
                record[role] = scores
            else:
                raw = {reverse[k]: v for k, v in scores.items()}
                record[role] = {
                    "scores": raw,
                    "metrics": raw,
                    "valid_hours": 4,
                    "undefined": {
                        k: "single class" for k, v in raw.items() if v is None
                    },
                }
        pairs.append(record)
points = {"scope": "public demos only", "runs": pairs}
if task == "los":
    points.update(task="YAIBLengthOfStayTransfer", provenance={"mode": "demo"})
elif task == "sepsis":
    points = {"pairs": pairs, "mode": "demo", "head": p.HEAD}
elif task == "aki":
    points = {
        "fits": fits,
        "rows": rows,
        "mode": "demo",
        "checks": dict.fromkeys(
            ["fit_membership", "patient_split", "frozen_pair", "single_class_controls"],
            True,
        ),
    }
payload = json.dumps(points, sort_keys=True)
snapshot = tuple(frozen)
before = rng.getstate()
if enabled:
    if task == "mortality":
        if case == "raise":
            raise ValueError("PRIVATE-CANARY")
        if case == "preload":
            (stage / "kidney.intervals.json").touch()
        if case == "stale":
            frozen[0] = ("old", frozen[0][1])
    assert all(owner == stage.name for owner, _ in frozen)
    isolated = random.Random(916 if case == "alternate" else 915)
    summaries = []
    grouped = {}
    for s, t in directions:
        group = {}
        for i, k in enumerate(names):
            missing = task == "mortality" and s == "mimic4" and i < 2
            a = 0.25 + i * 0.03125
            b = a + 0.125
            point = (a, b, a - b if k in ("auroc", "auprc") else b - a)
            n = 0 if missing else 1899 if i == 0 else 1900 if i == 1 else 2000
            draws = [(a, b, point[2] + 0.01 * isolated.random()) for _ in range(n)]
            if task in ("kidney", "mortality"):
                import rq3_intervals as ci

                pattern = "42/source_test: empty evaluation"
                if missing:
                    pattern = "2024/source_test: " + (
                        "single class" if i == 0 else "no positive cases"
                    )
                row = ci.summarize(
                    pattern if missing else point, draws + [pattern] * (2000 - n)
                )
            elif task == "los":
                import cluster_los as ci

                row = ci.summarize(
                    point, draws, {"source_no_valid_hours": 2000 - n}, 2000
                )
            elif task == "aki":
                import cluster_aki as ci

                row = ci.summarize(
                    (point, None),
                    draws,
                    {"42_source_empty": 2000 - n} if n < 2000 else {},
                )
            else:
                import sepsis_intervals as ci

                row = ci.summarize(
                    (point, None),
                    draws,
                    {"42 source empty holdout": 2000 - n} if n < 2000 else {},
                    2000,
                )
            assert Path(ci.__file__).resolve().parent == Path(__file__).resolve().parent
            summaries.append(dict(row, source_domain=s, target_domain=t, metric=k))
            group[reverse.get(k, k)] = row
        grouped[s if task == "sepsis" else f"{s} to {t}"] = group
    # These null compatibility fields are required by the bundled validator.
    # No historical scores or checkpoints are loaded.
    meta = {
        "bootstrap_seed": 915,
        "replicates": 2000,
        "fit_seeds": list(p.m.SEEDS),
        "private": "PRIVATE-CANARY",
    }
    if task in ("kidney", "mortality"):
        side = {
            "task": task,
            "scope": "public demos, conditional on fixed fits",
            "D206_exact": None,
            "results": grouped,
        }
    if task == "los":
        import los_intervals

        side = dict(
            meta,
            task=points["task"],
            units="hours",
            scope=los_intervals.SCOPES["demo"],
            results=summaries,
            audit={
                "verified_hourly_points": 24,
                "max_native_point_delta_hours": 0,
                "all_cell_supports_matched": True,
                "frozen_state_checked": True,
                "replicated_denominators_equal": True,
                "numpy_linear_quantiles_checked": True,
                "temporary_cache_removed": True,
                "max_point_delta_grouped_hours": 0,
                "max_draw_delta_explicit_hours": 0,
            },
        )
    if task == "aki":
        side = dict(
            meta,
            task=task,
            mode="demo",
            matched_metrics=48,
            native_max_delta=0,
            rows=summaries,
        )
    if task == "sepsis":
        side = dict(
            meta,
            task="YAIBSepsis",
            mode="demo",
            head=p.HEAD,
            draws=2000,
            split_seeds=list(p.m.SEEDS),
            weighted_unit_checks=48,
            minimum_valid_fraction=0.95,
            exact_E195_pairs=None,
            by_source=grouped,
        )
    if task == "mortality":
        first = grouped["mimic4 to eicu"]
        row = first["ECE"]
        if case == "omit":
            del first["brier"]
        if case == "drift":
            row["source"]["mean"] += 0.1
        if case == "sign":
            row["degradation"]["mean"] *= -1
        if case == "gate":
            first["roc_auc"]["source"]["interval"] = [0, 1]
        if case == "count":
            row["valid"] = 1999
        if case == "reason":
            first["roc_auc"]["invalid_patterns"] = {"PRIVATE-CANARY": 2000}
        if case == "serialize":
            side["results"] = float("nan")
        if case == "link":
            path.symlink_to(dest)
        if case == "duplicate":
            path.write_text('{"a":1,"a":2}')
    if task == "kidney" and case == "swap":
        (stage / "mortality.intervals.json").write_text("{}")
    if task == "aki" and case == "threshold":
        summaries[0]["source"]["ci95"] = [0.0, 1.0]
    if task == "los" and case == "badmode":
        side["scope"] = "wrong"
    if task == "sepsis" and case == "last":
        side["head"] = "wrong"
    if not (task == "mortality" and case in ("link", "duplicate", "missing")):
        path.write_text(json.dumps(side, allow_nan=False))
    if task == "mortality" and case == "partial":
        raise ValueError
assert snapshot == tuple(frozen) and before == rng.getstate() and calls == [6, 12]
assert payload == json.dumps(points, sort_keys=True)
with dest.open("x") as stream:
    stream.write(payload)
(log / (task + ".points")).write_text(payload)
