"""Validate private worker summaries against this invocation's point scores."""

import math
import re
import statistics

import paired as p

m = p.m
D = ("kidney", "mortality")
SIDES = ("source", "target", "degradation")
DOMAINS = (m.DOMAINS, m.DOMAINS[::-1])
SCOPES = {
    "demo": "Public MIMIC-IV Demo 2.2 and eICU-CRD Demo 2.0.1",
    "full": "Full MIMIC-IV and eICU-CRD inputs supplied by the launcher",
}
REASONS = {
    "los": r"(source|target)_no_valid_hours",
    "aki": r"(42|1337|2024)_(source|target)_(empty|no_positive|no_negative)",
    "sepsis": r"(42|1337|2024) (source|target) (empty holdout|no positive hours|no negative hours)",
    "stay": r"(42|1337|2024)/(source|target)_test: (empty evaluation|single class|no positive cases)",
}


def number(x):
    assert type(x) in (int, float) and math.isfinite(x)
    return x


def reason(task, key):
    parts = key.split(" | ")
    assert 1 <= len(parts) <= 6 and len(set(parts)) == len(parts)
    assert all(re.fullmatch(REASONS["stay" if task in D else task], k) for k in parts)


def unpack(task, side, mode, points):
    if task in D:
        label = "public demos" if mode == "demo" else "full data"
        assert side["scope"] == label + ", conditional on fixed fits"
        assert points["scope"].startswith(
            "public demos only" if mode == "demo" else "full data"
        )
        assert side["task"] == task and side["D206_exact"] is None
        assert set(side) == {"scope", "task", "D206_exact", "results"}
    else:
        assert side["bootstrap_seed"] == 915
        assert side["draws" if task == "sepsis" else "replicates"] == 2000
        assert side["split_seeds" if task == "sepsis" else "fit_seeds"] == list(m.SEEDS)
        if task == "los":
            assert side["scope"] == SCOPES[mode] and side["units"] == "hours"
            assert side["task"] == points["task"] == "YAIBLengthOfStayTransfer"
            assert points["provenance"]["mode"] == mode
            audit = side["audit"]
            assert (
                audit["verified_hourly_points"] == 24
                and audit["max_native_point_delta_hours"] == 0
            )
            assert all(
                audit[k] is True
                for k in (
                    "temporary_cache_removed",
                    "all_cell_supports_matched",
                    "frozen_state_checked",
                    "replicated_denominators_equal",
                    "numpy_linear_quantiles_checked",
                )
            )
            assert 0 <= number(audit["max_point_delta_grouped_hours"]) <= 1e-10
            assert 0 <= number(audit["max_draw_delta_explicit_hours"]) < 1e-9
        else:
            assert side["mode"] == points["mode"] == mode
            if task == "aki":
                assert (
                    side["task"] == "aki"
                    and 0 <= number(side["native_max_delta"]) < 1e-10
                )
                assert side["matched_metrics"] == sum(
                    x is not None for r in points["rows"] for x in r["metrics"].values()
                )
            else:
                assert (
                    side["task"] == "YAIBSepsis"
                    and side["head"] == points["head"] == p.HEAD
                )
                assert (
                    side["weighted_unit_checks"] == 48
                    and side["minimum_valid_fraction"] == 0.95
                )
                assert side["exact_E195_pairs"] is None
    if task in ("aki", "los"):
        for x in side["rows" if task == "aki" else "results"]:
            yield x["source_domain"], x["target_domain"], x["metric"], x
    else:
        data = side["by_source" if task == "sepsis" else "results"]

        def label_for(s, t):
            return s if task == "sepsis" else f"{s} to {t}"

        assert set(data) == {label_for(s, t) for s, t in DOMAINS}
        for s, t in DOMAINS:
            scores = data[label_for(s, t)]
            assert set(scores) == set(m.REG if task == "kidney" else p.NAMES)
            for key, row in scores.items():
                yield s, t, p.NAMES.get(key, key), row


def validate(task, side, mode, points):
    table = {
        (r["source"], r["target"], r["seed"], r["split"]): r["metrics"]
        for r in p.rows_for(task, points)
    }
    assert len(table) == 12
    expected = {(s, t, k) for s, t in DOMAINS for k in m.TASKS[task]}
    rows = []
    for s, t, k, x in unpack(task, side, mode, points):
        expected.remove((s, t, k))
        pairs = [[table[s, t, seed, role][k] for role in m.SPLITS] for seed in m.SEEDS]
        support = [
            seed for seed, v in zip(m.SEEDS, pairs, strict=True) if None not in v
        ]
        complete = len(support) == 3
        for key in ("attempted", "valid", "invalid"):
            assert type(x[key]) is int
        n = x["valid"]
        assert 0 <= n <= 2000 and x["attempted"] == n + x["invalid"] == 2000
        counter = x[
            "invalid_patterns"
            if task in D
            else "first_invalid"
            if task == "aki"
            else "invalid_reasons"
        ]
        assert isinstance(counter, dict) and all(
            type(v) is int and v > 0 for v in counter.values()
        )
        assert sum(counter.values()) == 2000 - n
        for pattern in counter:
            reason(task, pattern)
        if not complete:
            assert n == 0
        allowed = complete and n >= 1900
        status = (
            "original incomplete"
            if not complete
            else "reported"
            if allowed
            else "below 95%"
        )
        if task in D:
            assert x["status"] == status and (x["original_failure"] is None) == complete
            if not complete:
                reason(task, x["original_failure"])
        else:
            if task == "los":
                assert complete and x["valid_fraction"] == n / 2000
                why = x["interval_suppression_reason"]
            else:
                why = x["suppression"]
            if not complete:
                reason(task, why)
            else:
                low = {
                    "los": "valid_fraction_below_0.95",
                    "aki": "below_95_percent_valid",
                    "sepsis": "fewer than 95% valid draws",
                }
                assert why == (None if allowed else low[task])
        clean = {
            "source_domain": s,
            "target_domain": t,
            "metric": k,
            "paired_seeds": support,
            "attempted": 2000,
            "valid": n,
            "invalid": 2000 - n,
            "status": status,
            "invalid_patterns": counter,
        }
        if complete:
            a, b = map(statistics.fmean, zip(*pairs, strict=True))
            means = (a, b, a - b if k in ("auroc", "auprc") else b - a)
        else:
            means = (None,) * 3
        for column, target in zip(SIDES, means, strict=True):
            obj = x[column]
            left = "mean" if task in D else "estimate"
            right = (
                "interval"
                if task in D
                else "ci95_percentile"
                if task == "los"
                else "ci95"
            )
            assert set(obj) == {left, right}
            value, limits = obj[left], obj[right]
            if complete:
                assert abs(number(value) - target) <= 2.1e-10
            else:
                assert value is None
            if allowed:
                assert type(limits) is list and len(limits) == 2
                lo, hi = map(number, limits)
                assert lo <= hi
                if column != "degradation":
                    assert lo >= -1e-12
                if k in m.CLS:
                    assert lo >= -1 - 1e-12 and hi <= 1 + 1e-12
            else:
                assert limits is None
            clean[column] = {"mean": value, "ci95": limits}
        rows.append(clean)
    assert not expected
    return {
        "task": task,
        "mode": mode,
        "commit": p.HEAD,
        "bootstrap_seed": 915,
        "replicates": 2000,
        "minimum_valid": 1900,
        "condition": "fixed fits",
        "rows": rows,
    }
