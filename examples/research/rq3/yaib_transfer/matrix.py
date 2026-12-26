import itertools
import json
import math
import sys
import unittest

CLS = ("auroc", "auprc", "ece", "brier")
REG = ("mae", "rmse")

# Proposed configuration. Confirm against actual task definitions.
TASKS = {
    "mortality": CLS,
    "kidney": REG,
    "los": REG,
    "aki": CLS,
    "sepsis": CLS,
}

DOMAINS = ("mimic4", "eicu")
SEEDS = (42, 1337, 2024)
SPLITS = ("source_test", "target_test")
FIELDS = {
    "task",
    "source",
    "target",
    "seed",
    "split",
    "fit_id",
    "metrics",
    "reasons",
}

PAIRS = tuple(
    (task, source, target, seed)
    for task in TASKS
    for source, target in itertools.permutations(DOMAINS, 2)
    for seed in SEEDS
)


def validate_row(row):
    if not isinstance(row, dict) or set(row) != FIELDS:
        raise ValueError("Invalid row schema")

    task = row["task"]
    source = row["source"]
    target = row["target"]
    seed = row["seed"]
    split = row["split"]
    fit = row["fit_id"]

    if not isinstance(task, str) or task not in TASKS:
        raise ValueError("Unknown task")
    if source not in DOMAINS or target not in DOMAINS:
        raise ValueError("Unknown domain")
    if source == target:
        raise ValueError("Identical source and target")
    if type(seed) is not int or seed not in SEEDS:
        raise ValueError("Invalid seed")
    if split not in SPLITS:
        raise ValueError("Invalid split")
    if not isinstance(fit, str) or not fit.strip() or fit != fit.strip():
        raise ValueError("Invalid fit_id")

    metrics = row["metrics"]
    reasons = row["reasons"]

    if not isinstance(metrics, dict) or set(metrics) != set(TASKS[task]):
        raise ValueError("Missing or unexpected metric keys")
    if not isinstance(reasons, dict):
        raise TypeError("Invalid reasons object")

    missing = {k for k, v in metrics.items() if v is None}
    if set(reasons) != missing:
        raise ValueError("Reasons must match null metrics exactly")

    for k, value in metrics.items():
        if value is None:
            reason = reasons[k]
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("Empty missing reason")
            if reason.startswith("NOT_RUN:") and not reason[8:].strip():
                raise ValueError("Missing NOT_RUN explanation")
            continue

        if type(value) not in (int, float):
            raise ValueError("Metric must be numeric or null")
        try:
            finite = math.isfinite(value)
        except OverflowError:
            finite = False
        if not finite or value < 0:
            raise ValueError("Non-finite or negative metric")
        if k in CLS and value > 1:
            raise ValueError("Classification metric outside [0,1]")

    if TASKS[task] == REG:
        mae, rmse = metrics["mae"], metrics["rmse"]
        if (
            mae is not None
            and rmse is not None
            and rmse < mae
            and not math.isclose(rmse, mae, rel_tol=1e-12, abs_tol=1e-12)
        ):
            raise ValueError("RMSE below MAE")

    return (task, source, target, seed), split


def metric_state(row, metric):
    if row is None:
        return {"state": "ABSENT"}

    value = row["metrics"][metric]
    if value is not None:
        return {"state": "OK", "value": value}

    reason = row["reasons"][metric]
    state = "NOT_RUN" if reason.startswith("NOT_RUN:") else "UNMEASURABLE"
    return {"state": state, "reason": reason}


def audit(rows):
    if not isinstance(rows, list):
        raise TypeError("Expected a JSON array")

    table = {}
    owners = {}
    errors = []
    blocked = set()

    for index, row in enumerate(rows):
        try:
            pair, split = validate_row(row)
        except (ValueError, TypeError) as exc:
            errors.append(
                {
                    "row": index,
                    "error": str(exc),
                }
            )
            continue

        key = (pair, split)
        if key in table:
            errors.append(
                {
                    "row": index,
                    "pair": pair,
                    "split": split,
                    "error": "Duplicate row",
                }
            )
            blocked.add(pair)
        else:
            table[key] = row

        owners.setdefault(row["fit_id"], set()).add(pair)

    for fit, pairs in owners.items():
        if len(pairs) > 1:
            blocked.update(pairs)
            errors.append(
                {
                    "fit_id": fit,
                    "pairs": sorted(pairs),
                    "error": "fit_id reused across pairs",
                }
            )

    comparisons = []
    gaps = []
    complete_pairs = 0

    for pair in PAIRS:
        left = table.get((pair, "source_test"))
        right = table.get((pair, "target_test"))

        for split, row in zip(SPLITS, (left, right)):
            if row is None:
                blocked.add(pair)
                errors.append(
                    {
                        "pair": pair,
                        "split": split,
                        "error": "Missing row",
                    }
                )

        if left is not None and right is not None and left["fit_id"] != right["fit_id"]:
            blocked.add(pair)
            errors.append(
                {
                    "pair": pair,
                    "error": "Different fit_id within pair",
                }
            )

        pair_complete = pair not in blocked

        for metric in TASKS[pair[0]]:
            a = metric_state(left, metric)
            b = metric_state(right, metric)

            if pair in blocked or a["state"] != "OK" or b["state"] != "OK":
                pair_complete = False
                gaps.append(
                    {
                        "pair": pair,
                        "metric": metric,
                        "source_test": a,
                        "target_test": b,
                        "blocked": pair in blocked,
                    }
                )
                continue

            source_value = a["value"]
            target_value = b["value"]

            # Positive degradation always means worse target performance.
            if metric in ("auroc", "auprc"):
                degradation = source_value - target_value
            else:
                degradation = target_value - source_value

            comparisons.append(
                {
                    "pair": pair,
                    "fit_id": left["fit_id"],
                    "metric": metric,
                    "source_test": source_value,
                    "target_test": target_value,
                    "degradation": degradation,
                }
            )

        complete_pairs += int(pair_complete)

    expected = sum(len(TASKS[p[0]]) for p in PAIRS)

    if len(comparisons) + len(gaps) != expected:
        raise RuntimeError("Internal accounting failure")

    status = "REJECT" if errors else ("PARTIAL" if gaps else "COMPLETE")

    return {
        "status": status,
        "input_rows": len(rows),
        "expected_rows": 2 * len(PAIRS),
        "expected_pairs": len(PAIRS),
        "complete_pairs": complete_pairs,
        "expected_comparisons": expected,
        "auditable_comparisons": len(comparisons),
        "missing_or_blocked_comparisons": len(gaps),
        "errors": errors,
        "gaps": gaps,
        "comparisons": comparisons,
    }


def unique_json_object(items):
    obj = {}
    for key, value in items:
        if key in obj:
            raise ValueError("Duplicate JSON key: " + key)
        obj[key] = value
    return obj


def reject_constant(value):
    raise ValueError("Invalid JSON number: " + value)


def read_json(stream):
    return json.load(
        stream,
        object_pairs_hook=unique_json_object,
        parse_constant=reject_constant,
    )


def fixture():
    rows = []

    for index, (task, source, target, seed) in enumerate(PAIRS):
        for split in SPLITS:
            src = split == "source_test"

            if TASKS[task] == CLS:
                metrics = {
                    "auroc": 0.80 if src else 0.70,
                    "auprc": 0.60 if src else 0.50,
                    "ece": 0.05 if src else 0.08,
                    "brier": 0.10 if src else 0.14,
                }
            else:
                metrics = {
                    "mae": 1.0 if src else 1.2,
                    "rmse": 1.5 if src else 1.8,
                }

            rows.append(
                {
                    "task": task,
                    "source": source,
                    "target": target,
                    "seed": seed,
                    "split": split,
                    "fit_id": f"fit-{index:03d}",
                    "metrics": metrics,
                    "reasons": {},
                }
            )

    return rows


class MatrixTests(unittest.TestCase):
    def test_complete(self):
        result = audit(fixture())
        self.assertEqual(result["status"], "COMPLETE")
        self.assertEqual(result["input_rows"], 60)
        self.assertEqual(result["complete_pairs"], 30)
        self.assertEqual(result["auditable_comparisons"], 96)
        self.assertEqual(result["gaps"], [])

    def test_metric_direction(self):
        result = audit(fixture())
        values = {x["metric"]: x["degradation"] for x in result["comparisons"]}
        self.assertAlmostEqual(values["auroc"], 0.10)
        self.assertAlmostEqual(values["ece"], 0.03)
        self.assertAlmostEqual(values["mae"], 0.20)
        self.assertAlmostEqual(values["rmse"], 0.30)

    def test_partial_metric(self):
        rows = fixture()
        rows[1]["metrics"]["auroc"] = None
        rows[1]["reasons"]["auroc"] = "Single-class target"
        result = audit(rows)
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["complete_pairs"], 29)
        self.assertEqual(result["auditable_comparisons"], 95)
        self.assertEqual(len(result["gaps"]), 1)
        self.assertEqual(
            result["gaps"][0]["target_test"]["state"],
            "UNMEASURABLE",
        )

    def test_not_run(self):
        rows = fixture()
        row = rows[1]
        row["metrics"] = {k: None for k in CLS}
        row["reasons"] = {k: "NOT_RUN: evaluation unavailable" for k in CLS}
        result = audit(rows)
        self.assertEqual(result["status"], "PARTIAL")
        self.assertEqual(result["auditable_comparisons"], 92)
        self.assertEqual(len(result["gaps"]), 4)
        self.assertTrue(
            all(g["target_test"]["state"] == "NOT_RUN" for g in result["gaps"])
        )

    def test_missing_endpoint(self):
        rows = fixture()
        del rows[1]
        result = audit(rows)
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(result["auditable_comparisons"], 92)
        self.assertEqual(result["gaps"][0]["target_test"]["state"], "ABSENT")

    def test_missing_entire_pair(self):
        result = audit(fixture()[2:])
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(len(result["errors"]), 2)
        self.assertEqual(len(result["gaps"]), 4)

    def test_duplicate(self):
        rows = fixture()
        rows.append(rows[0].copy())
        result = audit(rows)
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(result["auditable_comparisons"], 92)

    def test_mixed_seed(self):
        rows = fixture()
        rows[1]["seed"] = 1337
        result = audit(rows)
        self.assertEqual(result["status"], "REJECT")
        self.assertTrue(any(e["error"] == "Missing row" for e in result["errors"]))
        self.assertTrue(any(e["error"] == "Duplicate row" for e in result["errors"]))

    def test_fit_mismatch(self):
        rows = fixture()
        rows[1]["fit_id"] = "other-fit"
        result = audit(rows)
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(result["auditable_comparisons"], 92)

    def test_fit_reuse(self):
        rows = fixture()
        rows[2]["fit_id"] = rows[0]["fit_id"]
        rows[3]["fit_id"] = rows[0]["fit_id"]
        result = audit(rows)
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(result["auditable_comparisons"], 88)

    def test_illegal_metric_values(self):
        for value in (-0.1, 1.1, True, "0.7", float("nan"), float("inf")):
            with self.subTest(value=value):
                rows = fixture()
                rows[0]["metrics"]["auroc"] = value
                self.assertEqual(audit(rows)["status"], "REJECT")

    def test_unexplained_null(self):
        rows = fixture()
        rows[0]["metrics"]["ece"] = None
        self.assertEqual(audit(rows)["status"], "REJECT")

    def test_unexpected_reason(self):
        rows = fixture()
        rows[0]["reasons"]["ece"] = "Unexpected"
        self.assertEqual(audit(rows)["status"], "REJECT")

    def test_missing_metric_key(self):
        rows = fixture()
        del rows[0]["metrics"]["ece"]
        self.assertEqual(audit(rows)["status"], "REJECT")

    def test_wrong_metric_family(self):
        rows = fixture()
        rows[0]["metrics"] = {"mae": 1.0, "rmse": 1.2}
        self.assertEqual(audit(rows)["status"], "REJECT")

    def test_invalid_dimensions(self):
        changes = [
            ("task", "unknown"),
            ("target", "mimic4"),
            ("source", "unknown"),
            ("seed", 99),
            ("seed", 42.0),
            ("split", "validation"),
            ("fit_id", ""),
        ]
        for key, value in changes:
            with self.subTest(key=key, value=value):
                rows = fixture()
                rows[0][key] = value
                self.assertEqual(audit(rows)["status"], "REJECT")

    def test_regression_consistency(self):
        rows = fixture()
        row = next(r for r in rows if r["task"] == "los")
        row["metrics"] = {"mae": 2.0, "rmse": 1.0}
        self.assertEqual(audit(rows)["status"], "REJECT")

    def test_duplicate_json_key(self):
        import io

        with self.assertRaises(ValueError):
            read_json(io.StringIO('{"seed":42,"seed":1337}'))

    def test_empty_matrix(self):
        result = audit([])
        self.assertEqual(result["status"], "REJECT")
        self.assertEqual(len(result["errors"]), 60)
        self.assertEqual(len(result["gaps"]), 96)

    def test_row_order_independence(self):
        rows = fixture()
        self.assertEqual(audit(rows), audit(list(reversed(rows))))


if __name__ == "__main__":
    if sys.argv[1:] == ["--self-test"]:
        unittest.main(argv=[sys.argv[0]], verbosity=2)
    elif sys.argv[1:]:
        raise SystemExit("Use --self-test or supply JSON on stdin")
    else:
        try:
            result = audit(read_json(sys.stdin))
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
            sys.exit(
                {
                    "COMPLETE": 0,
                    "PARTIAL": 2,
                    "REJECT": 1,
                }[result["status"]]
            )
        except (ValueError, TypeError) as exc:
            print(
                json.dumps(
                    {
                        "status": "REJECT",
                        "error": str(exc),
                    },
                    ensure_ascii=False,
                )
            )
            sys.exit(1)
