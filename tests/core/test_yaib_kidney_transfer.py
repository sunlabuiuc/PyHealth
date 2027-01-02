# Zhaojie Chai (ZhaojieC)
"""Synthetic kidney checks and an optional training example."""

import json
from copy import deepcopy
from unittest.mock import patch

import numpy as np
import pytest
import torch

from pyhealth.benchmarks.yaib_kidney_transfer import (
    DOMAINS,
    E,
    JaggedFeatureProcessor,
    KidneyTransfer,
    M,
    design,
    experiment,
)
from tests.core.test_yaib_kidney_labels import _sample


def fixture(short=False):
    domains = []
    for j, task in enumerate((M, E)):
        rows = []
        for i in range(21 + 6 * j):
            first = 0.4 + 0.09 * i + 0.3 * j
            label = 0.8 + 0.08 * i + 0.5 * j
            labs = [
                (0, first),
                (360, first + 0.2),
                (1499, first + 0.3),
                (1500, label),
                (2939, label + 0.2),
                (2940, 14.0),
            ]
            (row,) = _sample(task, labs)
            assert abs(row["creatinine"] - (label + 0.1)) < 1e-6
            assert np.isclose(
                row["dynamic"]["values"][-1, task.DYNAMIC_FEATURES.index("crea")],
                first + 0.3,
            )
            row.update(patient_id=str(max(i - 1, 0)), stay_id=str(i))
            row["static"]["values"][0][0] = 35 + i % 13 + j
            if short:
                n = 7 + i % 19
                for field in ("time", "values"):
                    row["dynamic"][field] = row["dynamic"][field][:n]
            rows.append(row)
        domains.append(rows[::-1])
    return domains


def rejects(f):
    try:
        f()
    except ValueError:
        return
    raise AssertionError("Invalid input accepted")


def checked(inputs, source, short, evaluate=experiment):
    fits = []
    original = JaggedFeatureProcessor.fit

    def record(proc, rows, field):
        rows = list(rows)
        assert all(set(row) == {field} for row in rows)
        fits.append((field, [id(r[field]) for r in rows]))
        return original(proc, rows, field)

    with patch.object(JaggedFeatureProcessor, "fit", record):
        v = KidneyTransfer(*inputs, source, prefixes=short)
    assert len(fits) == 2
    for field, objects in fits:
        assert objects == [id(v.rows[k][field]) for k in v.order["train"]]
    people = [{k[:2] for k in keys} for keys in v.order.values()]
    assert sum(map(len, people)) == len(set.union(*people))
    assert all(k[0] == source for k in v.order["train"])
    assert all(k[0] != source for k in v.order["target_test"])
    assert ("mimic4", "0", "0") in v.rows and ("eicu", "0", "0") in v.rows
    for part in v.order:
        for a, b in zip(design(v, part, 1), design(v, part, 7), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)
    report, params = evaluate(v)
    for include_holdouts in (False, True):
        changed = deepcopy(inputs)
        for domain, rows in zip(DOMAINS, changed, strict=True):
            rows.reverse()
            for r in rows:
                k = domain, r["patient_id"], r["stay_id"]
                if domain != source or (include_holdouts and k not in v.order["train"]):
                    r["dynamic"]["values"][:, M.DYNAMIC_FEATURES.index("crea")] = 10.0
                    r["static"]["values"][0][0] = 95.0
                    r["creatinine"] = 14.0
        shifted = KidneyTransfer(*changed, source, prefixes=short)
        for a, b in zip(design(v, "train"), design(shifted, "train"), strict=True):
            assert torch.equal(a, b)
        altered, other = evaluate(shifted)
        assert torch.equal(params, other)
        assert altered["target_test"] != report["target_test"]
        if not include_holdouts:
            assert altered["source_test"] == report["source_test"]
    part = "target_test"
    keys = v.order[part]
    v.labels.keys[part] = keys[::-1]
    rejects(lambda: list(v.batches(part)))
    v.labels.keys[part] = keys
    v.labels.scaled[part] = v.labels.scaled[part].flip(0)
    rejects(lambda: list(v.batches(part)))
    return report


def main(evaluate=experiment):
    full = fixture()
    short = fixture(True)
    rejects(lambda: KidneyTransfer(*short, "mimic4"))
    for task in (M, E):
        (early,) = _sample(task, [(1499, 2.0), (2939, 3.0)])
        (late,) = _sample(task, [(1499, 2.0), (2939, 9.0)])
        assert early["creatinine"] != late["creatinine"]
        for field in ("dynamic", "static"):
            np.testing.assert_equal(early[field]["values"], late[field]["values"])
        assert not _sample(task, [(1499, 2.0)])
        assert not _sample(task, [(2940, 2.0)])
        assert _sample(task, [(2939, 3.0)], 2880)[0]["creatinine"] == 3.0
        assert not _sample(task, [(1500, 3.0)], 2879)
    for value in (-1, 16, float("nan")):
        bad = deepcopy(full)
        bad[1][0]["creatinine"] = value
        rejects(lambda bad=bad: KidneyTransfer(*bad, "mimic4"))
    bad = deepcopy(full)
    bad[0][0]["dynamic"]["time"][-1] = 25
    rejects(lambda: KidneyTransfer(*bad, "eicu"))
    bad = deepcopy(full)
    bad[1].append(deepcopy(bad[1][0]))
    rejects(lambda bad=bad: KidneyTransfer(*bad, "mimic4"))
    result = {}
    for flag, inputs in ((False, full), (True, short)):
        result["prefix" if flag else "native"] = {
            s: checked(inputs, s, flag, evaluate) for s in DOMAINS
        }
    print(json.dumps(result, indent=2, allow_nan=False))


def fixed_probe(view):
    """No optimizer. Compare packed masks and restore a known scaled offset."""
    train = [view.rows[k]["creatinine"] for k in view.order["train"]]
    low = min(train)
    scale = max(train) - low or 1.0
    evidence = {}
    for part, keys in view.order.items():
        for block, fields, _ in view.batches(part, 3):
            for name, packed in fields.items():
                raw = np.concatenate(
                    [np.asarray(view.rows[k][name]["values"]) for k in block]
                )
                assert torch.equal(packed["mask"], torch.from_numpy(np.isnan(raw)))
        truth = np.asarray([view.rows[k]["creatinine"] for k in keys])
        raw, shifted = view.labels.mg_dl(part, view.labels.scaled[part] + 0.25)
        np.testing.assert_allclose(raw.ravel(), truth, atol=2e-6)
        np.testing.assert_allclose(shifted.ravel(), truth + scale / 4, atol=2e-6)
        evidence[part] = shifted.ravel().tolist()
    return evidence, torch.tensor([low, scale], dtype=torch.float64)


def test_joint_kidney():
    """Exercise the full and variable grids without historical training."""
    main(fixed_probe)


if __name__ == "__main__":
    main()


def test_split_seed():
    """Check actual patient membership, including an omitted default seed."""
    inputs = fixture()
    for source in DOMAINS:
        default = KidneyTransfer(*inputs, source)
        assert default.order == KidneyTransfer(*inputs, source, seed=42).order
        changed = KidneyTransfer(*inputs, source, seed=1337)
        assert changed.order == KidneyTransfer(*inputs, source, seed=1337).order
        assert changed.order["target_test"] == default.order["target_test"]
        patients = sorted({p for d, p, _ in changed.rows if d == source})
        order = np.random.default_rng(1337).permutation(len(patients))
        expected = {patients[i] for i in order[: 4 * len(patients) // 5]}
        assert {p for _, p, _ in changed.order["train"]} == expected
        assert {p for _, p, _ in default.order["train"]} != expected


@pytest.mark.parametrize("source", DOMAINS)
@pytest.mark.parametrize("field", ["dynamic", "static"])
def test_feature_views(source, field):
    """A target-only write must not alter either side of an existing transfer."""
    left = fixture()[0]
    col = (
        (M.DYNAMIC_FEATURES.index("crea") + 1) % 48
        if field == "dynamic"
        else M.STATIC_FEATURES.index("age")
    )
    for i, row in enumerate(left):
        values = np.asarray(row[field]["values"], dtype=float)
        values[:, col] = 30 + i
        row[field]["values"] = values
    right = deepcopy(left)
    independent = KidneyTransfer(deepcopy(left), deepcopy(right), source)
    for a, b in zip(left, right, strict=True):
        b[field]["values"] = a[field]["values"].view()
    shared = KidneyTransfer(left, right, source)
    target = right if source == "mimic4" else left
    for row in target:
        row[field]["values"][:, col] = 83
    for part in shared.order:
        for (keys, x, y), (other, z, w) in zip(
            independent.batches(part), shared.batches(part), strict=True
        ):
            assert keys == other and torch.equal(y, w)
            torch.testing.assert_close(x, z, rtol=0, atol=0)


def test_row_guards():
    """Keep rejecting shared rows and changes to caller keys or labels."""
    rows = fixture()[0]
    rejects(lambda: KidneyTransfer(rows, list(rows), "mimic4"))
    target = deepcopy(rows)
    view = KidneyTransfer(rows, target, "mimic4")
    for key, value in (
        ("patient_id", "other"),
        ("stay_id", "other"),
        ("creatinine", 14.0),
    ):
        original = target[0][key]
        target[0][key] = value
        rejects(lambda: list(view.batches("target_test")))
        target[0][key] = original
