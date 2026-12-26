"""Synthetic interface checks only. No outcome equivalence or performance claim."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from pyhealth.benchmarks.yaib_sepsis_transfer import (
    TASKS,
    JaggedFeatureProcessor,
    SepsisPartitions,
    TimeseriesBinaryLabelProcessor,
    Transfer,
)

pytestmark = pytest.mark.parametrize("src", list(TASKS))
PARTS = ("train", "validation", "source_test", "target_test")


def data():
    def record(domain, i):
        n = 7 + i % 3
        marker = i + (1000 if domain == "eicu" else 0)
        return {
            "domain": domain,
            "patient_id": str(i // 2),
            "stay_id": str(i),
            "dynamic": {
                "time": list(range(n)),
                "values": np.full((n, 48), float(marker)),
            },
            "static": {"values": [[float(marker)] * 4]},
            "sepsis": {
                "time": list(range(n)),
                "values": [[float((i + h) % 3 == 0)] for h in range(n)],
            },
        }

    return {k: [record(k, i) for i in range(20)] for k in TASKS}


def other(src):
    return next(k for k in TASKS if k != src)


def test_split(src):
    rows = data()
    v = SepsisPartitions(**rows, source=src, seed=19)
    rev = SepsisPartitions(
        **{k: reversed(r) for k, r in rows.items()}, source=src, seed=19
    )
    assert all(v.keys(p) == rev.keys(p) for p in PARTS)
    assert v.keys("train") != SepsisPartitions(**rows, source=src, seed=20).keys(
        "train"
    )
    groups = [{p for _, p, _ in v.keys(part)} for part in PARTS]
    assert list(map(len, groups)) == [8, 1, 1, 10]
    assert set.union(*groups[:3]) == groups[3]
    for part in PARTS:
        keys = v.keys(part)
        assert len(keys) == 2 * len({p for _, p, _ in keys})
        assert all(
            d == (other(src) if part == "target_test" else src) for d, _, _ in keys
        )
        expected = [(*k, h) for k in keys for h in range(7 + int(k[2]) % 3)]
        got = []
        for b in v.batches(part, batch_size=3):
            got.extend(b["keys"])
            truth = [int((int(i) + h) % 3 == 0) for _, _, i, h in b["keys"]]
            assert b["labels"][b["valid"]].flatten().tolist() == truth
            assert not b["feature_mask"][~b["valid"]].any()
        assert got == expected
    assert sorted(int(k[2]) for p in PARTS[:3] for k in v.keys(p)) == list(range(20))


def test_step(src):
    view = SepsisPartitions(**data(), source=src, seed=19)
    b = next(view.batches("train", batch_size=16))
    valid = b["valid"]
    assert (~valid).any() and int(valid.sum()) == len(b["keys"])
    b["labels"][~valid] = float("nan")
    b["dynamic"][~valid] = float("nan")
    x = b["dynamic"][valid]
    y = b["labels"][valid]
    model = torch.nn.Linear(x.shape[1], 1)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    before = model.bias.detach().clone()
    loss = torch.nn.functional.binary_cross_entropy_with_logits(model(x), y)
    loss.backward()
    # Exactly one vanilla SGD step, without optimizer runtime dependencies.
    with torch.no_grad():
        for param in model.parameters():
            assert torch.isfinite(param.grad).all()
            param.add_(param.grad, alpha=-0.1)
    assert not torch.equal(model.bias, before)
    assert model.bias.item() == pytest.approx(
        0.1 * (y.double().mean().item() - 0.5), abs=1e-7
    )
    print(
        src,
        "seed 19, valid",
        len(y),
        "pads",
        int((~valid).sum()),
        "bias",
        model.bias.item(),
    )


def test_guard(src):
    rows = data()
    train = rows[src][:2]
    t = Transfer(src, train)
    assert t.train_batch([1, 0])["keys"][0] == (src, "0", "1", 0)
    for bad in ([], [True], [-1], [2], [0, 0], [rows[other(src)][0]]):
        with pytest.raises(ValueError):
            t.train_batch(bad)
    for domain, row in [
        (src, train[0]),
        (src, dict(train[0], stay_id=55)),
        (src, dict(train[0], patient_id="z")),
        (other(src), train[0]),
        (src, rows[other(src)][5]),
    ]:
        with pytest.raises(ValueError):
            t.batch(domain, [row])
    assert t.batch(other(src), rows[other(src)][:1])["keys"][0] == (
        other(src),
        "0",
        "0",
        0,
    )
    with pytest.raises(ValueError):
        Transfer(src, [rows[other(src)][0]])
    for injected in [
        rows[other(src)][0],
        dict(rows[other(src)][0], domain=src),
        deepcopy(rows[other(src)][0]),
        rows[src][1],
    ]:
        with pytest.raises(ValueError):
            SepsisPartitions(
                **{**rows, src: [injected, *rows[src][1:]]}, source=src, seed=19
            )
    with pytest.raises(ValueError):
        SepsisPartitions(**{**rows, src: train}, source=src, seed=19)


def test_fit(src, monkeypatch):
    rows = data()
    calls = []

    def spy(original):
        def wrapped(self, samples, field):
            samples = list(samples)
            channel = "dynamic" if field == "sepsis" else field
            calls.append((field, [r[channel]["values"][0][0] for r in samples]))
            return original(self, samples, field)

        return wrapped

    for cls in (JaggedFeatureProcessor, TimeseriesBinaryLabelProcessor):
        monkeypatch.setattr(cls, "fit", spy(cls.fit))
    view = SepsisPartitions(**rows, source=src, seed=19)
    for part in PARTS:
        list(view.batches(part, batch_size=10))
    markers = [
        int(i) + (1000 if src == "eicu" else 0) for _, _, i in view.keys("train")
    ]
    assert calls == [(f, markers) for f in ("dynamic", "static", "sepsis")]


def test_isolation(src):
    rows = data()
    v = SepsisPartitions(**rows, source=src, seed=19)

    def read(part):
        return next(v.batches(part, batch_size=50))

    expected = {p: deepcopy(read(p)) for p in PARTS}
    for part in PARTS:
        b = read(part)
        b["keys"].clear()
        for key in ("dynamic", "static", "labels", "valid", "feature_mask"):
            b[key].zero_()
    for cohort in rows.values():
        for r in cohort:
            r["patient_id"] = "changed"
            r["stay_id"] = "changed"
            r["dynamic"]["values"][:] = np.inf
            r["static"]["values"][0][0] = np.inf
            r["sepsis"]["values"][0][0] = -1
        cohort.clear()
    for part in PARTS:
        got = read(part)
        assert got["keys"] == expected[part]["keys"]
        for key in ("dynamic", "static", "labels", "valid", "feature_mask"):
            assert torch.equal(got[key], expected[part][key])


def test_noninterference(src):
    rows = data()
    v = SepsisPartitions(**rows, source=src, seed=19)
    for part in PARTS[1:]:
        for domain, _, stay in v.keys(part):
            row = rows[domain][int(stay)]
            row["dynamic"]["values"][:] = 1e6
            row["static"]["values"][0][:] = [-1e6] * 4
            row["sepsis"]["values"] = [[1 - y] for (y,) in row["sepsis"]["values"]]
    changed = SepsisPartitions(**rows, source=src, seed=19)
    baseline = next(v.batches("train", batch_size=20))
    fresh = next(changed.batches("train", batch_size=20))
    assert baseline["keys"] == fresh["keys"]
    for key in ("static", "dynamic", "valid", "feature_mask", "labels"):
        assert torch.equal(baseline[key], fresh[key])
    for part in PARTS[1:]:
        a = next(v.batches(part, batch_size=20))
        b = next(changed.batches(part, batch_size=20))
        assert a["keys"] == b["keys"]
        assert not torch.equal(a["dynamic"], b["dynamic"])
        assert not torch.equal(a["static"], b["static"])
        assert torch.equal(a["labels"][a["valid"]], 1 - b["labels"][b["valid"]])


def test_untagged(src):
    rows = data()
    for cohort in rows.values():
        for row in cohort:
            del row["domain"]
    first = rows[src][0]
    low = Transfer(src, [first])
    with pytest.raises(ValueError):
        low.batch(other(src), [first])
    with pytest.raises(ValueError):
        low.batch(src, [deepcopy(first)])
    rows[other(src)][0] = first
    with pytest.raises(ValueError):
        SepsisPartitions(**rows, source=src, seed=19)
