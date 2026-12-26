# Zhaojie Chai (ZhaojieC)
"""Counterfactual cache isolation with artificial windows only."""

from datetime import datetime, timedelta

import pytest
import torch

from examples.demo_cross_seed_cache import model_for
from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse


@pytest.mark.parametrize("kind", ["CLMBR", "HFEHR_BERT"])
def test_previous_training_window_becomes_held_out(kind):
    cutoff = datetime(2020, 1, 2)
    windows = [(f"p{i:02}", str(i), cutoff) for i in range(40)]
    patients = {pid: [i] for i, (pid, _, _) in enumerate(windows)}
    first = LabelEfficiencySplit(seed=42, fraction=1.0)
    second = LabelEfficiencySplit(seed=1337, fraction=1.0)
    before = set(map(int, first.split_indices(patients)[0]))
    train, _, test = second.split_indices(patients)
    after = set(map(int, train))
    switched = before.intersection(map(int, test))
    assert switched and before & after
    model = model_for(kind)
    reads = []
    allowed = before

    def load(i):
        assert i in allowed
        reads.append(i)
        pid, wid, t = windows[i]
        return {
            "patient_id": pid,
            "window_id": wid,
            "cutoff": t,
            "birth_datetime": t - timedelta(days=3650),
            "events": [(t - timedelta(hours=1), f"lab/{i}", None, None)],
        }

    def view():
        return FrozenReuse(model, windows, load, lambda: b"fixed-demo")

    warm = view()
    list(warm.training_batches(first))
    prior = warm._bank.copy()
    assert set(prior) == before
    allowed = after

    class Guard(dict):
        def get(self, key):
            assert key in after
            return super().get(key)

        def __getitem__(self, key):
            assert key in after
            return super().__getitem__(key)

    def evaluate(bank):
        reads.clear()
        v = view()
        v._bank = Guard(bank)
        batches = list(v.training_batches(second))
        ids = [i for chunk, _ in batches for i in chunk]
        assert ids == reads == list(train)
        x = torch.cat([vec for _, vec in batches]).double()
        y = torch.tensor([float(i % 2) for i in ids], dtype=x.dtype)
        # A fresh ridge head consumes only current training rows.
        coef = torch.linalg.solve(x.T @ x + torch.eye(x.size(1)), x.T @ y)
        return x, coef

    expected = evaluate({})
    for intervention in ("retain", "delete", "replace"):
        bank = prior.copy()
        for i in switched:
            if intervention == "delete":
                del bank[i]
            elif intervention == "replace":
                stamp, vec, checksum = bank[i]
                bank[i] = (stamp, vec + 10.0, checksum)
        result = evaluate(bank)
        for value, ref in zip(result, expected, strict=True):
            torch.testing.assert_close(value, ref, rtol=1e-5, atol=1e-6)

    # Same change on a reused training entry must be detected.
    i = min(before & after)
    stamp, vec, checksum = prior[i]
    prior[i] = (stamp, vec + 10.0, checksum)
    with pytest.raises(ValueError, match="Invalid cached embedding"):
        evaluate(prior)
