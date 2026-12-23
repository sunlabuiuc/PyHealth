# Author: Vlad Voropaev
"""Offline integration checks for the RQ2 YAIB evaluation harness."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from examples.interpretability.yaib_benchmark import (
    attribute,
    gradient_script,
    run_seed,
)
from examples.interpretability.yaib_evaluation import (
    eligible,
    kidney_scores,
    mortality_scores,
)
from examples.interpretability.yaib_synthetic import TASKS, prepare, synthetic_patient
from pyhealth.models import StageNet
from pyhealth.processors import RegressionLabelProcessor


@pytest.fixture(scope="module")
def patients():
    return [synthetic_patient(i) for i in range(10)]


@pytest.fixture(scope="module")
def kidney(patients):
    task = TASKS["creatinine"]()
    return [task(p)[0] for p in patients]


def test_post_cutoff_labs_change_only_the_kidney_label():
    for label, cls in TASKS.items():
        task = cls()
        first, changed = (task(synthetic_patient(1, delta))[0] for delta in (0, 1))
        assert first["dynamic"]["time"] == list(range(25))
        for key in ("dynamic", "static"):
            np.testing.assert_equal(first[key]["values"], changed[key]["values"])
        assert changed[label] - first[label] == pytest.approx(
            int(label == "creatinine")
        )


def test_split_and_train_only_fit(kidney):
    rows = [*kidney, dict(kidney[0], stay_id=100)]
    _, train, inputs, _, parts = prepare(rows, "creatinine", 42)
    assert any({0, 10} <= set(part) for part in parts)
    assert sorted(np.concatenate(parts)) == list(range(len(rows)))
    changed = deepcopy(rows)
    for i in np.concatenate(parts[1:]):
        changed[i]["creatinine"] = 100.0
        changed[i]["static"]["values"][0][0] = 90
        changed[i]["dynamic"]["values"][:] = 100
    _, other, held_out, targets, _ = prepare(changed, "creatinine", 42)
    torch.testing.assert_close(train, other)
    assert (targets > 1).all()
    for key in inputs:
        assert not torch.equal(inputs[key][0], held_out[key][0])


def test_duplicate_or_padded_stay_rejected(kidney):
    with pytest.raises(ValueError, match="Duplicate"):
        prepare([*kidney, kidney[0]], "creatinine", 42)
    rows = deepcopy(kidney)
    for row in rows:
        row["dynamic"]["time"][-1] = 25
    with pytest.raises(ValueError, match="observation grid"):
        prepare(rows, "creatinine", 42)


def test_mask_excludes_imputation_flags_and_padding_not_observed_zero():
    values = torch.tensor([[[0.0, 7.0, 0.0, 1.0], [2.0, 5.0, 0.0, 0.0]]])
    inputs = {"x": (values, torch.ones(1, 2), torch.tensor([[True, False]]))}
    attrs = {"x": torch.ones_like(values)}
    valid = eligible(inputs, attrs)["x"]
    assert valid.sum() == 1 and valid[0, 0, 0]
    with pytest.raises(ValueError, match="coordinate"):
        eligible(inputs, {"x": attrs["x"][:, :1]})
    with pytest.raises(ValueError, match="Nonfinite"):
        eligible(inputs, {"x": attrs["x"] * torch.nan})
    with pytest.raises(ValueError, match="no observed"):
        eligible(
            {"x": (values, torch.ones(1, 2), torch.zeros(1, 2, dtype=torch.bool))},
            attrs,
        )


class Signal(torch.nn.Module):
    """Predict from the first coordinate only; the second is a distractor."""

    dataset = SimpleNamespace(
        output_schema={"mortality": "binary"}, input_processors={}
    )

    def forward(self, x):
        values, _, _ = x
        return {"y_prob": 0.5 + values[:, :1]}


def signal_batch():
    x = torch.tensor([[-0.25, 1.0, 0.0, 0.0], [0.25, 1.0, 0.0, 0.0]])
    return {"x": (x, torch.ones(2, 1), torch.ones(2, 1, dtype=torch.bool))}


def test_original_negative_class_is_preserved():
    attrs = {"x": torch.tensor([[-2.0, 1.0, 0.0, 0.0], [2.0, 1.0, 0.0, 0.0]])}
    scores = mortality_scores(Signal(), signal_batch(), attrs, [50])
    assert scores["50"] == pytest.approx(
        {"comprehensiveness": 0.25, "sufficiency": 0.0}
    )


def test_regression_inverts_scale_and_weights_ties_per_stay():
    model = Signal()
    model.label_processor = RegressionLabelProcessor(normalization="minmax")
    model.label_processor.fit([{"y": 2.0}, {"y": 6.0}], "y")
    # First stay: negative signal ranks first. Second: signal and noise tie.
    # Extremely high scores on indicator bits must not affect either budget.
    attrs = {"x": torch.tensor([[-2.0, 1.0, 99.0, 99.0], [1.0, 1.0, 99.0, 99.0]])}
    inputs = signal_batch()
    expected = {
        "remove_abs_change": 0.75,
        "keep_abs_change": 0.25,
        "remove_signed_drop": -0.25,
    }
    for _ in range(2):
        scores = kidney_scores(model, inputs, torch.zeros(2, 1), attrs, [50])
        assert scores["50"] == pytest.approx(expected)
        inputs = {"x": tuple(t.flip(0) for t in inputs["x"])}
        attrs = {"x": attrs["x"].flip(0)}


@pytest.mark.parametrize("ok,cache", [(False, ["gradients"]), (True, [])])
def test_script_rejects_failed_or_uncached_tool(ok, cache):
    state = {
        "history": [{"tool": "read_gradients", "observation": {"ok": ok}}],
        "cached_attributions": cache,
    }
    with pytest.raises(RuntimeError, match="successful"):
        gradient_script("", json.dumps(state))


def test_cached_agent_matches_direct_input_times_gradient(kidney):
    dataset, _, inputs, targets, _ = prepare(kidney, "creatinine", 42)
    model = StageNet(
        dataset, embedding_dim=8, chunk_size=4, levels=2, conv_size=3
    ).eval()
    actual, cost = attribute(model, inputs, "scripted_agent", 42)
    direct, _ = attribute(model, inputs, "input_x_gradient", 42)
    torch.testing.assert_close(actual, direct, atol=1e-6, rtol=1e-4)
    assert actual["dynamic"].abs().sum() > 0
    assert cost["gradient_calls"] == len(targets)
    assert cost["scripted_calls"] == 2 * len(targets)
    assert cost["fallback_samples"] == 0
    assert cost["prompt_tokens_est"] > 0


@pytest.mark.parametrize("label", TASKS)
def test_synthetic_run(patients, label):
    task = TASKS[label]()
    samples = [task(patient)[0] for patient in patients]
    result = run_seed(
        samples, label, 42, methods=("random", "scripted_agent"), percentages=(10,)
    )
    assert sum(result["split_sizes"].values()) == len(patients)
    assert len(result["checkpoint_sha256"]) == 64
    assert set(result["predictive"]) == (
        {"accuracy"} if label == "mortality" else {"mae_mg_dl"}
    )
    for method in result["methods"].values():
        assert set(method["by_percentage"]) == {"10"}
    assert "synthetic-" not in json.dumps(result, allow_nan=False)


def test_methods_share_frozen_checkpoint_and_rng(kidney, monkeypatch):
    from examples.interpretability import yaib_benchmark as benchmark

    methods = ("random", "input_x_gradient")
    a, b = (
        run_seed(kidney, "creatinine", 42, methods=order, percentages=(10,))
        for order in (methods, methods[::-1])
    )
    assert a["checkpoint_sha256"] == b["checkpoint_sha256"]
    for method in methods:
        assert (
            a["methods"][method]["by_percentage"]
            == b["methods"][method]["by_percentage"]
        )

    def mutate(model, inputs, method, seed):
        with torch.no_grad():
            model.fc.weight.add_(1)
        return {}, {}

    monkeypatch.setattr(benchmark, "attribute", mutate)
    with pytest.raises(RuntimeError, match="checkpoint"):
        run_seed(kidney, "creatinine", 42, methods=methods, percentages=(10,))


def test_label_leak_and_agent_fallback_fail_closed(kidney, monkeypatch):
    from examples.interpretability import yaib_benchmark as benchmark

    dataset, _, x, y, _ = prepare(kidney, "creatinine", 42)
    model = StageNet(
        dataset, embedding_dim=8, chunk_size=4, levels=2, conv_size=3
    ).eval()
    with pytest.raises(ValueError, match="only model features"):
        benchmark.evaluate_checkpoint(model, {**x, "creatinine": y}, y, 42)

    # A tool can succeed, but a malformed final answer still triggers fallback.
    def malformed_final(system, prompt):
        return (
            "invalid"
            if json.loads(prompt)["history"]
            else gradient_script(system, prompt)
        )

    monkeypatch.setattr(benchmark, "gradient_script", malformed_final)
    with pytest.raises(RuntimeError, match="Incomplete scripted"):
        attribute(model, x, "scripted_agent", 42)
