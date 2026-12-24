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
    comparison_spec,
    gradient_script,
    run_seed,
)
from examples.interpretability.yaib_evaluation import (
    budget_counts,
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


@pytest.mark.parametrize(
    "view",
    ["bridge", "dense"]
    if "dense" in getattr(TASKS["creatinine"], "views", {})
    else ["bridge"],
)
def test_split_and_train_only_fit(kidney, view):
    rows = [*kidney, dict(kidney[0], stay_id=100)]
    _, train, inputs, _, parts = prepare(rows, "creatinine", 42, view=view)
    assert any({0, 10} <= set(part) for part in parts)
    assert sorted(np.concatenate(parts)) == list(range(len(rows)))
    changed = deepcopy(rows)
    for i in np.concatenate(parts[1:]):
        changed[i]["creatinine"] = 100.0
        changed[i]["static"]["values"][0][0] = 90
        changed[i]["dynamic"]["values"][:] = 100
    _, other, held_out, targets, _ = prepare(changed, "creatinine", 42, view=view)
    torch.testing.assert_close(train, other)
    assert (targets > 1).all()
    assert not torch.equal(inputs["dynamic"][0], held_out["dynamic"][0])
    if view == "dense":
        assert not torch.equal(inputs["static"], held_out["static"])
    else:
        assert not torch.equal(inputs["static"][0], held_out["static"][0])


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


@pytest.mark.parametrize("batch_size", [1, 3, 4])
def test_native_contract_keeps_static_rows_and_explicit_step_masks(batch_size):
    from pyhealth.metrics.interpretability.feature_recovery import _apply_valid_ablation

    dynamic = torch.tensor([[[0.0, 7.0, 0.0, 1.0], [8.0, 9.0, 0.0, 0.0]]]).repeat(
        batch_size, 1, 1
    )
    steps = torch.tensor([[1.0, 0.0]]).repeat(batch_size, 1)
    static = torch.tensor([[12.0, 5.0, 0.0, 1.0]]).repeat(batch_size, 1)
    x = {"dynamic": (dynamic, steps), "static": static}
    procs = {
        "dynamic": SimpleNamespace(schema=lambda: ("value", "mask")),
        "static": SimpleNamespace(schema=lambda: ("value",)),
    }
    attrs = {"dynamic": torch.ones_like(dynamic), "static": torch.ones_like(static)}
    valid = eligible(x, attrs, procs)
    assert valid["dynamic"][:, 0, 0].all() and valid["dynamic"].sum() == batch_size
    assert valid["static"][:, 0].all() and valid["static"].sum() == batch_size
    removed = _apply_valid_ablation(x, valid, valid, {}, procs, "zero")
    torch.testing.assert_close(removed["dynamic"], x["dynamic"])
    assert removed["static"].shape == static.shape
    assert (removed["static"][:, 0] == 0).all()
    torch.testing.assert_close(removed["static"][:, 1:], static[:, 1:])
    assert (static[:, 0] == 12).all()
    assert budget_counts(valid, [1])["static"]["selected"]["1"] == batch_size
    with pytest.raises(ValueError, match="binary"):
        eligible({**x, "dynamic": (dynamic, steps * 0.5)}, attrs, procs)


def test_effective_counts_are_per_stay_and_key_not_per_draw():

    # First stay has the fixture's 28+2 observed cells. Second has no static data.
    valid = {
        "dynamic": torch.ones(2, 28, dtype=torch.bool),
        "static": torch.tensor([[True, True], [False, False]]),
    }
    valid["dynamic"][1, 1:] = False
    counts = budget_counts(valid, [1, 5, 10, 20, 50])
    assert counts["dynamic"] == {
        "eligible": 29,
        "selected": {"1": 2, "5": 3, "10": 4, "20": 7, "50": 15},
    }
    assert counts["static"]["eligible"] == 2
    assert list(counts["static"]["selected"].values()) == [1] * 5


@pytest.mark.parametrize("label", TASKS)
def test_comparison_split_and_ensembles(label):
    from examples.interpretability.yaib_benchmark import COMPARISON_METHODS

    samples = [TASKS[label]()(synthetic_patient(i))[0] for i in range(16)]
    assert {"crh_ensemble", "var_ensemble"} <= set(COMPARISON_METHODS)
    result = run_seed(
        samples,
        label,
        42,
        protocol="comparison-1908",
        methods=("crh_ensemble", "var_ensemble"),
        percentages=(1,),
    )
    assert result["split_sizes"] == {"train": 11, "validation": 2, "test": 3}
    assert result["budget_counts"] == {
        "dynamic": {"eligible": 84, "selected": {"1": 3}},
        "static": {"eligible": 6, "selected": {"1": 3}},
    }
    assert set(result["methods"]) == {"crh_ensemble", "var_ensemble"}
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("label", TASKS)
def test_dense_task_parity_or_explicit_dependency(patients, label):
    task = TASKS[label]()
    samples = [task(p)[0] for p in patients]
    if "dense" not in getattr(task, "views", {}):
        with pytest.raises(ValueError, match="#1590"):
            prepare(samples, label, 42, view="dense")
        return
    bridge, _, original, targets, parts = prepare(samples, label, 42)
    native, _, inputs, y, splits = prepare(samples, label, 42, view="dense")
    assert isinstance(inputs["static"], torch.Tensor)
    assert len(inputs["dynamic"]) == 2
    for a, b in zip(parts, splits, strict=True):
        np.testing.assert_array_equal(a, b)
    torch.testing.assert_close(y, targets)
    attrs = {k: torch.ones_like(v[0]) for k, v in original.items()}
    torch.testing.assert_close(inputs["dynamic"][0], original["dynamic"][0])
    torch.testing.assert_close(inputs["static"], original["static"][0])
    torch.testing.assert_close(
        eligible(inputs, attrs, native.input_processors),
        eligible(original, attrs, bridge.input_processors),
    )
    result = run_seed(
        samples,
        label,
        42,
        view="dense",
        methods=("input_x_gradient", "scripted_agent"),
        percentages=(10,),
    )
    direct, agent = result["methods"].values()
    assert agent["cost"]["gradient_calls"] == len(y)
    assert direct["by_percentage"] == agent["by_percentage"]


def test_comparison_settings_do_not_modify_default_presets(kidney):
    from pyhealth.benchmarks.planted_signal import build_interpreter

    dataset, _, _, _, _ = prepare(kidney, "creatinine", 42)
    model = StageNet(dataset, embedding_dim=8, chunk_size=4, levels=2, conv_size=3)

    def build(method):
        return build_interpreter(comparison_spec(method, 1337), model)

    ensemble = build("crh_ensemble")
    assert ensemble.n_iter == 20
    assert [type(x).__name__ for x in ensemble.experts] == [
        "IntegratedGradients",
        "DeepLift",
        "GIM",
    ]
    assert ensemble.experts[0].steps == build("ig_gim").steps == 32
    shap, lime = build("shap"), build("lime")
    assert (shap.n_background_samples, shap.max_coalitions, lime.n_samples) == (
        32,
        256,
        200,
    )
    assert shap.random_seed == lime.random_seed == build("random").random_seed == 1337
    assert build_interpreter("ig", model).steps == 20
