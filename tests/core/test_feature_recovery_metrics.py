# Author: Yuzhe Zhao
"""Unit and regression tests for ground-truth feature-recovery metrics."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from torch import Tensor, nn

from pyhealth.benchmarks.planted_signal import InputXGradient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.interpret.methods import (
    GIM,
    AvgEnsemble,
    DeepLift,
    IntegratedGradients,
    LimeExplainer,
    ShapExplainer,
)
from pyhealth.interpret.methods.base_interpreter import BaseInterpreter
from pyhealth.metrics.interpretability import (
    DEFAULT_RECOVERY_KS,
    FeatureRecoveryMetric,
    SampleClass,
    clean_eval_model,
    evaluate_feature_recovery,
    f1_at_k,
    precision_at_k,
    recall_at_k,
    threshold_sample_filter,
)
from pyhealth.models import MLP, BaseModel, StageNet, Transformer


@pytest.mark.parametrize(
    ("scores", "gt", "valid", "k", "use_abs", "exp_p", "exp_r", "exp_elig"),
    [
        ([[0.9, 0.2, 0.8]], [[1, 0, 1]], None, 2, False, [1.0], [1.0], [True]),
        ([[0.5, 0.5, 0.5]], [[1, 0, 0]], None, 1, False, [1 / 3], [1 / 3], [True]),
        ([[-0.9, 0.2, 0.1]], [[1, 0, 0]], None, 1, True, [1.0], [1.0], [True]),
        ([[0.1, 9.9, 0.8]], [[0, 1, 1]], [[1, 0, 1]], 1, False, [1.0], [1.0], [True]),
        ([[float("nan"), 0.4]], [[1, 1]], None, 1, False, [1.0], [0.5], [True]),
        ([[0.7, 0.3]], [[0, 0]], None, 1, False, [0.0], [0.0], [False]),
        ([[0.8, 0.2, 0.0]], [[1, 0, 0]], [[1, 1, 0]], 5, False, [0.5], [1.0], [True]),
    ],
)
def test_ranking_metrics_parametrized(
    scores: list[list[float]],
    gt: list[list[int]],
    valid: list[list[int]] | None,
    k: int,
    use_abs: bool,
    exp_p: list[float],
    exp_r: list[float],
    exp_elig: list[bool],
) -> None:
    sc_t = torch.tensor(scores, dtype=torch.float32)
    gt_t = torch.tensor(gt, dtype=torch.bool)
    vm_t = None if valid is None else torch.tensor(valid, dtype=torch.bool)
    p_val, elig_p = precision_at_k(sc_t, gt_t, k=k, valid_mask=vm_t, use_abs=use_abs)
    r_val, elig_r = recall_at_k(sc_t, gt_t, k=k, valid_mask=vm_t, use_abs=use_abs)
    f_val, elig_f = f1_at_k(sc_t, gt_t, k=k, valid_mask=vm_t, use_abs=use_abs)
    assert elig_p.tolist() == exp_elig
    assert elig_r.tolist() == exp_elig and elig_f.tolist() == exp_elig
    assert torch.allclose(p_val, torch.tensor(exp_p, dtype=torch.float32), atol=1e-5)
    assert torch.allclose(r_val, torch.tensor(exp_r, dtype=torch.float32), atol=1e-5)
    denom = p_val[0] + r_val[0]
    exp_f1 = float(2 * p_val[0] * r_val[0] / denom) if denom > 0 else 0.0
    assert math.isclose(float(f_val[0]), exp_f1, abs_tol=1e-5)


def test_multimodal_and_3d_tuple_attributions() -> None:
    assert DEFAULT_RECOVERY_KS == (1, 3, 5, 10)
    attrs = {
        "a": (torch.tensor([[[0.5, 0.5], [0.1, 0.1]]]), torch.tensor([[1, 1]])),
        "b": (None, torch.tensor([[0.9, 9.0]]), torch.tensor([[1, 0]])),
        "c": torch.tensor([[0.05, 0.02]]),
    }
    gt = {
        "a": torch.tensor([[True, False]]),
        "b": torch.tensor([[False, True]]),
    }
    metric = FeatureRecoveryMetric(ks=(1, 2))
    out = metric.compute(attrs, gt)
    assert math.isclose(float(out["precision@1"][0][0]), 1.0, abs_tol=1e-6)
    assert math.isclose(float(out["recall@1"][0][0]), 1.0, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("call_fn", "err_type"),
    [
        (lambda: precision_at_k(torch.ones(1, 2), torch.ones(1, 2), k=0), ValueError),
        (lambda: precision_at_k(torch.ones(1, 2), torch.ones(1, 2), k=True), TypeError),
        (lambda: FeatureRecoveryMetric(ks=()), ValueError),
        (
            lambda: precision_at_k(
                torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 2), k=1
            ),
            ValueError,
        ),
        (lambda: precision_at_k({}, {"a": torch.ones(1, 2)}, k=1), ValueError),
        (
            lambda: precision_at_k(
                {"a": torch.ones(1, 2)}, {"b": torch.ones(1, 2)}, k=1
            ),
            KeyError,
        ),
        (
            lambda: precision_at_k(
                {"a": torch.ones(1, 2), "b": torch.ones(1, 2)}, torch.ones(1, 2), k=1
            ),
            TypeError,
        ),
        (
            lambda: precision_at_k(torch.ones(1, 2), torch.tensor([[0, 2]]), k=1),
            ValueError,
        ),
    ],
)
def test_ranking_validation_errors(call_fn: Any, err_type: type[BaseException]) -> None:
    with pytest.raises(err_type):
        call_fn()


class _SpyInterpreter(BaseInterpreter):
    def __init__(
        self, model: BaseModel, target_token: int, use_delta: bool = False
    ) -> None:
        super().__init__(model)
        self.target_token = target_token
        self.seen_keys: list[set[str]] = []
        self.saw_raw_samples = False
        self.use_delta = use_delta
        self.token_usage: dict[str, int] = {"prompt_tokens": 10, "total_tokens": 15}
        self.last_usage: dict[str, int] | None = (
            None if use_delta else {"total_tokens": 7}
        )

    def attribute(self, **kwargs: Any) -> dict[str, Tensor]:
        self.seen_keys.append(set(kwargs))
        for mod in self.model.modules():
            ds_ref = getattr(mod, "dataset", None)
            if ds_ref is not None and hasattr(ds_ref, "__len__"):
                self.saw_raw_samples = True
        if self.use_delta:
            self.token_usage["prompt_tokens"] += 4
            self.token_usage["total_tokens"] += 6
        codes = kwargs["codes"]
        return {"codes": (codes == self.target_token).float()}


@pytest.mark.parametrize("use_delta", [False, True])
def test_blinding_hook_cleanup_and_token_accounting(use_delta: bool) -> None:
    rows = [
        {
            "patient_id": f"p{idx}",
            "codes": ["C1", "C2"] if idx == 0 else ["C1", "C3", "C4"],
            "label": 1 - idx,
            "planted_feature_mask": (
                torch.tensor([False, True])
                if idx == 0
                else torch.tensor([False, False, False])
            ),
        }
        for idx in range(2)
    ]
    ds = create_sample_dataset(rows, {"codes": "sequence"}, {"label": "binary"})
    mdl = MLP(dataset=ds, embedding_dim=8, hidden_dim=8)
    hook_handle = mdl.register_forward_hook(lambda *_a: None)
    cloned = clean_eval_model(mdl.train(), blind_dataset=True)
    hook_handle.remove()
    assert not cloned.training and len(cloned._forward_hooks) == 0
    assert not hasattr(cloned.dataset, "__len__")
    assert not hasattr(cloned.embedding_model.dataset, "__len__")
    assert len(mdl.dataset) == 2

    c2_id = int(ds.input_processors["codes"].code_vocab["C2"])
    spy = _SpyInterpreter(mdl, target_token=c2_id, use_delta=use_delta)
    res = evaluate_feature_recovery(
        mdl,
        get_dataloader(ds, batch_size=1, shuffle=False),
        spy,
        ks=(1, 2),
        include_faithfulness=True,
        percentages=(50, 100),
    )
    assert spy.model is mdl and not spy.saw_raw_samples
    assert all(keys == {"codes"} for keys in spy.seen_keys)
    assert res["n_evaluated_samples"] == 1 and res["n_total_samples"] == 2
    assert math.isclose(res["precision@1"], 1.0, abs_tol=1e-6)
    expected_tok = 12.0 if use_delta else 14.0
    assert math.isclose(res["total_tokens"], expected_tok, abs_tol=1e-6)


@pytest.mark.parametrize(
    ("model_kind", "method_kind", "strategy"),
    [
        ("mlp", "ixg", "zero"),
        ("mlp", "shap", "mean"),
        ("transformer", "lime", "zero"),
        ("transformer", "ensemble", "noise"),
    ],
)
def test_models_interpreters_and_faithfulness_strategies(
    model_kind: str, method_kind: str, strategy: str
) -> None:
    torch.manual_seed(7)
    rows = [
        {
            "patient_id": f"pt{i}",
            "codes": ["C1", "C2", "C3"][: 2 + (i % 2)],
            "x": [[1.0, float(i)], [0.5, 0.2]],
            "label": i % 2,
            "planted_feature_mask": {
                "codes": torch.tensor([True, False, False][: 2 + (i % 2)]),
                "x": torch.tensor([[i % 2 == 1, False], [False, False]]),
            },
        }
        for i in range(4)
    ]
    ds = create_sample_dataset(
        rows, {"codes": "sequence", "x": "tensor"}, {"label": "binary"}
    )
    mdl: BaseModel = (
        MLP(dataset=ds, embedding_dim=8, hidden_dim=8)
        if model_kind == "mlp"
        else Transformer(dataset=ds, embedding_dim=8, heads=2, num_layers=1)
    )
    if method_kind == "ixg":
        interp: BaseInterpreter = InputXGradient(mdl)
    elif method_kind == "shap":
        interp = ShapExplainer(
            mdl, use_embeddings=True, n_background_samples=4, max_coalitions=8
        )
    elif method_kind == "lime":
        interp = LimeExplainer(mdl, use_embeddings=True, n_samples=12, random_seed=0)
    else:
        interp = AvgEnsemble(
            mdl,
            [
                IntegratedGradients(mdl, use_embeddings=True, steps=4),
                DeepLift(mdl, use_embeddings=True),
                GIM(mdl, temperature=2.0),
            ],
        )
    out = evaluate_feature_recovery(
        mdl,
        get_dataloader(ds, batch_size=2, shuffle=False),
        interp,
        ks=(1, 2),
        use_abs=True,
        include_faithfulness=True,
        percentages=(20, 50),
        ablation_strategy=strategy,
        sample_filter=lambda probs, _kind: torch.where(
            probs >= 0.5,
            torch.full_like(probs, int(SampleClass.POSITIVE), dtype=torch.long),
            torch.full_like(probs, int(SampleClass.NEGATIVE), dtype=torch.long),
        ),
    )
    assert out["n_total_samples"] == 4 and out["n_evaluated_samples"] == 4
    assert out["n_faithfulness_samples"] == 4
    assert math.isfinite(out["comprehensiveness"]) and math.isfinite(out["sufficiency"])


class _LastSlotBiasInterpreter(BaseInterpreter):
    def attribute(self, **kwargs: Any) -> dict[str, Tensor]:
        key = next(k for k in kwargs if k != "target_class_idx")
        raw = kwargs[key]
        values = raw[1] if isinstance(raw, tuple) else raw
        base = torch.tensor([0.4, 0.8, 9.9], device=values.device)
        row = base[: values.shape[1]].unsqueeze(0).expand(values.shape[0], -1)
        while row.ndim < values.ndim:
            row = row.unsqueeze(-1).expand_as(values)
        return {key: row.clone()}


def test_optional_validity_masks_order_independent() -> None:
    sample_a = {
        "patient_id": "pa",
        "codes": ["C1", "C2"],
        "label": 1,
        "planted_feature_mask": torch.tensor([False, True]),
    }
    sample_b = {
        "patient_id": "pb",
        "codes": ["C1", "C2", "C9"],
        "codes_mask": torch.tensor([True, True, False]),
        "label": 0,
        "planted_feature_mask": torch.tensor([False, True, False]),
    }
    ds_ab = create_sample_dataset(
        [sample_a, sample_b], {"codes": "sequence"}, {"label": "binary"}
    )
    ds_ba = create_sample_dataset(
        [sample_b, sample_a], {"codes": "sequence"}, {"label": "binary"}
    )
    mdl = MLP(dataset=ds_ab, embedding_dim=8, hidden_dim=8)
    interp = _LastSlotBiasInterpreter(mdl)

    res_ab = evaluate_feature_recovery(
        mdl, get_dataloader(ds_ab, batch_size=2, shuffle=False), interp, ks=(1,)
    )
    res_ba = evaluate_feature_recovery(
        mdl, get_dataloader(ds_ba, batch_size=2, shuffle=False), interp, ks=(1,)
    )
    res_single = evaluate_feature_recovery(
        mdl, get_dataloader(ds_ab, batch_size=1, shuffle=False), interp, ks=(1,)
    )
    for res in (res_ab, res_ba, res_single):
        assert res["n_evaluated_samples"] == 2
        assert math.isclose(res["precision@1"], 1.0, abs_tol=1e-6)
        assert math.isclose(res["recall@1"], 1.0, abs_tol=1e-6)

    seen_batches: list[set[str]] = []
    res_fn = evaluate_feature_recovery(
        mdl,
        get_dataloader(ds_ab, batch_size=2, shuffle=False),
        interp,
        ks=(1,),
        valid_mask=lambda b: (seen_batches.append(set(b)) or b["codes_mask"]),
    )
    assert math.isclose(res_fn["precision@1"], 1.0, abs_tol=1e-6)
    assert all("planted_feature_mask" not in keys for keys in seen_batches)


@pytest.mark.parametrize("model_cls", [MLP, Transformer])
def test_moduledict_ragged_2d_tensor_projection(model_cls: type[BaseModel]) -> None:
    torch.manual_seed(3)
    is_mlp = model_cls is MLP
    rows = (
        [
            {
                "patient_id": "p0",
                "x": [0.4, 2.0, 0.1],
                "label": 1,
                "planted_feature_mask": torch.tensor([False, False, True]),
            },
            {
                "patient_id": "p1",
                "x": [0.1, 1.5],
                "label": 0,
                "planted_feature_mask": torch.tensor([False, True]),
            },
        ]
        if is_mlp
        else [
            {
                "patient_id": "p0",
                "x": [[0.4, 0.1], [2.0, 0.3], [0.1, 0.2]],
                "label": 1,
                "planted_feature_mask": torch.tensor([False, False, True]),
            },
            {
                "patient_id": "p1",
                "x": [[0.1, 0.2], [1.5, 0.4]],
                "label": 0,
                "planted_feature_mask": torch.tensor([False, True]),
            },
        ]
    )
    ds = create_sample_dataset(rows, {"x": "tensor"}, {"label": "binary"})
    mdl = (
        MLP(dataset=ds, embedding_dim=8, hidden_dim=8)
        if is_mlp
        else Transformer(dataset=ds, embedding_dim=8, heads=2, num_layers=1)
    )
    shap_interp = ShapExplainer(
        mdl, use_embeddings=True, n_background_samples=2, max_coalitions=6
    )
    out_shap = evaluate_feature_recovery(
        mdl,
        get_dataloader(ds, batch_size=2, shuffle=False),
        shap_interp,
        ks=(1,),
        include_faithfulness=True,
        percentages=(50,),
        ablation_strategy="mean",
        sample_filter=threshold_sample_filter(0.0),
    )
    assert out_shap["n_evaluated_samples"] == 2
    assert math.isfinite(out_shap["comprehensiveness"])

    out_mask = evaluate_feature_recovery(
        mdl,
        get_dataloader(ds, batch_size=2, shuffle=False),
        _LastSlotBiasInterpreter(mdl),
        ks=(1,),
    )
    assert math.isclose(out_mask["precision@1"], 1.0, abs_tol=1e-6)


class _FirstCoordModel(BaseModel):
    def __init__(self, dataset: Any) -> None:
        super().__init__(dataset=dataset)
        self.anchor = nn.Parameter(torch.zeros(1))

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        x = kwargs["x"]
        logits = x[:, :1] + self.anchor * 0.0
        return {"logit": logits, "y_prob": torch.sigmoid(logits)}


class _FirstCoordInterpreter(BaseInterpreter):
    def attribute(self, **kwargs: Any) -> dict[str, Tensor]:
        x = kwargs["x"]
        scores = torch.zeros_like(x)
        scores[:, 0] = 10.0
        scores[:, 1] = 1.0
        return {"x": scores}


def test_coordinate_wise_valid_mean_ablation() -> None:
    rows = [
        {"patient_id": "p0", "x": [1.0, 100.0], "label": 1},
        {"patient_id": "p1", "x": [0.0, 100.0], "label": 0},
    ]
    ds = create_sample_dataset(rows, {"x": "tensor"}, {"label": "binary"})
    mdl = _FirstCoordModel(ds)
    batch = {
        "x": torch.tensor([[1.0, 100.0], [0.0, 100.0]]),
        "valid_col": torch.tensor([[True, True], [False, True]]),
        "planted_feature_mask": torch.tensor([[True, False], [False, True]]),
    }
    res = evaluate_feature_recovery(
        mdl,
        [batch],
        _FirstCoordInterpreter(mdl),
        ks=(1,),
        valid_mask="valid_col",
        include_faithfulness=True,
        percentages=(50,),
        ablation_strategy="mean",
    )
    assert math.isclose(res["comprehensiveness@50"], 0.0, abs_tol=1e-6)


def test_stagenet_tuples_and_multiclass_targets() -> None:
    torch.manual_seed(5)
    visits = [["C1"], ["C2", "C3"], ["C1"]]
    gt_full = torch.tensor([[True, False], [False, True], [False, False]])
    rows = [
        {
            "patient_id": f"ps{i}",
            "codes": ([0.0, 1.0, 2.0][: 2 + (i % 2)], visits[: 2 + (i % 2)]),
            "label": f"cls_{i % 3}",
            "planted_feature_mask": gt_full[: 2 + (i % 2)],
        }
        for i in range(3)
    ]
    ds = create_sample_dataset(rows, {"codes": "stagenet"}, {"label": "multiclass"})
    mdl = StageNet(dataset=ds, embedding_dim=8, chunk_size=4, levels=2)
    interp = IntegratedGradients(mdl, use_embeddings=True, steps=3)
    base_batches = list(get_dataloader(ds, batch_size=3, shuffle=False))
    base_batches[0]["target_class_idx"] = torch.tensor([0, 1, 2])
    out = evaluate_feature_recovery(
        mdl,
        base_batches,
        interp,
        ks=(1,),
        include_faithfulness=True,
        percentages=(100,),
        mask_ranks={"codes": 3},
    )
    assert out["n_total_samples"] == 3 and math.isfinite(out["comprehensiveness"])


class _SymmetricSumModel(BaseModel):
    def __init__(self, dataset: Any, bias: float) -> None:
        super().__init__(dataset=dataset)
        self.bias = nn.Parameter(torch.tensor([bias], dtype=torch.float32))

    def forward(self, **kwargs: Any) -> dict[str, Tensor]:
        logits = kwargs["x"].sum(dim=1, keepdim=True) + self.bias
        return {"logit": logits, "y_prob": torch.sigmoid(logits)}


class _ConstantInterpreter(BaseInterpreter):
    def __init__(self, model: BaseModel, val: float = 0.0) -> None:
        super().__init__(model)
        self.val = val

    def attribute(self, **kwargs: Any) -> dict[str, Tensor]:
        return {"x": torch.full_like(kwargs["x"], self.val)}


@pytest.mark.parametrize(
    ("length", "pos_sets", "bias", "pct"),
    [
        (4, [(0,), (1,), (2,), (3,)], -1.0, 25.0),
        (4, [(0, 1), (0, 2), (1, 3), (2, 3)], -3.0, 50.0),
        (37, [(0,), (18,), (36,)], -1.0, 25.0),
    ],
)
def test_constant_attributions_position_invariant(
    length: int, pos_sets: list[tuple[int, ...]], bias: float, pct: float
) -> None:
    rows = [
        {"patient_id": "p0", "x": [0.0] * length, "label": 1},
        {"patient_id": "p1", "x": [0.0] * length, "label": 0},
    ]
    ds = create_sample_dataset(rows, {"x": "tensor"}, {"label": "binary"})
    mdl = _SymmetricSumModel(ds, bias=bias)
    interp = _ConstantInterpreter(mdl, val=0.0)
    comp_vals: list[float] = []
    suff_vals: list[float] = []
    rec_vals: list[float] = []
    for active_pos in pos_sets:
        vec = torch.zeros(1, length, dtype=torch.float32)
        gt = torch.zeros(1, length, dtype=torch.bool)
        for idx in active_pos:
            vec[0, idx] = 2.0
            gt[0, idx] = True
        out = evaluate_feature_recovery(
            mdl,
            [{"x": vec, "planted_feature_mask": gt}],
            interp,
            ks=(len(active_pos),),
            include_faithfulness=True,
            percentages=(pct,),
        )
        comp_vals.append(out["comprehensiveness"])
        suff_vals.append(out["sufficiency"])
        rec_vals.append(out[f"recall@{len(active_pos)}"])
    assert comp_vals[0] > 0.0
    for val in comp_vals[1:]:
        assert math.isclose(val, comp_vals[0], abs_tol=1e-6)
    for val in suff_vals[1:]:
        assert math.isclose(val, suff_vals[0], abs_tol=1e-6)
    for val in rec_vals[1:]:
        assert math.isclose(val, rec_vals[0], abs_tol=1e-6)


def test_perturbation_ensemble_trims_ragged_padding() -> None:
    torch.manual_seed(11)
    rows = [
        {
            "patient_id": "p0",
            "codes": ["C1", "C2"],
            "label": 1,
            "planted_feature_mask": torch.tensor([False, True]),
        },
        {
            "patient_id": "p1",
            "codes": ["C1", "C2", "C3", "C4"],
            "label": 0,
            "planted_feature_mask": torch.tensor([False, False, False, True]),
        },
    ]
    ds = create_sample_dataset(rows, {"codes": "sequence"}, {"label": "binary"})
    mdl = Transformer(dataset=ds, embedding_dim=8, heads=2, num_layers=1)
    shap_exp = ShapExplainer(
        mdl, use_embeddings=True, n_background_samples=2, max_coalitions=6
    )
    seen_widths: list[int] = []
    orig_attr = shap_exp.attribute
    shap_exp.attribute = lambda **kw: (  # type: ignore[method-assign]
        seen_widths.append(int(kw["codes"].shape[1])) or orig_attr(**kw)
    )
    ens = AvgEnsemble(
        mdl,
        [
            shap_exp,
            IntegratedGradients(mdl, use_embeddings=True, steps=2),
            DeepLift(mdl, use_embeddings=True),
        ],
    )
    res = evaluate_feature_recovery(
        mdl, get_dataloader(ds, batch_size=2, shuffle=False), ens, ks=(1,)
    )
    assert seen_widths == [2, 4]
    assert res["n_evaluated_samples"] == 2
