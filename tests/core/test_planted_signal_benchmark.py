# Author: Yuzhe Zhao
from __future__ import annotations

import importlib
import importlib.util
import json
import re
import runpy
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import Any, ClassVar

import polars as pl
import pytest
import torch
from sklearn.metrics import roc_auc_score

import pyhealth.benchmarks as pb
import pyhealth.benchmarks.planted_signal as psb_mod
import pyhealth.datasets as pd_ds
import pyhealth.metrics.interpretability.feature_recovery as fr_mod
import pyhealth.tasks.planted_signal as ps_mod
from pyhealth.benchmarks import build_interpreter
from pyhealth.data import Patient
from pyhealth.datasets import PatientSplit, get_dataloader
from pyhealth.datasets.sample_dataset import SampleBuilder
from pyhealth.interpret.api import Interpretable
from pyhealth.interpret.methods import BaseInterpreter
from pyhealth.models import MLP, BaseModel, Transformer
from pyhealth.tasks import (
    PLANTED_SIGNAL_COMPLEXITIES,
    PlantedSignalTask,
    TaskCard,
    create_planted_signal_dataset,
    generate_planted_signal_ehr,
)
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

OPAQUE_RE = re.compile(r"^C\d{3,}$")
REL_DIR = "synthetic_planted_signal/planted_signal_single"
CLI_PATH = (
    Path(__file__).parents[2] / "examples/interpretability/planted_signal_benchmark.py"
)
_SPEC = importlib.util.spec_from_file_location("planted_cli", CLI_PATH)
assert _SPEC is not None and _SPEC.loader is not None
CLI = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(CLI)


def make_spec(
    sid: str, target: Any = None, ver: str | None = None, **params: Any
) -> dict[str, Any]:
    out = {k: v for k, v in (("id", sid), ("target", target), ("version", ver)) if v}
    return {**out, "params": params} if params else out


MLP_SPECS = [make_spec("mlp", embedding_dim=8, hidden_dim=8)]


def make_bench(*methods: Any, **kw: Any) -> pb.PlantedSignalBenchmark:
    cfg: dict[str, Any] = {
        "complexities": ("single",),
        "models": MLP_SPECS,
        "n_patients": 24,
        "seq_len_range": (5, 6),
        "vocab_size": 8,
        "seeds": (42,),
        "training": {"epochs": 1, "batch_size": 12},
        "ks": (1, 2),
        "include_faithfulness": False,
        **kw,
    }
    if methods:
        cfg["methods"] = list(methods)
    return pb.PlantedSignalBenchmark(**cfg)


def make_env(
    cache_dir: Path, out_dir: Path | None = None, device: str = "cpu"
) -> dict[str, Any]:
    paths = {"cache_dir": str(cache_dir)}
    if out_dir is not None:
        paths["output_dir"] = str(out_dir)
    return {"compute": {"device": device}, "dev": False, "paths": paths}


def res_file(out_dir: Path, mid: str) -> Path:
    return out_dir / REL_DIR / f"mlp__{mid}" / "result.json"


def _mutate_model(model: BaseModel) -> None:
    for p in model.parameters():
        p.data.add_(100.0)
    model.train()
    if hasattr(model, "set_attention_hooks"):
        model.set_attention_hooks(True)
    model.register_forward_hook(lambda _m, _i, o: {**o, "logit": o["logit"] + 99.0})


class ProbeInterpreter(BaseInterpreter):
    violations: ClassVar[list[Any]] = []
    seen_keys: ClassVar[list[set[str]]] = []

    def _check(self, model: BaseModel) -> None:
        banned = ("samples", "patient_to_index", "__getitem__")
        for mod in (model, model.get_embedding_model(), *model.modules()):
            ds = getattr(mod, "dataset", None)
            if ds is not None and (
                any(hasattr(ds, a) for a in banned)
                or (ds.dataset_name, ds.task_name) != ("DatasetView", "TaskView")
            ):
                self.violations.append(ds)

    def __init__(
        self,
        model: BaseModel,
        scale: float | None = None,
        pos: int = 0,
        fail: bool = False,
        mut_init: bool = False,
        mut_run: bool = False,
        audit: bool = False,
        **_kw: Any,
    ) -> None:
        super().__init__(model)
        self.scale, self.pos, self.audit = scale, pos, audit
        self.fail, self.mut_run = fail, mut_run
        if audit:
            self._check(model)
            for tok in model.dataset.input_processors["codes"].code_vocab:
                if not tok.startswith("<") and not OPAQUE_RE.match(tok):
                    self.violations.append(tok)
        if mut_init:
            _mutate_model(model)

    def attribute(self, **data: Any) -> dict[str, torch.Tensor]:
        if self.audit:
            self._check(self.model)
            self.seen_keys.append(set(data))
        if self.mut_run:
            scores = (data["codes"] != 0).to(torch.float32)
            data["codes"].zero_()
            _mutate_model(self.model)
            if self.fail:
                raise RuntimeError("mutated")
            return {"codes": scores}
        if self.fail:
            raise RuntimeError("boom")
        if self.scale is not None:
            ref = lambda k: data[k][0] if isinstance(data[k], tuple) else data[k]
            return {
                k: torch.full_like(ref(k), float(self.scale), dtype=torch.float32)
                for k in self.model.feature_keys
            }
        sc = torch.zeros_like(data["codes"], dtype=torch.float32)
        sc[:, self.pos] = 10.0
        return {"codes": sc}


class NonInterpretableModel(BaseModel):
    def __init__(self, dataset: Any) -> None:
        super().__init__(dataset=dataset)
        self.bias = torch.nn.Parameter(torch.zeros(1))

    def forward(self, **kw: Any) -> dict[str, torch.Tensor]:
        codes = kw["codes"][0] if isinstance(kw["codes"], tuple) else kw["codes"]
        logits = self.bias.expand(codes.shape[0], 1)
        return {"logit": logits, "y_prob": torch.sigmoid(logits)}


class NoEmbeddingModel(NonInterpretableModel, Interpretable):
    def get_embedding_model(self) -> None:
        return None

    forward_from_embedding = NonInterpretableModel.forward


def _patient(codes: list[str | None], pos: list[str], labels: list[str]) -> Patient:
    n = len(codes)
    return Patient(
        "px",
        pl.DataFrame(
            {
                "event_type": ["events"] * n,
                "timestamp": [datetime(2024, 1, i + 1) for i in range(n)],
                "events/visit_id": [f"v{i}" for i in range(n)],
                "events/codes": codes,
                "events/planted_positions": pos,
                "events/label": labels,
            }
        ),
    )


def test_cohorts_and_leakage(tmp_path: Path) -> None:
    assert PLANTED_SIGNAL_COMPLEXITIES == ("single", "conjunctive", "temporal_order")
    assert pb.PLANTED_SIGNAL_SEEDS == (42, 1337, 2024)
    assert pb.PLANTED_SIGNAL_KS == (1, 2, 3, 5)
    assert pb.PLANTED_SIGNAL_PERCENTAGES == (1, 5, 10, 20, 50)
    for comp in PLANTED_SIGNAL_COMPLEXITIES:
        out = generate_planted_signal_ehr(tmp_path / comp, comp, 48, (6, 8), 8, 42)
        for fname in ("config.yaml", "events.csv", "events.parquet"):
            assert (out / fname).is_file()
        csv_text = (out / "events.csv").read_text("utf-8")
        assert "SIG_" not in csv_text and "BG_" not in csv_text
        task = PlantedSignalTask(comp)
        card = task.task_card()
        assert isinstance(card, TaskCard) and comp in task.task_name
        assert "codes" in card.to_dict()["features"]
        base_ds = pd_ds.BaseDataset(
            str(out),
            ["events"],
            "PlantedSignalEHR",
            str(out / "config.yaml"),
            cache_dir=str(tmp_path / f"c_{comp}"),
            num_workers=1,
        )
        samples = base_ds.set_task(task)
        assert len(samples) == 48
        assert sum(int(s["label"].item()) for s in samples) == 24
        vocab = samples.input_processors["codes"].code_vocab
        assert all(t.startswith("<") or OPAQUE_RE.match(t) for t in vocab)
        exp_pos = 1 if comp == "single" else 2
        sig_ids: set[int] = set()
        for s in samples:
            lbl = int(s["label"].item())
            mask = s["planted_feature_mask"]
            assert int(mask.sum().item()) == (exp_pos if lbl == 1 else 0)
            if lbl == 1:
                sig_ids.update(int(x) for x in s["codes"][mask].tolist())
                if comp == "temporal_order":
                    assert bool(mask[0].item()) is True
        negs = [s["codes"].tolist() for s in samples if int(s["label"].item()) == 0]
        if comp == "conjunctive":
            assert len({frozenset(c) & sig_ids for c in negs}) == 3
        elif comp == "temporal_order":
            onset_ids = {
                int(s["codes"][0].item()) for s in samples if int(s["label"].item())
            }
            assert len(onset_ids) == 1
            s0 = next(iter(onset_ids))
            s1 = next(iter(sig_ids - onset_ids))
            buckets = {
                (c[0] == s1 and s0 in c[1:], c[0] == s0, s1 in c[1:]) for c in negs
            }
            assert len(buckets) >= 4
        other = "conjunctive" if comp == "single" else "single"
        with pytest.raises(ValueError, match="complexity"):
            base_ds.set_task(PlantedSignalTask(other))

    assert len(create_planted_signal_dataset("single", 16, (5, 6), 6, 42)) == 16
    sp_cfg = PatientSplit((0.6, 0.2, 0.2), seed=42)
    splits = create_planted_signal_dataset("conjunctive", 30, (5, 7), 8, 42, sp_cfg)
    assert isinstance(splits, tuple)
    assert pb.check_patient_overlap(
        {f"p{i}": ds.patient_to_index for i, ds in enumerate(splits)}
    ).passed
    proc = splits[0].input_processors["codes"]
    assert proc.process(["C9999"]).tolist() == [proc.code_vocab["<unk>"]]
    raw = ps_mod._build_records("conjunctive", 30, (5, 7), 8, 42)
    sb = SampleBuilder({"codes": "sequence"}, {"label": "binary"})
    sb.fit(raw, split=sp_cfg)
    assert sb.split_indices is not None
    assert pb.check_processor_fit(raw, sb.split_indices[0].tolist(), sb).passed
    kept = PlantedSignalTask("single")(
        _patient(["|", "C001|C002"], ["none", "1"], ["0", "1"])
    )
    assert [row["visit_id"] for row in kept] == ["v1"]


@pytest.mark.parametrize(
    ("kind", "args", "err"),
    [
        ("gen", ("bad",), ValueError),
        ("gen", ("single", True), TypeError),
        ("gen", ("single", 1), ValueError),
        ("gen", ("single", 8, "45"), ValueError),
        ("gen", ("single", 8, (1, 4)), ValueError),
        ("gen", ("single", 8, (5, 4)), ValueError),
        ("gen", ("single", 8, (4, 5), 1), ValueError),
        ("task", ("single", "C001|C002", "5", "1"), ValueError),
        ("task", ("conjunctive", "C001|C002", "0|0", "1"), ValueError),
        ("task", ("single", "C001|C002", "0", "2"), ValueError),
        ("task", ("single", "C001|C002", "0", "0"), ValueError),
        ("task", ("single", "C001|C002", "none", "1"), ValueError),
        ("task", ("temporal_order", "C001|C002|C003", "1|2", "1"), ValueError),
        ("bench", (["random"], {"complexities": ()}), ValueError),
        ("bench", (["random"], {"complexities": ("bad",)}), ValueError),
        ("bench", (["random"], {"complexities": ("single", "single")}), ValueError),
        ("bench", (["random"], {"models": ()}), ValueError),
        ("raw", {"methods": ()}, ValueError),
        ("bench", (["random"], {"models": ("mlp", "mlp")}), ValueError),
        ("bench", (["random", "random"], {}), ValueError),
        ("bench", (["random"], {"models": ("bad_model",)}), ValueError),
        ("bench", (["random"], {"models": [123]}), TypeError),
        ("bench", (["random"], {"models": [{"target": MLP}]}), ValueError),
        ("bench", (["random"], {"models": [{"id": "missing"}]}), ValueError),
        ("method", "bad__id", ValueError),
        ("method", "patient_1", ValueError),
        ("method", "..", ValueError),
        ("bench", (["random"], {"seeds": (True,)}), TypeError),
        ("bench", (["random"], {"seeds": (42, 42)}), ValueError),
    ],
)
def test_validation_errors(
    tmp_path: Path, kind: str, args: Any, err: type[Exception]
) -> None:
    with pytest.raises(err):
        if kind == "gen":
            generate_planted_signal_ehr(tmp_path / "err", *args)
        elif kind == "task":
            PlantedSignalTask(args[0])(_patient([args[1]], [args[2]], [args[3]]))
        elif kind == "raw":
            pb.PlantedSignalBenchmark(**args)
        elif kind == "method":
            make_bench(make_spec(args, ProbeInterpreter))
        else:
            make_bench(*args[0], **args[1])


def test_presets_ixg_and_temporal_separation() -> None:
    assert len(pb.PlantedSignalBenchmark().run_configs) == 6 * len(
        pb.DEFAULT_INTERPRETER_SPECS
    )
    dev_bench = make_bench("random", env={"dev": True})
    ev0 = next(iter(dev_bench.run_configs))
    assert dev_bench.name == "planted_signal"
    assert "/dev/synthetic_planted_signal/" in (
        dev_bench.run_output_dir(ev0, Path("o")).as_posix()
    )
    bad_ev = pb.Evaluation(
        {"complexity": "bad", "model_id": "mlp", "method_id": "random", "version": "v1"}
    )
    with pytest.raises(ValueError, match="complexity"):
        dev_bench.run_output_dir(bad_ev, Path("o"))
    with pytest.raises(ValueError, match="Unknown"):
        dev_bench.evaluate([bad_ev])

    ds = create_planted_signal_dataset("single", 12, (4, 5), 6, 42)
    batch = next(iter(get_dataloader(ds, 4)))
    mlp_m = MLP(ds, embedding_dim=8, hidden_dim=8).eval()
    tr_m = Transformer(ds, embedding_dim=8, heads=2, num_layers=1).eval()
    fast_ov: dict[str, Any] = {
        "shap": make_spec("shap", n_background_samples=4, max_coalitions=8),
        "lime": make_spec("lime", n_samples=10),
    }
    for mdl in (mlp_m, tr_m):
        for sid in pb.DEFAULT_INTERPRETER_SPECS:
            interp = build_interpreter(fast_ov.get(sid, sid), mdl)
            sc = interp.attribute(**batch)["codes"]
            assert sc.shape == batch["codes"].shape and torch.isfinite(sc).all()

    assert build_interpreter(
        {"target": ProbeInterpreter, "params": {"scale": 1.0}}, mlp_m
    )
    ig = build_interpreter(
        {
            "target": "pyhealth.interpret.methods.IntegratedGradients",
            "params": {"steps": 4},
        },
        mlp_m,
    )
    assert ig.use_embeddings is True
    experts = [
        build_interpreter(name, mlp_m)
        for name in ("random", "deeplift", "input_x_gradient")
    ]
    ens = build_interpreter(make_spec("avg_ensemble", experts=experts), mlp_m)
    assert ens.attribute(**batch)["codes"].shape == batch["codes"].shape
    with pytest.raises(ValueError, match="different model"):
        wrong_experts = [*experts[:2], build_interpreter("random", tr_m)]
        build_interpreter(make_spec("avg_ensemble", experts=wrong_experts), mlp_m)
    with pytest.raises(ValueError, match="Cyclic"):
        make_bench(make_spec("avg_ensemble", interpreters=["avg_ensemble"]))
    with pytest.raises(TypeError):
        build_interpreter({"target": 123}, mlp_m)
    with pytest.raises(TypeError, match="BaseInterpreter"):
        build_interpreter(make_spec("bad_ret", lambda _m: "bad"), mlp_m)

    with pytest.raises(TypeError, match="Interpretable"):
        pb.InputXGradient(NonInterpretableModel(ds)).attribute(**batch)
    with pytest.raises(ValueError, match="embedding"):
        pb.InputXGradient(NoEmbeddingModel(ds)).attribute(**batch)
    ixg_mlp = pb.InputXGradient(mlp_m)
    assert torch.allclose(
        ixg_mlp.attribute(**batch)["codes"],
        ixg_mlp.attribute(codes=(batch["codes"], batch["codes"] != 0))["codes"],
    )

    mc_rows = [
        {"patient_id": f"p{i}", "visits": [["C1", "C2"], ["C3"]], "label": f"c{i % 3}"}
        for i in range(6)
    ]
    mc_ds = pd_ds.create_sample_dataset(
        mc_rows, {"visits": "nested_sequence"}, {"label": "multiclass"}
    )
    mc_b = next(iter(get_dataloader(mc_ds, 3)))
    mc_ixg = pb.InputXGradient(MLP(mc_ds, embedding_dim=8, hidden_dim=8).eval())
    for tidx in (None, 1, torch.tensor([0, 2, 1])):
        out_v = mc_ixg.attribute(**mc_b, target_class_idx=tidx)["visits"]
        assert out_v.shape == mc_b["visits"].shape
    for bad_idx, err in ((True, TypeError), (1.5, TypeError), (-1, ValueError)):
        with pytest.raises(err):
            mc_ixg.attribute(**mc_b, target_class_idx=bad_idx)

    cont_rows = [
        {"patient_id": f"q{i}", "x": [1.0, float(i), -0.5], "label": i % 2}
        for i in range(4)
    ]
    cont_ds = pd_ds.create_sample_dataset(
        cont_rows, {"x": "tensor"}, {"label": "binary"}
    )
    cont_b = next(iter(get_dataloader(cont_ds, 4)))
    cont_tr = Transformer(cont_ds, embedding_dim=8, heads=2, num_layers=1).eval()
    x_leaf = cont_b["x"].detach().clone().requires_grad_(True)
    grad_x = torch.autograd.grad(cont_tr(x=x_leaf)["logit"].squeeze(-1).sum(), x_leaf)[
        0
    ]
    assert torch.allclose(
        pb.InputXGradient(cont_tr).attribute(**cont_b)["x"], grad_x * x_leaf, atol=1e-6
    )


def test_temporal_blinding_isolation_and_rng() -> None:
    set_seed(42)
    t_splits = create_planted_signal_dataset(
        "temporal_order", 160, (6, 6), 8, 42, PatientSplit((0.7, 0.15, 0.15), seed=42)
    )
    assert isinstance(t_splits, tuple)
    pos_s = [s for s in t_splits[2] if int(s["label"].item()) == 1]
    pos_c = torch.stack([s["codes"] for s in pos_s])
    pair_x = torch.cat([pos_c, pos_c.flip(1)], dim=0)
    pair_y = [1] * len(pos_s) + [0] * len(pos_s)
    swap_aucs, test_aucs, pair_p = {}, {}, {}
    for key, mdl in (
        ("mlp", MLP(t_splits[0], embedding_dim=16, hidden_dim=16)),
        ("tr", Transformer(t_splits[0], embedding_dim=16, heads=2, dropout=0.0)),
    ):
        set_seed(42)
        tr = Trainer(model=mdl, metrics=["roc_auc"], device="cpu", enable_logging=False)
        tr.train(
            get_dataloader(t_splits[0], 32, True, seed=42),
            get_dataloader(t_splits[1], 32),
            epochs=10,
            optimizer_params={"lr": 5e-3},
        )
        test_aucs[key] = float(tr.evaluate(get_dataloader(t_splits[2], 32))["roc_auc"])
        pair_p[key] = mdl.eval()(codes=pair_x)["y_prob"].detach().squeeze(-1)
        swap_aucs[key] = float(roc_auc_score(pair_y, pair_p[key].numpy()))
    n_p = len(pos_s)
    assert torch.allclose(pair_p["mlp"][:n_p], pair_p["mlp"][n_p:], atol=1e-6)
    assert abs(swap_aucs["mlp"] - 0.5) < 0.05 and swap_aucs["tr"] >= 0.90
    assert test_aucs["tr"] >= 0.85 and test_aucs["tr"] - test_aucs["mlp"] >= 0.10

    ProbeInterpreter.violations.clear()
    ProbeInterpreter.seen_keys.clear()
    rand_target = "pyhealth.interpret.methods.RandomBaseline"
    bench = make_bench(
        make_spec("audit", ProbeInterpreter, scale=1.0, audit=True),
        make_spec("pos0", ProbeInterpreter, pos=0),
        make_spec("mut_init", ProbeInterpreter, pos=0, mut_init=True),
        make_spec("mut_fail", ProbeInterpreter, mut_run=True, fail=True),
        make_spec("mut_ok", ProbeInterpreter, mut_run=True),
        make_spec("rand_a", rand_target, random_seed=None),
        make_spec("rand_b", rand_target, random_seed=None),
        make_spec("pos0_after", ProbeInterpreter, pos=0),
        complexities=("temporal_order",),
        models=[make_spec("tr", Transformer, embedding_dim=8, heads=2, dropout=0.0)],
        seeds=(42, 1337),
        include_faithfulness=True,
        percentages=(25, 50),
    )
    by_method = {ev.params["method_id"]: res for ev, res in bench.run().items()}
    assert not ProbeInterpreter.violations
    assert set().union(*ProbeInterpreter.seen_keys) == {"codes"}
    assert by_method["mut_fail"].status == "failed"
    assert by_method["mut_ok"].status == "success"
    assert abs(by_method["pos0"].metrics["recall@1"]["mean"] - 0.5) < 1e-6
    for mkey in ("roc_auc", "precision@1", "recall@1", "comprehensiveness"):
        assert by_method["pos0"].metrics[mkey] == by_method["pos0_after"].metrics[mkey]
        assert by_method["rand_a"].metrics[mkey] == by_method["rand_b"].metrics[mkey]

    raw_m = MLP(t_splits[0], embedding_dim=8, hidden_dim=8).eval()
    seen_models: list[Any] = []
    orig_eval = fr_mod.evaluate_feature_recovery
    fr_mod.evaluate_feature_recovery = lambda model, dataloader, interpreter, **kw: (
        seen_models.extend([model, interpreter.model])
        or orig_eval(model=model, dataloader=dataloader, interpreter=interpreter, **kw)
    )
    try:
        bench._eval_seed(raw_m, bench.methods[0], t_splits[2], bench.models[0], 42)
    finally:
        fr_mod.evaluate_feature_recovery = orig_eval
    assert len({id(raw_m), id(seen_models[0]), id(seen_models[1])}) == 3


def test_caching_cli_and_nan_seeds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert ps_mod._SIGNAL_COUNTS["conjunctive"] == 2
    cache_dir, output_dir = tmp_path / "cache", tmp_path / "out"
    env, cache_only_env = make_env(cache_dir, output_dir), make_env(cache_dir)
    ok_spec = make_spec(
        "ok", ProbeInterpreter, "mimic_9", pos=0, patient_note="secret"
    )
    model_specs = [make_spec("mlp", embedding_dim=8, hidden_dim=8, activation="relu")]
    bad_spec = make_spec("bad", ProbeInterpreter, fail=True)
    first_bench = make_bench(ok_spec, bad_spec, models=model_specs, env=env)
    first_results = first_bench.run()
    assert first_bench.model_train_counts == {("single", "mlp", 42): 1}
    assert sum(res.status == "success" for res in first_results.values()) == 1
    ok_path = res_file(output_dir, "ok")
    raw_json = ok_path.read_text("utf-8")
    assert "secret" not in raw_json and "mimic_9" not in raw_json
    assert "redacted-" in raw_json
    doc = json.loads(raw_json)
    assert doc["metadata"]["config"]["method"]["redacted_param_count"] == 1
    assert res_file(output_dir, "bad").is_file()

    second_bench = make_bench(ok_spec, models=model_specs, env=env)
    eval_ok = next(iter(second_bench.run_configs))
    assert second_bench.run()[eval_ok].status == "success"
    assert second_bench.model_train_counts == {}
    gpu_bench = make_bench(
        ok_spec, models=model_specs, env=make_env(cache_dir, output_dir, "cuda:0")
    )
    assert gpu_bench.saved(next(iter(gpu_bench.run_configs)), output_dir) is None
    for override in (
        {"git_commit": "0" * 40},
        {"metrics": {**doc["metrics"], "precision@1": {"mean": None, "std": 0.1}}},
    ):
        ok_path.write_text(json.dumps({**doc, **override}), "utf-8")
        assert second_bench.saved(eval_ok, output_dir) is None

    assert psb_mod._hash_json((1, 2)) != psb_mod._hash_json([1, 2])
    assert psb_mod._hash_json({1: Path("a/b"), "x": float("nan")})

    def _state_hash(bench_obj: pb.PlantedSignalBenchmark) -> str:
        first_eval = next(iter(bench_obj.run_configs))
        return psb_mod._hash_json(bench_obj._state(first_eval)[0], is_canonical=True)

    ens_default = make_bench(
        make_spec("avg_ensemble", interpreters=["random", "gim", "ig"])
    )
    ens_custom = make_bench(
        make_spec(
            "avg_ensemble", interpreters=["random", "gim", make_spec("ig", steps=4)]
        )
    )
    assert _state_hash(ens_default) != _state_hash(ens_custom)
    base_hash = _state_hash(second_bench)
    monkeypatch.setattr(psb_mod, "_EVAL_VER", 99)
    assert _state_hash(second_bench) != base_hash

    local_bench = make_bench(
        make_spec("loc", partial(ProbeInterpreter, pos=0)), env=env
    )
    local_eval = next(iter(local_bench.run_configs))
    assert local_bench._state(local_eval)[1] is False
    local_bench.run()
    assert local_bench.saved(local_eval, output_dir) is None

    site_dir = tmp_path / "site_pkgs"
    dist = site_dir / "ext_ip-0.1.0.dist-info"
    dist.mkdir(parents=True)
    (dist / "top_level.txt").write_text("ext_ip\n", "utf-8")
    meta_header = "Metadata-Version: 2.1\nName: ext_ip\nVersion: "
    (dist / "METADATA").write_text(f"{meta_header}0.1.0\n", "utf-8")
    module_path = site_dir / "ext_ip.py"
    module_path.write_text(
        "from pyhealth.interpret.methods import BaseInterpreter\n"
        "class Ext(BaseInterpreter):\n"
        "    def attribute(self, **d): return {'codes': d['codes'].float()}\n",
        "utf-8",
    )
    monkeypatch.syspath_prepend(str(site_dir))
    importlib.invalidate_caches()
    ext_mod = importlib.import_module("ext_ip")
    fp0 = psb_mod._fingerprint_target(ext_mod.Ext)
    (dist / "METADATA").write_text(f"{meta_header}0.2.0\n", "utf-8")
    fp1 = psb_mod._fingerprint_target(ext_mod.Ext)
    module_path.write_text(module_path.read_text("utf-8") + "\nX = 2\n", "utf-8")
    ext_mod = importlib.reload(ext_mod)
    fp2 = psb_mod._fingerprint_target(ext_mod.Ext)
    assert fp0[1] and fp0 != fp1 and fp1 != fp2
    assert psb_mod._const_sig(frozenset({"b", "a"})) == ["'a'", "'b'"]
    assert "0x" not in repr(psb_mod._const_sig((lambda x: lambda y: x + y).__code__))
    shutil.rmtree(output_dir)

    def _load_cohort(_idx: int) -> str:
        return make_bench("random")._cohort(cache_dir, "single", {})[0]

    with ThreadPoolExecutor(2) as pool:
        cohort_ids = list(pool.map(_load_cohort, (0, 1)))
    assert len(set(cohort_ids)) == 1

    bad_model_runs = make_bench(
        "random", models=[make_spec("badm", lambda dataset: "bad")], env=cache_only_env
    ).run()
    assert next(iter(bad_model_runs.values())).status == "failed"

    orig_eval = fr_mod.evaluate_feature_recovery
    calls = 0

    def _patched(**kw: Any) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {
            **orig_eval(**kw),
            "comprehensiveness": float("nan") if calls == 1 else 0.4,
        }

    monkeypatch.setattr(fr_mod, "evaluate_feature_recovery", _patched)
    nan_bench = make_bench(
        "random", seeds=(42, 1337), include_faithfulness=True, env=cache_only_env
    )
    nan_result = next(iter(nan_bench.run().values()))
    assert nan_result.status == "success"
    assert nan_result.metadata["valid_seed_counts"]["comprehensiveness"] == 1
    assert nan_result.metrics["comprehensiveness"] == {"mean": 0.4, "std": 0.0}
    assert nan_result.metadata["seeds"]["42"]["metrics"]["comprehensiveness"] is None

    monkeypatch.setattr(
        fr_mod,
        "evaluate_feature_recovery",
        lambda **kw: {**orig_eval(**kw), "n_evaluated_samples": 0},
    )
    zero_elig = make_bench("random", env=cache_only_env).run()
    assert next(iter(zero_elig.values())).status == "failed"
    monkeypatch.setattr(fr_mod, "evaluate_feature_recovery", orig_eval)

    assert CLI.summarize_git_commits({}) == "unknown"
    cli_args = (
        f"--complexities=single --models=mlp --methods=random --n-patients=24 "
        f"--seq-len-range=5,6 --vocab-size=8 --seeds=42 --epochs=1 --batch-size=12 "
        f"--ks=1,2 --percentages=12.5,50 --cache-dir={cache_dir} "
        f"--output-dir={output_dir}"
    ).split()
    cli_res = CLI.main(cli_args)
    assert all(r.status == "success" for r in cli_res.values())
    monkeypatch.setattr(sys, "argv", ["planted_cli", *cli_args, "--no-faithfulness"])
    with pytest.raises(SystemExit) as exc_info:
        runpy.run_path(str(CLI_PATH), run_name="__main__")
    assert exc_info.value.code == 0
