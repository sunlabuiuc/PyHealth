# Author: Yuzhe Zhao
"""Planted-signal interpretability benchmark for PyHealth."""

from __future__ import annotations

import contextlib
import gc
import hashlib
import importlib.metadata as importlib_metadata
import inspect
import itertools
import json
import logging
import math
import re
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

import torch
from filelock import FileLock
from torch import Tensor

from ..datasets import BaseDataset, PatientSplit, get_dataloader
from ..interpret.api import Interpretable
from ..interpret.methods.base_ensemble import BaseInterpreterEnsemble
from ..interpret.methods.base_interpreter import BaseInterpreter
from ..metrics.interpretability import feature_recovery
from ..tasks.planted_signal import (
    PLANTED_SIGNAL_COMPLEXITIES,
    PlantedSignalTask,
    generate_planted_signal_ehr,
)
from ..trainer import Trainer
from ..utils import set_seed
from ._serialization import _resolve
from .base import Benchmark, Evaluation, Result
from .model import _write_json, deep_merge, summarize

if TYPE_CHECKING:
    from ..models import BaseModel

_SpecInput = Mapping[str, Any] | str
logger = logging.getLogger(__name__)

_SENSITIVE_RE = re.compile(
    r"patient|subject_id|hadm_id|stay_id|icustay|uniquepid|physionet|mimic|eicu",
    re.IGNORECASE,
)
_SAFE_ID_RE = re.compile(r"[A-Za-z0-9][\w.-]*", re.ASCII)
_SAFE_ACTIVATIONS = {"relu", "tanh", "sigmoid", "leaky_relu", "elu", "gelu"}
_SAFE_MONITORS = {"roc_auc", "pr_auc", "accuracy", "f1", "loss", "max", "min"}
_DEFAULT_ENSEMBLE_IDS = ("ig", "deeplift", "gim")
_COHORT_GEN_VER = 1
_EVAL_VER = 1

PLANTED_SIGNAL_SEEDS: tuple[int, ...] = (42, 1337, 2024)
PLANTED_SIGNAL_KS: tuple[int, ...] = (1, 2, 3, 5)
PLANTED_SIGNAL_PERCENTAGES: tuple[int, ...] = (1, 5, 10, 20, 50)


def _preset(spec_id: str, target: str, **params: Any) -> tuple[str, dict[str, Any]]:
    qual = target if "." in target else f"pyhealth.interpret.methods.{target}"
    return spec_id, {"id": spec_id, "target": qual, "params": params}


DEFAULT_MODEL_SPECS: Mapping[str, dict[str, Any]] = MappingProxyType(
    {
        "mlp": {
            "id": "mlp",
            "version": "v1",
            "target": "pyhealth.models.MLP",
            "params": {"embedding_dim": 32, "hidden_dim": 32, "n_layers": 2},
        },
        "transformer": {
            "id": "transformer",
            "version": "v1",
            "target": "pyhealth.models.Transformer",
            "params": {
                "embedding_dim": 32,
                "heads": 2,
                "dropout": 0.1,
                "num_layers": 2,
            },
        },
    }
)
DEFAULT_INTERPRETER_SPECS: Mapping[str, dict[str, Any]] = MappingProxyType(
    dict(
        [
            _preset("random", "RandomBaseline", random_seed=None),
            _preset("input_x_gradient", f"{__name__}.InputXGradient"),
            _preset("ig", "IntegratedGradients", use_embeddings=True, steps=20),
            _preset("deeplift", "DeepLift", use_embeddings=True),
            _preset("gim", "GIM", temperature=2.0),
            _preset("ig_gim", "IntegratedGradientGIM", temperature=2.0, steps=20),
            _preset(
                "shap",
                "ShapExplainer",
                use_embeddings=True,
                random_seed=None,
                n_background_samples=16,
                max_coalitions=64,
            ),
            _preset(
                "lime",
                "LimeExplainer",
                use_embeddings=True,
                n_samples=100,
                random_seed=None,
            ),
            _preset(
                "avg_ensemble",
                "AvgEnsemble",
                interpreters=list(_DEFAULT_ENSEMBLE_IDS),
            ),
        ]
    )
)
_DEFAULT_TRAINING: dict[str, Any] = {
    "batch_size": 32,
    "epochs": 15,
    "metrics": ["roc_auc", "pr_auc", "accuracy"],
    "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 3e-3}},
    "trainer": {"monitor": None, "load_best_model_at_last": False},
}


def _sha256(*parts: str | bytes) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(part.encode() if isinstance(part, str) else part)
    return digest.hexdigest()


def _is_num(val: Any) -> bool:
    return (
        isinstance(val, (int, float))
        and not isinstance(val, bool)
        and math.isfinite(val)
    )


def _is_seq(val: Any) -> bool:
    return isinstance(val, Sequence) and not isinstance(val, (str, bytes))


def _is_safe_id(val: Any) -> bool:
    return (
        isinstance(val, str)
        and bool(_SAFE_ID_RE.fullmatch(val))
        and ".." not in val
        and "__" not in val
        and not _SENSITIVE_RE.search(val)
    )


def _validate_id(val: Any, kind: str) -> str:
    if not _is_safe_id(val):
        raise ValueError(f"Invalid {kind} {val!r}.")
    return val


def _safe_ver(val: Any) -> str:
    return str(val) if _is_safe_id(val) else f"redacted-{_sha256(str(val))[:12]}"


class InputXGradient(BaseInterpreter):
    """Benchmark-local Input x Gradient baseline (https://arxiv.org/abs/1605.01713).

    Note:
        For general-purpose attribution explainers, see
        :mod:`pyhealth.interpret.methods`.

    Examples:
        >>> from pyhealth.benchmarks import InputXGradient
        >>> from pyhealth.datasets import get_dataloader
        >>> from pyhealth.models import MLP
        >>> from pyhealth.tasks import create_planted_signal_dataset
        >>> dataset = create_planted_signal_dataset("single", 8, seed=42)
        >>> batch = next(iter(get_dataloader(dataset, 2)))
        >>> scores = InputXGradient(MLP(dataset, 8, 8).eval()).attribute(**batch)
        >>> scores["codes"].shape == batch["codes"].shape
        True
    """

    def _select_logits(self, logits: Tensor, target_idx: Any) -> Tensor:
        if isinstance(target_idx, bool):
            raise TypeError("Invalid target_class_idx.")
        if logits.shape[-1] == 1:
            return logits.squeeze(-1)
        if target_idx is None:
            idx = logits.detach().argmax(dim=-1)
        else:
            idx = torch.as_tensor(target_idx, device=logits.device)
            if idx.dtype == torch.bool or idx.is_floating_point() or idx.is_complex():
                raise TypeError("Invalid target_class_idx.")
            idx = idx.to(torch.long)
            idx = idx.expand(len(logits)) if not idx.ndim else idx.reshape(len(logits))
            if bool((idx < 0).any()):
                raise ValueError("Invalid target_class_idx.")
        return logits.gather(1, idx.unsqueeze(1))

    def attribute(self, **data: Any) -> dict[str, Tensor]:
        """Computes gradient-times-input attributions for all ``model.feature_keys``."""
        model = self.model
        if not isinstance(model, Interpretable):
            raise TypeError("Model must implement Interpretable.")
        if (emb_model := model.get_embedding_model()) is None:
            raise ValueError("Model has no embedding module.")
        device = next(model.parameters()).device
        procs = model.dataset.input_processors
        token_keys = {key for key in model.feature_keys if procs[key].is_token()}
        fwd_inputs: dict[str, Any] = {}
        refs: dict[str, Tensor] = {}
        leaves: dict[str, Tensor] = {}
        for key in model.feature_keys:
            raw = data[key]
            seq = (raw,) if isinstance(raw, Tensor) else raw
            parts = tuple(x.to(device) if isinstance(x, Tensor) else x for x in seq)
            val_idx = procs[key].schema().index("value")
            refs[key] = ref = parts[val_idx]
            if key in token_keys:
                fwd_inputs[key] = parts
            else:
                base = (
                    ref.detach().clone()
                    if ref.is_floating_point()
                    else ref.detach().float()
                )
                leaves[key] = leaf = base.requires_grad_(True)
                fwd_inputs[key] = (*parts[:val_idx], leaf, *parts[val_idx + 1 :])

        def _hook(_mod: Any, _in: Any, out: Any) -> Any:
            emb = out[0] if isinstance(out, tuple) else out
            if not isinstance(emb, Mapping):
                return out
            hooked = {
                k: leaves.setdefault(k, v.detach().requires_grad_(True))
                if k in token_keys and isinstance(v, Tensor)
                else v
                for k, v in emb.items()
            }
            return (hooked, *out[1:]) if isinstance(out, tuple) else hooked

        with torch.enable_grad():
            handle = emb_model.register_forward_hook(_hook)
            try:
                model.zero_grad(set_to_none=True)
                logits = model.forward(**fwd_inputs)["logit"]
                selected = self._select_logits(logits, data.get("target_class_idx"))
                selected.sum().backward()
            finally:
                handle.remove()
        out_scores: dict[str, Tensor] = {}
        for key, ref in refs.items():
            if (leaf := leaves.get(key)) is None or leaf.grad is None:
                out_scores[key] = torch.zeros_like(ref, dtype=torch.float32)
                continue
            scores = (leaf.grad * leaf).detach()
            while scores.dim() > ref.dim() or scores.numel() > ref.numel():
                scores = scores.sum(-1)
            out_scores[key] = scores.reshape(ref.shape)
        return out_scores


def _pkg_version(mod_name: str) -> str | None:
    root = mod_name.split(".", 1)[0]
    if not root:
        return None
    if root == "builtins" or root in sys.stdlib_module_names:
        return f"python=={sys.version.split()[0]}"
    with contextlib.suppress(importlib_metadata.PackageNotFoundError):
        return f"{root}=={importlib_metadata.version(root)}"
    for name in importlib_metadata.packages_distributions().get(root) or ():
        with contextlib.suppress(importlib_metadata.PackageNotFoundError):
            return f"{name}=={importlib_metadata.version(name)}"
    return None


def _const_sig(val: Any) -> Any:
    if hasattr(val, "co_code"):
        return ("code", val.co_code.hex(), [_const_sig(c) for c in val.co_consts])
    if isinstance(val, tuple):
        return [_const_sig(c) for c in val]
    if isinstance(val, frozenset):
        return sorted(str(_const_sig(c)) for c in val)
    return repr(val)


def _fingerprint_target(target: Any) -> tuple[Any, bool]:
    if isinstance(target, str) and not target.startswith("__main__"):
        with contextlib.suppress(Exception):
            target = _resolve(target)
    mod = getattr(target, "__module__", "") or ""
    qual = getattr(target, "__qualname__", "") or getattr(target, "__name__", "")
    name = f"{mod}.{qual}" if mod else str(target)
    bad = isinstance(target, (BaseInterpreter, torch.nn.Module)) or inspect.ismethod(
        target
    )
    if not callable(target) or bad or not mod or mod == "__main__" or "<" in qual:
        return ["uncacheable", name, id(target)], False
    with contextlib.suppress(Exception):
        if _resolve(name) is target:
            ver = _pkg_version(mod)
            src: str | None = None
            with contextlib.suppress(TypeError, OSError):
                if path := inspect.getsourcefile(target):
                    src = _sha256(Path(path).read_bytes())
            if (code := getattr(target, "__code__", None)) is not None:
                csig = _sha256(code.co_code, repr(_const_sig(code.co_consts)))
                src = _sha256(src, csig) if src else csig
            if src or ver:
                return ["callable", name, ver, src], True
    return ["uncacheable", name, id(target)], False


def _canonicalize(val: Any) -> tuple[Any, bool]:
    if val is None or isinstance(val, (bool, int, str)):
        return val, True
    if isinstance(val, float):
        return (val if math.isfinite(val) else str(val)), True
    if isinstance(val, Path):
        return ["__path__", val.as_posix()], True
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        all_ok = True
        for key, sub in val.items():
            skey = key if isinstance(key, str) else f"__{type(key).__name__}:{key}"
            is_tgt = (
                key in ("target", "optimizer")
                and sub is not None
                and not isinstance(sub, Mapping)
            )
            cval, ok = _fingerprint_target(sub) if is_tgt else _canonicalize(sub)
            out[skey] = cval
            all_ok = all_ok and ok
        return out, all_ok
    if isinstance(val, (list, tuple)):
        pairs = [_canonicalize(item) for item in val]
        items = [p[0] for p in pairs]
        return (["__tuple__", items] if isinstance(val, tuple) else items), all(
            p[1] for p in pairs
        )
    return _fingerprint_target(val)


def _hash_json(val: Any, *, is_canonical: bool = False) -> str:
    payload = val if is_canonical else _canonicalize(val)[0]
    return _sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")))


def _git_sha() -> str | None:
    with contextlib.suppress(OSError, subprocess.SubprocessError):
        proc = subprocess.run(
            ["git", "rev-parse", "--verify", "HEAD"],
            text=True,
            check=False,
            capture_output=True,
            cwd=Path(__file__).resolve().parent,
            timeout=5,
        )
        sha = proc.stdout.strip().lower()
        if not proc.returncode and re.fullmatch(r"[0-9a-f]{40}", sha):
            return sha
    return None


def _is_pub_key(key: Any) -> bool:
    return (
        isinstance(key, str)
        and key.isascii()
        and key.isidentifier()
        and not _SENSITIVE_RE.search(key)
    )


def _sanitize_params(params: Any) -> tuple[dict[str, Any], int]:
    if not isinstance(params, Mapping):
        return {}, (0 if params is None else 1)
    clean: dict[str, Any] = {}
    redacted = 0
    for key, val in sorted(params.items(), key=lambda item: str(item[0])):
        if not _is_pub_key(key):
            redacted += 1
        elif key in ("interpreters", "experts") and isinstance(val, (list, tuple)):
            clean[key] = [_sanitize_spec(s) for s in val if isinstance(s, Mapping)]
            redacted += sum(not isinstance(s, Mapping) for s in val)
        elif (
            val is None
            or isinstance(val, bool)
            or _is_num(val)
            or (key == "activation" and val in _SAFE_ACTIVATIONS)
            or (key in ("monitor", "monitor_criterion") and val in _SAFE_MONITORS)
        ):
            clean[key] = val
        else:
            redacted += 1
    return clean, redacted


def _sanitize_spec(spec: Mapping[str, Any], *, has_id: bool = True) -> dict[str, Any]:
    clean_params, redacted = _sanitize_params(spec.get("params", {}))
    tgt = spec.get("target")
    if callable(tgt):
        mod = getattr(tgt, "__module__", "")
        qual = getattr(tgt, "__qualname__", None) or getattr(tgt, "__name__", "")
        tgt = f"{mod}.{qual}" if mod else str(qual)
    safe_tgt = (
        tgt
        if isinstance(tgt, str)
        and re.fullmatch(r"[A-Za-z_][\w.]*", tgt, re.ASCII)
        and not _SENSITIVE_RE.search(tgt)
        else None
    )
    out: dict[str, Any] = {"target": safe_tgt, "params": clean_params}
    if has_id:
        out = {"id": _validate_id(spec["id"], "spec id"), **out}
        if (ver := spec.get("version")) is not None:
            out["version"] = _safe_ver(ver)
    return {**out, "redacted_param_count": redacted} if redacted else out


def _resolve_callable(target: Any) -> Any:
    resolved = _resolve(target) if isinstance(target, str) else target
    if not callable(resolved):
        raise TypeError(f"Target {target!r} is not callable.")
    return resolved


def _is_ensemble(target: Any) -> bool:
    if not isinstance(target, type) and isinstance(target, str):
        with contextlib.suppress(Exception):
            target = _resolve(target)
    return isinstance(target, type) and issubclass(target, BaseInterpreterEnsemble)


def _normalize_spec(
    raw_spec: Any,
    presets: Mapping[str, Mapping[str, Any]],
    kind: str,
    infer_id: bool,
) -> dict[str, Any]:
    if isinstance(raw_spec, str):
        if raw_spec not in presets:
            raise ValueError(f"Unknown {kind} {raw_spec!r}.")
        base = presets[raw_spec]
        return {**base, "params": dict(base.get("params", {}))}
    if not isinstance(raw_spec, Mapping):
        raise TypeError(f"Invalid {kind} spec.")
    spec = dict(raw_spec)
    if "target" not in spec:
        sid = spec.get("id")
        if not isinstance(sid, str) or sid not in presets:
            raise ValueError(f"Unknown {kind} id.")
        base = {**presets[sid], "params": dict(presets[sid].get("params", {}))}
        if isinstance(ov := spec.get("params"), Mapping) and (
            {"experts", "interpreters"} & ov.keys()
        ):
            base["params"].pop("experts", None)
            base["params"].pop("interpreters", None)
        spec = deep_merge(base, spec)
    if not isinstance(spec.get("id"), str) or not spec["id"]:
        if not infer_id:
            raise ValueError(f"Invalid {kind} id.")
        tgt = spec["target"]
        raw = (
            tgt.rsplit(".", 1)[-1]
            if isinstance(tgt, str)
            else getattr(tgt, "__name__", kind)
        )
        spec["id"] = raw.lower()
    spec["id"] = _validate_id(spec["id"], f"{kind} id")
    spec["params"] = dict(spec.get("params", {}))
    return spec


def _normalize_method(
    cfg_in: Any,
    presets: Mapping[str, Mapping[str, Any]] | None = None,
    seen_ids: tuple[str, ...] = (),
) -> dict[str, Any]:
    active = DEFAULT_INTERPRETER_SPECS if presets is None else presets
    spec = _normalize_spec(cfg_in, active, "interpreter", True)
    params = dict(spec["params"])
    if "experts" in params:
        mkey: str | None = "experts"
        params.pop("interpreters", None)
    else:
        mkey = (
            "interpreters"
            if "interpreters" in params or _is_ensemble(spec["target"])
            else None
        )
    if mkey and _is_seq(members := params.get(mkey, list(_DEFAULT_ENSEMBLE_IDS))):
        cid = str(spec["id"])
        if cid in seen_ids:
            raise ValueError(f"Cyclic ensemble {cid!r}.")
        params[mkey] = [
            m
            if isinstance(m, BaseInterpreter)
            else _normalize_method(m, active, (*seen_ids, cid))
            for m in members
        ]
    spec["params"] = params
    return spec


def _resolve_methods(methods: Sequence[_SpecInput]) -> list[dict[str, Any]]:
    specs = [
        _normalize_spec(c, DEFAULT_INTERPRETER_SPECS, "interpreter", True)
        for c in methods
    ]
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Duplicate method id.")
    merged = {**DEFAULT_INTERPRETER_SPECS, **{s["id"]: s for s in specs}}
    return [_normalize_method(s, merged) for s in specs]


def _resolve_models(models: Sequence[_SpecInput]) -> list[dict[str, Any]]:
    specs = [
        {"version": "v1", **_normalize_spec(c, DEFAULT_MODEL_SPECS, "model", False)}
        for c in models
    ]
    if len({s["id"] for s in specs}) != len(specs):
        raise ValueError("Duplicate model id.")
    return specs


def _check_binding(interp: BaseInterpreter, model: BaseModel) -> BaseInterpreter:
    queue: list[Any] = [interp]
    for cur in queue:
        if (bound := getattr(cur, "model", model)) is not None and bound is not model:
            raise ValueError("Interpreter bound to a different model.")
        for attr in ("experts", "interpreters"):
            if _is_seq(children := getattr(cur, attr, None)):
                queue.extend(children)
    return interp


def build_interpreter(method_cfg: _SpecInput, model: BaseModel) -> BaseInterpreter:
    """Builds a :class:`~pyhealth.interpret.methods.BaseInterpreter` for ``model``.

    Examples:
        >>> from pyhealth.benchmarks import build_interpreter
        >>> from pyhealth.datasets import get_dataloader
        >>> from pyhealth.models import Transformer
        >>> from pyhealth.tasks import create_planted_signal_dataset
        >>> dataset = create_planted_signal_dataset("single", 12, seed=42)
        >>> model = Transformer(dataset, 16, heads=2, num_layers=1)
        >>> batch = next(iter(get_dataloader(dataset, 4)))
        >>> scores = build_interpreter("ig", model).attribute(**batch)
        >>> scores["codes"].shape == batch["codes"].shape
        True
    """
    spec = _normalize_method(method_cfg)
    target_cls = _resolve_callable(spec["target"])
    params = dict(spec["params"])
    sig = inspect.signature(
        target_cls.__init__ if isinstance(target_cls, type) else target_cls
    ).parameters
    is_ens = _is_ensemble(target_cls)
    default_ens = list(_DEFAULT_ENSEMBLE_IDS) if is_ens else None
    members = params.pop("experts", params.pop("interpreters", default_ens))
    if members is not None:
        built = [
            _check_binding(m, model)
            if isinstance(m, BaseInterpreter)
            else build_interpreter(m, model)
            for m in members
        ]
        if "experts" in sig or is_ens:
            params["experts"] = built
        elif "interpreters" in sig or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.values()
        ):
            params["interpreters"] = built
    procs = getattr(getattr(model, "dataset", None), "input_processors", {})
    if (
        "use_embeddings" in sig
        and "use_embeddings" not in params
        and any(
            callable(fn := getattr(p, "is_token", None)) and fn()
            for p in procs.values()
        )
    ):
        params["use_embeddings"] = True
    inst = target_cls(model, **params)
    if not isinstance(inst, BaseInterpreter):
        raise TypeError(f"Expected BaseInterpreter, got {type(inst).__name__}.")
    return _check_binding(inst, model)


def _write_result_file(
    cell_dir: Path | None,
    ev: Evaluation,
    status: str,
    cfg_hash: str | None,
    sha: str | None,
    metrics: Mapping[str, Any],
    metadata: Mapping[str, Any],
    cacheable: bool = True,
) -> None:
    if cell_dir is not None:
        payload = {
            "status": status,
            "version": ev.params["version"],
            "config_hash": cfg_hash,
            "git_commit": sha,
            "metrics": metrics,
            "metadata": metadata,
            **({} if cacheable else {"cacheable": False}),
        }
        _write_json(cell_dir / "result.json", payload)


class PlantedSignalBenchmark(Benchmark):
    """Planted-signal recovery and faithfulness (https://arxiv.org/abs/1911.03429).

    Examples:
        >>> from pathlib import Path
        >>> from pyhealth.benchmarks import PlantedSignalBenchmark
        >>> bench = PlantedSignalBenchmark(
        ...     complexities=("single",),
        ...     models=("mlp",),
        ...     methods=("random", "ig"),
        ...     seeds=(42,),
        ... )
        >>> bench.run_output_dir(next(iter(bench.run_configs)), Path("out")).as_posix()
        'out/synthetic_planted_signal/planted_signal_single/mlp__random'
    """

    def __init__(
        self,
        env: Mapping[str, Any] | None = None,
        complexities: Sequence[str] = PLANTED_SIGNAL_COMPLEXITIES,
        models: Sequence[_SpecInput] | None = None,
        methods: Sequence[_SpecInput] | None = None,
        *,
        n_patients: int = 200,
        seq_len_range: tuple[int, int] = (8, 14),
        vocab_size: int = 32,
        dataset_seed: int = 42,
        ratios: tuple[float, float, float] = (0.7, 0.15, 0.15),
        seeds: Sequence[int] = PLANTED_SIGNAL_SEEDS,
        training: Mapping[str, Any] | None = None,
        ks: Sequence[int] = PLANTED_SIGNAL_KS,
        include_faithfulness: bool = True,
        percentages: Sequence[float] = PLANTED_SIGNAL_PERCENTAGES,
        ablation_strategy: str = "zero",
        use_abs: bool = False,
    ) -> None:
        self.env = dict(env or {})
        self.dev = bool(self.env.get("dev", False))
        self.device = str(
            torch.device(str(self.env.get("compute", {}).get("device", "cpu")))
        )
        if not _is_seq(complexities) or not complexities:
            raise ValueError("Invalid complexities.")
        if bad := [c for c in complexities if c not in PLANTED_SIGNAL_COMPLEXITIES]:
            raise ValueError(f"Unknown complexity {bad[0]!r}.")
        if len(set(complexities)) != len(complexities):
            raise ValueError("Duplicate complexities.")
        self.complexities = tuple(complexities)
        raw_models = tuple(DEFAULT_MODEL_SPECS) if models is None else models
        raw_methods = tuple(DEFAULT_INTERPRETER_SPECS) if methods is None else methods
        if not raw_models or not raw_methods:
            raise ValueError("Empty models or methods.")
        self.models = tuple(_resolve_models(raw_models))
        self.methods = tuple(_resolve_methods(raw_methods))
        if not _is_seq(seeds) or any(type(seed) is not int for seed in seeds):
            raise TypeError("Invalid seeds.")
        if not seeds or len(set(seeds)) != len(seeds):
            raise ValueError("Invalid or duplicate seeds.")
        self.seeds, self.ks = tuple(seeds), tuple(map(int, ks))
        self.n_patients, self.vocab_size = int(n_patients), int(vocab_size)
        self.dataset_seed = int(dataset_seed)
        self.seq_len_range = (int(seq_len_range[0]), int(seq_len_range[1]))
        self.ratios = (float(ratios[0]), float(ratios[1]), float(ratios[2]))
        self.training = deep_merge(_DEFAULT_TRAINING, dict(training or {}))
        self.percentages = tuple(
            int(pct) if float(pct).is_integer() else float(pct) for pct in percentages
        )
        self.include_faithfulness = bool(include_faithfulness)
        self.use_abs = bool(use_abs)
        self.ablation_strategy = str(ablation_strategy)
        self.model_train_counts: dict[tuple[str, str, int], int] = {}
        self.run_configs = self.build_run_configs(
            self.complexities, self.models, self.methods
        )

    @staticmethod
    def build_run_configs(
        complexities: Sequence[str],
        models: Sequence[_SpecInput],
        methods: Sequence[_SpecInput],
    ) -> dict[Evaluation, tuple[str, dict[str, Any], dict[str, Any]]]:
        configs: dict[Evaluation, tuple[str, dict[str, Any], dict[str, Any]]] = {}
        for comp, model_spec, method_spec in itertools.product(
            complexities, _resolve_models(models), _resolve_methods(methods)
        ):
            model_ver = _safe_ver(model_spec.get("version", "v1"))
            method_ver = method_spec.get("version")
            version = (
                model_ver
                if method_ver is None
                else f"{model_ver}:{_safe_ver(method_ver)}"
            )
            evaluation = Evaluation(
                {
                    "complexity": str(comp),
                    "model_id": str(model_spec["id"]),
                    "method_id": str(method_spec["id"]),
                    "version": version,
                }
            )
            configs[evaluation] = (str(comp), model_spec, method_spec)
        return configs

    @property
    def name(self) -> str:
        return "planted_signal"

    def _base_cfg(self, complexity: str) -> dict[str, Any]:
        faith = self.include_faithfulness
        return {
            "n_patients": self.n_patients,
            "vocab_size": self.vocab_size,
            "dataset_seed": self.dataset_seed,
            "include_faithfulness": faith,
            "use_abs": self.use_abs,
            "device": self.device,
            "dev": self.dev,
            "generator_version": _COHORT_GEN_VER,
            "eval_version": _EVAL_VER,
            "complexity": complexity,
            "seq_len_range": list(self.seq_len_range),
            "ratios": list(self.ratios),
            "seeds": list(self.seeds),
            "ks": list(self.ks),
            "percentages": list(self.percentages) if faith else [],
            "ablation_strategy": self.ablation_strategy if faith else None,
        }

    def _training_cfg(self, model_cfg: Mapping[str, Any]) -> dict[str, Any]:
        return deep_merge(self.training, model_cfg.get("training", {}))

    def _state(self, evaluation: Evaluation) -> tuple[Any, bool]:
        comp, model_cfg, method_cfg = self.run_configs[evaluation]
        train_cfg = self._training_cfg(model_cfg)
        raw_opt = train_cfg.get("optimizer", {})
        opt_target = (
            raw_opt.get("target") if isinstance(raw_opt, Mapping) else raw_opt
        ) or "torch.optim.Adam"
        cfg_canon, cfg_ok = _canonicalize(
            {
                **self._base_cfg(comp),
                "model": model_cfg,
                "method": method_cfg,
                "training": train_cfg,
            }
        )
        impl_pairs = [
            _fingerprint_target(target)
            for target in (
                opt_target,
                generate_planted_signal_ehr,
                PlantedSignalTask,
                feature_recovery.evaluate_feature_recovery,
                type(self),
            )
        ]
        impl_ok = all(is_ok for _, is_ok in impl_pairs)
        return [cfg_canon, [sig for sig, _ in impl_pairs]], cfg_ok and impl_ok

    def _public_cfg(self, evaluation: Evaluation) -> dict[str, Any]:
        comp, model_cfg, method_cfg = self.run_configs[evaluation]
        train_cfg = self._training_cfg(model_cfg)
        raw_opt = train_cfg.get("optimizer")
        opt = (
            raw_opt
            if isinstance(raw_opt, Mapping)
            else ({"target": raw_opt} if raw_opt is not None else {})
        )
        trainer_params, trainer_red = _sanitize_params(train_cfg.get("trainer", {}))
        if trainer_red:
            trainer_params = {**trainer_params, "redacted_param_count": trainer_red}
        return {
            **self._base_cfg(comp),
            "model": _sanitize_spec(model_cfg),
            "method": _sanitize_spec(method_cfg),
            "training": {
                "batch_size": int(train_cfg["batch_size"]),
                "epochs": int(train_cfg["epochs"]),
                "metrics": [m for m in train_cfg.get("metrics", []) if _is_pub_key(m)],
                "optimizer": _sanitize_spec(opt, has_id=False),
                "trainer": trainer_params,
            },
        }

    def _recovery_keys(self) -> set[str]:
        return {f"{m}@{k}" for k in self.ks for m in ("precision", "recall", "f1")}

    def _required_keys(self, evaluation: Evaluation) -> set[str]:
        train_cfg = self._training_cfg(self.run_configs[evaluation][1])
        faith = (
            {"comprehensiveness", "sufficiency"} if self.include_faithfulness else set()
        )
        return (
            {str(m) for m in train_cfg.get("metrics", ())}
            | self._recovery_keys()
            | faith
            | {"n_evaluated_samples", "wall_time_seconds"}
        )

    def run_output_dir(self, evaluation: Evaluation, output_dir: Path) -> Path:
        if (comp := evaluation.params["complexity"]) not in PLANTED_SIGNAL_COMPLEXITIES:
            raise ValueError(f"Unknown complexity {comp!r}.")
        model_id = _validate_id(evaluation.params["model_id"], "model_id")
        method_id = _validate_id(evaluation.params["method_id"], "method_id")
        root = output_dir / "dev" if self.dev else output_dir
        subpath = f"planted_signal_{comp}/{model_id}__{method_id}"
        return root / "synthetic_planted_signal" / subpath

    def saved(
        self, evaluation: Evaluation, output_dir: Path | None, *, _sha: Any = ...
    ) -> Result | None:
        if output_dir is None or evaluation not in self.run_configs:
            return None
        with contextlib.suppress(Exception):
            canon, is_ok = self._state(evaluation)
            path = self.run_output_dir(evaluation, output_dir) / "result.json"
            if not is_ok or not path.is_file():
                return None
            doc = json.loads(path.read_text(encoding="utf-8"))
            metrics = doc.get("metrics") if isinstance(doc, Mapping) else None
            meta = doc.get("metadata") if isinstance(doc, Mapping) else None
            sha = _git_sha() if _sha is ... else _sha
            expected_hash = _hash_json(canon, is_canonical=True)
            req_keys, rec_keys = self._required_keys(evaluation), self._recovery_keys()
            if (
                not isinstance(metrics, Mapping)
                or not isinstance(meta, Mapping)
                or not doc.get("cacheable", True)
                or doc.get("status") != "success"
                or doc.get("version") != evaluation.params["version"]
                or {doc.get("git_commit"), meta.get("git_commit")} != {sha}
                or (doc.get("config_hash") or meta.get("config_hash")) != expected_hash
                or not req_keys.issubset(metrics)
                or not isinstance(seeds := meta.get("seeds"), Mapping)
                or set(seeds) != {str(seed) for seed in self.seeds}
            ):
                return None
            for key, stats in metrics.items():
                if (
                    not isinstance(stats, Mapping)
                    or not {"mean", "std"} <= stats.keys()
                ):
                    return None
                mean_val, std_val = stats["mean"], stats["std"]
                if (
                    not all(v is None or _is_num(v) for v in (mean_val, std_val))
                    or (mean_val is None) != (std_val is None)
                    or (key in rec_keys and mean_val is None)
                ):
                    return None
            return Result("success", dict(metrics), dict(meta))
        return None

    def run(self) -> dict[Evaluation, Result]:
        paths = self.env.get("paths", {})
        cache_dir = Path(raw) if (raw := paths.get("cache_dir")) else None
        output_dir = Path(raw) if (raw := paths.get("output_dir")) else None
        return self.evaluate(list(self.run_configs), cache_dir, output_dir)

    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        sha = _git_sha()
        results: dict[Evaluation, Result] = {}
        caches: tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]] = ({}, {}, {})
        with contextlib.ExitStack() as stack:
            work_cache = cache_dir or Path(
                stack.enter_context(tempfile.TemporaryDirectory())
            )
            for ev in evaluations:
                if ev not in self.run_configs:
                    raise ValueError(f"Unknown {ev.id}.")
                if (hit := self.saved(ev, output_dir, _sha=sha)) is not None:
                    results[ev] = hit
                    continue
                comp, model_cfg, method_cfg = self.run_configs[ev]
                label = f"planted_signal_{comp}/{model_cfg['id']}/{method_cfg['id']}"
                cell_dir, cfg_hash = None, None
                try:
                    if output_dir is not None:
                        cell_dir = self.run_output_dir(ev, output_dir)
                    canon, is_ok = self._state(ev)
                    cfg_hash = _hash_json(canon, is_canonical=True)
                    res = self._run_cell(ev, work_cache, sha, caches, cfg_hash)
                    _write_result_file(
                        cell_dir,
                        ev,
                        "success",
                        cfg_hash,
                        sha,
                        res.metrics,
                        res.metadata,
                        is_ok,
                    )
                    logger.info("[done] %s", label)
                    results[ev] = res
                except Exception as exc:
                    logger.exception("[failed] %s", label)
                    err = type(exc).__name__
                    with contextlib.suppress(Exception):
                        _write_result_file(
                            cell_dir,
                            ev,
                            "failed",
                            cfg_hash,
                            sha,
                            {},
                            {"error_type": err},
                        )
                    results[ev] = Result(
                        "failed",
                        {},
                        {"error": str(exc), "error_type": err},
                    )
        return results

    def _cohort(
        self, cache_dir: Path, comp: str, ds_cache: dict[str, BaseDataset]
    ) -> tuple[str, BaseDataset]:
        low, high = self.seq_len_range
        gen_sig = _hash_json(
            [_COHORT_GEN_VER, generate_planted_signal_ehr, PlantedSignalTask]
        )
        mode = "dev" if self.dev else "full"
        cohort_id = (
            f"{comp}_n{self.n_patients}_len{low}-{high}"
            f"_v{self.vocab_size}_s{self.dataset_seed}_{mode}_{gen_sig[:12]}"
        )
        if cohort_id not in ds_cache:
            ehr_dir = cache_dir / "ehr" / cohort_id
            lock_dir = cache_dir / "locks"
            lock_dir.mkdir(parents=True, exist_ok=True)
            with FileLock(str(lock_dir / f"{cohort_id}.lock"), timeout=7200):
                if not (
                    (ehr_dir / "events.parquet").is_file()
                    and (ehr_dir / "config.yaml").is_file()
                ):
                    generate_planted_signal_ehr(
                        ehr_dir,
                        comp,
                        self.n_patients,
                        self.seq_len_range,
                        self.vocab_size,
                        self.dataset_seed,
                    )
                ds_cache[cohort_id] = BaseDataset(
                    str(ehr_dir),
                    ["events"],
                    "PlantedSignalEHR",
                    str(ehr_dir / "config.yaml"),
                    cache_dir=str(cache_dir / "pyhealth_cache" / cohort_id),
                    num_workers=1,
                    dev=self.dev,
                )
        return cohort_id, ds_cache[cohort_id]

    def _run_cell(
        self,
        evaluation: Evaluation,
        cache_dir: Path,
        sha: str | None,
        caches: tuple[dict[Any, Any], dict[Any, Any], dict[Any, Any]],
        config_hash: str,
    ) -> Result:
        ds_cache, split_cache, model_cache = caches
        comp, model_cfg, method_cfg = self.run_configs[evaluation]
        model_id, method_id = str(model_cfg["id"]), str(method_cfg["id"])
        cohort_id, cohort_ds = self._cohort(cache_dir, comp, ds_cache)
        required = self._required_keys(evaluation)
        model_hash = _hash_json(
            {"model": model_cfg, "training": self._training_cfg(model_cfg)}
        )
        runs: list[dict[str, float]] = []
        seed_meta: dict[str, Any] = {}
        for seed in self.seeds:
            if (cohort_id, seed) not in split_cache:
                split_cache[(cohort_id, seed)] = cohort_ds.set_task(
                    PlantedSignalTask(comp), split=PatientSplit(self.ratios, seed=seed)
                )
            splits = split_cache[(cohort_id, seed)]
            model_key = (cohort_id, model_id, model_hash, seed)
            if model_key not in model_cache:
                model_cache[model_key] = self._train_model(model_cfg, seed, splits)
                train_key = (comp, model_id, seed)
                self.model_train_counts[train_key] = (
                    self.model_train_counts.get(train_key, 0) + 1
                )
            trained_model, train_scores = model_cache[model_key]
            eval_scores = self._eval_seed(
                trained_model, method_cfg, splits[2], model_cfg, seed
            )
            scores = {**train_scores, **eval_scores}
            if missing := sorted(required - set(scores)):
                raise ValueError(f"Missing metrics: {missing}.")
            runs.append(scores)
            entry: dict[str, Any] = {
                "metrics": {
                    k: v if math.isfinite(v) else None for k, v in scores.items()
                }
            }
            for split_name, part in zip(("train", "val", "test"), splits, strict=True):
                entry[f"n_{split_name}_patients"] = len(part.patient_to_index)
                entry[f"n_{split_name}_samples"] = len(part)
            seed_meta[str(seed)] = entry
            gc.collect()
        all_keys = sorted(required | {key for run in runs for key in run})
        valid_counts = {
            key: sum(math.isfinite(run.get(key, math.nan)) for run in runs)
            for key in all_keys
        }
        summary, pub_cfg = summarize(runs), self._public_cfg(evaluation)
        total_eval = sum(
            v for run in runs if math.isfinite(v := run.get("n_evaluated_samples", 0.0))
        )
        if total_eval <= 0 or any(rk not in summary for rk in self._recovery_keys()):
            raise ValueError("No eligible samples.")
        aggregated = {
            key: summary.get(key, {"mean": None, "std": None}) for key in all_keys
        }
        meta = {
            "dataset": "synthetic_planted_signal",
            "task_id": f"planted_signal_{comp}",
            "model_id": model_id,
            "method_id": method_id,
            "config_hash": config_hash,
            "git_commit": sha,
            "config": pub_cfg,
            **{
                k: pub_cfg[k]
                for k in ("complexity", "ks", "include_faithfulness", "percentages")
            },
            "valid_seed_counts": valid_counts,
            "seeds": seed_meta,
        }
        return Result("success", aggregated, meta)

    def _train_model(
        self, model_cfg: Mapping[str, Any], seed: int, splits: tuple[Any, Any, Any]
    ) -> tuple[BaseModel, dict[str, float]]:
        train_ds, val_ds, test_ds = splits
        train_cfg = self._training_cfg(model_cfg)
        opt = train_cfg.get("optimizer", {})
        batch_size = int(train_cfg["batch_size"])
        set_seed(seed)
        model = _resolve_callable(model_cfg["target"])(
            dataset=train_ds, **model_cfg.get("params", {})
        )
        if not isinstance(model, torch.nn.Module):
            raise TypeError("Invalid model.")
        opt_target = (
            opt.get("target") if isinstance(opt, Mapping) else opt
        ) or "torch.optim.Adam"
        trainer = Trainer(
            model=model,
            metrics=train_cfg["metrics"],
            device=self.device,
            enable_logging=False,
        )
        trainer.train(
            get_dataloader(train_ds, batch_size, True, seed=seed),
            get_dataloader(val_ds, batch_size),
            epochs=int(train_cfg["epochs"]),
            optimizer_class=_resolve_callable(opt_target),
            optimizer_params=opt.get("params") if isinstance(opt, Mapping) else None,
            **train_cfg.get("trainer", {}),
        )
        eval_scores = trainer.evaluate(get_dataloader(test_ds, batch_size))
        return model.eval(), {key: float(val) for key, val in eval_scores.items()}

    def _eval_seed(
        self,
        model: BaseModel,
        method_cfg: Mapping[str, Any],
        test_ds: Any,
        model_cfg: Mapping[str, Any],
        seed: int,
    ) -> dict[str, float]:
        batch_size = int(self._training_cfg(model_cfg)["batch_size"])
        seed_bytes = hashlib.sha256(f"planted_eval:{seed}".encode()).digest()[:4]
        set_seed(int.from_bytes(seed_bytes, "big") & 0x7FFFFFFF)
        eval_model = feature_recovery.clean_eval_model(model, blind_dataset=True)
        interp_model = feature_recovery.clean_eval_model(model, blind_dataset=True)
        interpreter = build_interpreter(method_cfg, interp_model)
        scores = feature_recovery.evaluate_feature_recovery(
            model=eval_model,
            dataloader=get_dataloader(test_ds, batch_size, False),
            interpreter=interpreter,
            ks=self.ks,
            mask_key="planted_feature_mask",
            use_abs=self.use_abs,
            include_faithfulness=self.include_faithfulness,
            percentages=self.percentages,
            ablation_strategy=self.ablation_strategy,
        )
        return {
            key: float(val)
            for key, val in scores.items()
            if isinstance(val, (int, float)) and not isinstance(val, bool)
        }


__all__ = [
    "DEFAULT_INTERPRETER_SPECS",
    "DEFAULT_MODEL_SPECS",
    "PLANTED_SIGNAL_KS",
    "PLANTED_SIGNAL_PERCENTAGES",
    "PLANTED_SIGNAL_SEEDS",
    "InputXGradient",
    "PlantedSignalBenchmark",
    "build_interpreter",
]
