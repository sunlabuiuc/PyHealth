# Author: Junwei He
# Description: LLM-agent feature attribution interpreter with coding and probing tools.

"""LLM-agent feature attribution method for PyHealth models.

This module implements :class:`LLMAgentInterpreter`, a :class:`BaseInterpreter`
that uses an LLM backend (:mod:`pyhealth.autoimprove.utils.llm`) equipped with
structured model-probing and sandboxed Python tools
(:mod:`pyhealth.autoimprove.utils.sandbox`) to compute feature attributions
matching PyHealth's standard attribution dictionary contract.
"""

from __future__ import annotations

import inspect
import ipaddress
import json
import logging
import math
import os
import re
import time
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from pyhealth.interpret.api import Interpretable
from pyhealth.models import BaseModel

from .base_interpreter import BaseInterpreter

if TYPE_CHECKING:
    from pyhealth.autoimprove.utils.llm import LLM

logger = logging.getLogger(__name__)


def _get_sandbox_api() -> tuple[Any, ...]:
    """Lazily import sandbox utilities so importing ``pyhealth.interpret`` stays light."""
    from pyhealth.autoimprove.utils.sandbox import (
        ContractError,
        SandboxError,
        run_sandboxed,
        static_check,
    )

    return ContractError, SandboxError, run_sandboxed, static_check

DEFAULT_AGENT_TOOLS: tuple[str, ...] = (
    "perturb_inputs",
    "read_gradients",
    "call_interpreter",
    "run_python",
)
"""Canonical tool names supported by :class:`LLMAgentInterpreter`."""

_CREDENTIALED_DATASET_TOKENS: tuple[str, ...] = (
    "mimic",
    "eicu",
    "ehrshot",
    "physionet",
    "nwicu",
    "hirid",
    "amsterdamumcdb",
)

_INTERPRETER_ALIASES: dict[str, str] = {
    "ig": "integrated_gradients",
    "integrated_gradients": "integrated_gradients",
    "integratedgradients": "integrated_gradients",
    "deeplift": "deeplift",
    "deep_lift": "deeplift",
    "gim": "gim",
    "ig_gim": "ig_gim",
    "iggim": "ig_gim",
    "integrated_gradient_gim": "ig_gim",
    "integrated_gradients_gim": "ig_gim",
    "basic_gradient": "basic_gradient",
    "saliency": "basic_gradient",
    "basic_gradient_saliency_maps": "basic_gradient",
    "shap": "shap",
    "kernel_shap": "shap",
    "shap_explainer": "shap",
    "lime": "lime",
    "lime_explainer": "lime",
    "random": "random",
    "random_baseline": "random",
    "chefer": "chefer",
    "chefer_relevance": "chefer",
    "attention_rollout": "attention_rollout",
    "raw_attention": "raw_attention",
    "grad_cam": "grad_cam",
    "gradcam": "grad_cam",
}

_RECURSIVE_NAMES: frozenset[str] = frozenset(
    {"llm_agent", "llmagent", "llm_agent_interpreter", "llmagentinterpreter", "agent"}
)

_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)


@dataclass
class _SampleWorkspace:
    """Isolated per-sample state for a single multi-turn attribution run."""

    feature_keys: list[str]
    raw_batch: dict[str, Any]
    forward_tuples: dict[str, tuple[torch.Tensor | None, ...]]
    schemas: dict[str, tuple[str, ...]]
    is_token: dict[str, bool]
    values: dict[str, torch.Tensor]
    masks: dict[str, torch.Tensor]
    shapes: dict[str, tuple[int, ...]]
    device: torch.device
    target_class_idx: int
    base_logit: float
    base_prob: float
    cached_attributions: dict[str, dict[str, torch.Tensor]] = field(
        default_factory=dict
    )
    cache_aliases: dict[str, str] = field(default_factory=dict)
    perturbations: list[dict[str, Any]] = field(default_factory=list)


def _is_loopback_url(url: str) -> bool:
    """Return True when ``url`` points strictly to ``localhost`` or a loopback IP."""
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.scheme not in {"http", "https"} or parsed.username is not None:
            return False
        # Reading port also rejects malformed or out-of-range ports.
        _ = parsed.port
        host = parsed.hostname or ""
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _is_third_party_llm(llm: Any) -> bool:
    """Classify known providers and subclasses before trusting a local callable."""
    from pyhealth.autoimprove.utils.llm import ClaudeLLM, GeminiLLM, OpenAILLM

    # Follow transparent wrappers only. Preserve an explicit remote marker
    # at any level, including on a partial around a custom callable.
    while True:
        if getattr(llm, "is_third_party", False):
            return True
        if isinstance(llm, partial):
            llm = llm.func
        elif inspect.ismethod(llm) or inspect.ismethodwrapper(llm):
            llm = llm.__self__
        else:
            break

    if isinstance(llm, (ClaudeLLM, GeminiLLM)):
        return True
    if isinstance(llm, OpenAILLM):
        client = getattr(llm, "client", None)
        # An injected client controls routing regardless of the wrapper arguments.
        client_url = getattr(client, "base_url", None)
        return not _is_loopback_url(str(client_url or "").strip())
    return False


def _matches_credentialed_name(text: str) -> bool:
    lowered = text.lower()
    # PIC is also a substring of unrelated names such as Epic.
    return any(tok in lowered for tok in _CREDENTIALED_DATASET_TOKENS) or bool(
        re.search(r"(?<![a-z0-9])pic(?:dataset)?(?![a-z])", lowered)
    )


def _detect_credentialed_dataset(
    model: Any, batch_kwargs: Mapping[str, Any] | None = None
) -> bool:
    """Heuristically detect PhysioNet / credentialed clinical datasets by name/path."""
    dataset = getattr(model, "dataset", None)
    candidates: list[str] = []
    if dataset is not None:
        candidates.append(type(dataset).__name__)
        for attr in ("dataset_name", "root", "ehr_root", "config_path"):
            val = getattr(dataset, attr, None)
            if isinstance(val, (str, os.PathLike)) and str(val):
                candidates.append(str(val))
        tables = getattr(dataset, "tables", None)
        if isinstance(tables, Sequence) and not isinstance(tables, str):
            candidates.extend(str(t) for t in tables if isinstance(t, str) and t)
    if batch_kwargs is not None:
        ds_meta = batch_kwargs.get("dataset_name")
        if isinstance(ds_meta, str) and ds_meta:
            candidates.append(ds_meta)
    return any(_matches_credentialed_name(c) for c in candidates)


def _estimate_tokens(text: str) -> int:
    """Rough ~4-chars-per-token estimate for local/stub LLM backends."""
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_json_object(text: str) -> dict[str, Any]:
    """Extract the first JSON dictionary from a raw or markdown-fenced reply."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Empty LLM response")
    stripped = text.strip()

    for match in _FENCE_RE.finditer(stripped):
        candidate = match.group(1).strip()
        try:
            parsed = json.loads(candidate)
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    try:
        parsed = json.loads(stripped)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for idx, ch in enumerate(stripped):
        if ch != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(stripped[idx:])
            if isinstance(parsed, dict):
                return parsed
        except json.JSONDecodeError:
            continue

    raise ValueError("No valid JSON object found in LLM response")


def _scalar_to_json(val: Any) -> int | float:
    if isinstance(val, (torch.Tensor, np.generic)):
        item = val.item()
    else:
        item = val
    if isinstance(item, bool):
        return int(item)
    if isinstance(item, int):
        return item
    fval = float(item)
    if not math.isfinite(fval):
        return 0.0
    return round(fval, 6)


def _to_ipc_safe(obj: Any) -> Any:
    """Convert sandbox return structures into pickle-free IPC-compatible types."""
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj
    if isinstance(obj, np.generic):
        return _to_ipc_safe(obj.item())
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().numpy()
    if isinstance(obj, np.ndarray):
        if obj.dtype == object or obj.dtype.hasobject:
            return [_to_ipc_safe(x) for x in obj.tolist()]
        return np.ascontiguousarray(obj)
    if isinstance(obj, (list, tuple, set)):
        converted = [_to_ipc_safe(x) for x in obj]
        return tuple(converted) if isinstance(obj, tuple) else converted
    ContractError = _get_sandbox_api()[0]
    if isinstance(obj, dict):
        out: dict[Any, Any] = {}
        for k, v in obj.items():
            if not isinstance(k, (str, int, float, bool)):
                raise ContractError(
                    "analyze(context) returned a dict with unsupported key type "
                    f"{type(k).__name__}"
                )
            out[k] = _to_ipc_safe(v)
        return out
    raise ContractError(
        f"analyze(context) returned unsupported object type {type(obj).__name__}"
    )


def _coerce_numpy_shape(raw: Any, expected_shape: tuple[int, ...], key: str) -> np.ndarray:
    """Validate and reshape a sandbox attribution entry to ``expected_shape``."""
    ContractError = _get_sandbox_api()[0]
    expected_numel = int(math.prod(expected_shape)) if expected_shape else 1
    if isinstance(raw, dict):
        arr = np.zeros(expected_shape, dtype=np.float32)
        flat = arr.reshape(-1)
        for idx_key, val in raw.items():
            try:
                coord = _parse_index_spec(idx_key, expected_shape)
                fval = float(val)
            except (TypeError, ValueError) as exc:
                raise ContractError(str(exc)) from exc
            if isinstance(coord, int):
                if coord < 0 or coord >= expected_numel:
                    raise ContractError(
                        f"attribution index {coord} out of bounds for '{key}'"
                    )
                flat[coord] = fval
            else:
                arr[coord] = fval
        return np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)

    if isinstance(raw, torch.Tensor):
        arr = raw.detach().cpu().numpy().astype(np.float32, copy=False)
    else:
        try:
            arr = np.asarray(raw, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ContractError(
                f"attributions['{key}'] could not be converted to float32 array"
            ) from exc

    if arr.shape == expected_shape:
        pass
    elif arr.shape == (1, *expected_shape) or arr.size == expected_numel:
        arr = arr.reshape(expected_shape)
    else:
        raise ContractError(
            f"attributions['{key}'] has shape {tuple(arr.shape)}, "
            f"expected {expected_shape}"
        )
    return np.ascontiguousarray(
        np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0), dtype=np.float32
    )


def _parse_index_spec(
    idx_spec: Any, shape: tuple[int, ...]
) -> int | tuple[int, ...]:
    """Parse a flat integer or multi-dimensional coordinate specification."""
    if isinstance(idx_spec, (int, np.integer)) and not isinstance(idx_spec, bool):
        return int(idx_spec)
    if isinstance(idx_spec, (list, tuple)):
        if any(isinstance(x, bool) for x in idx_spec):
            raise TypeError("boolean values are not valid tensor indices")
        coords = tuple(int(x) for x in idx_spec)
        if len(coords) == 1 and len(shape) == 1:
            return coords[0]
        if len(coords) != len(shape):
            raise ValueError(
                f"coordinate {coords} does not match rank {len(shape)} of {shape}"
            )
        for axis, c in enumerate(coords):
            if c < 0 or c >= shape[axis]:
                raise ValueError(
                    f"coordinate {coords} out of bounds for shape {shape}"
                )
        return coords
    if isinstance(idx_spec, str):
        cleaned = idx_spec.strip()
        if (cleaned.startswith("(") and cleaned.endswith(")")) or (
            cleaned.startswith("[") and cleaned.endswith("]")
        ):
            cleaned = cleaned[1:-1].strip()
        if "," in cleaned:
            parts = [p.strip() for p in cleaned.split(",") if p.strip()]
            return _parse_index_spec([int(p) for p in parts], shape)
        return int(cleaned)
    raise TypeError(f"unsupported index specification {type(idx_spec).__name__}")


def _run_agent_python(
    namespace: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """Child-process harness executed by :func:`run_sandboxed`."""
    ContractError = _get_sandbox_api()[0]
    fn = namespace.get("analyze")
    if not callable(fn):
        raise ContractError("analyze(context) must be defined as a callable function")

    context = payload["context"]
    shapes: dict[str, tuple[int, ...]] = {
        k: tuple(int(d) for d in v) for k, v in context["shapes"].items()
    }
    raw_out = fn(context)
    if raw_out is None:
        return {"attributions": None, "result": None}
    if not isinstance(raw_out, dict):
        raise ContractError("analyze(context) must return a dict")

    if "attributions" in raw_out and raw_out["attributions"] is not None:
        raw_attrs = raw_out["attributions"]
        if not isinstance(raw_attrs, dict):
            raise ContractError("'attributions' returned by analyze must be a dict")
        rest = {k: v for k, v in raw_out.items() if k != "attributions"}
    elif set(raw_out.keys()) and set(raw_out.keys()).issubset(shapes.keys()):
        raw_attrs = raw_out
        rest = {}
    else:
        raw_attrs = None
        rest = raw_out

    validated_attrs: dict[str, np.ndarray] | None = None
    if raw_attrs is not None:
        unknown = sorted(set(raw_attrs.keys()) - set(shapes.keys()))
        if unknown:
            raise ContractError(f"unknown feature keys in attributions: {unknown}")
        validated_attrs = {
            k: _coerce_numpy_shape(raw_attrs[k], shapes[k], k)
            for k in shapes
            if k in raw_attrs
        }

    return {
        "attributions": validated_attrs,
        "result": _to_ipc_safe(rest),
    }


class LLMAgentInterpreter(BaseInterpreter):
    """Tool-using LLM agent interpreter for PyHealth deep clinical models.

    ``LLMAgentInterpreter`` equips an :data:`~pyhealth.autoimprove.utils.llm.LLM`
    callable ``llm(system, prompt) -> str`` with up to four structured probing
    and coding tools to produce signed feature attributions matching PyHealth's
    :class:`BaseInterpreter` contract:

    - ``perturb_inputs``: ablate, replace, scale, or isolate (keep-only) single
      or batched feature coordinates and observe exact target logit and
      probability drops under ``torch.no_grad()``.
    - ``read_gradients``: compute input-times-gradient or multi-step path
      gradients with respect to token embeddings (via :class:`Interpretable`)
      and continuous input tensors.
    - ``call_interpreter``: invoke existing PyHealth attribution methods
      (Integrated Gradients, DeepLIFT, GIM, IG-GIM, BasicGradient, SHAP, LIME,
      RandomBaseline, or custom injected interpreters) and cache their full
      tensors in the sample workspace.
    - ``run_python``: execute AST-checked, network-isolated Python analysis
      code ``def analyze(context): ...`` inside
      :func:`~pyhealth.autoimprove.utils.sandbox.run_sandboxed`.

    **Credentialed-Data Privacy Guard:**
    Non-local third-party cloud LLM backends (:class:`ClaudeLLM`,
    :class:`GeminiLLM`, :class:`OpenAILLM` without a verifiable loopback URL,
    including subclasses of these providers, and callables setting
    ``llm.is_third_party = True``) fail closed by default: when
    ``credentialed_data=None``, initialization and :meth:`attribute` raise
    :class:`PermissionError` unless the caller explicitly passes
    ``credentialed_data=False`` to confirm open/synthetic data, and name/path
    detection for known credentialed datasets (MIMIC, eICU, EHRSHOT, PhysioNet,
    etc.) blocks third-party cloud APIs even if ``credentialed_data=False``.
    The guard follows bound methods and :class:`functools.partial` wrappers.
    For :class:`OpenAILLM`, only the client's ``base_url`` establishes a local
    endpoint. An absent or unparseable client URL is treated as remote.
    Plain Python callables without ``is_third_party=True`` are treated as local
    in-process backends and cannot be inspected for hidden outbound network
    calls; callers wrapping a cloud SDK in a custom function must set
    ``fn.is_third_party = True`` or avoid passing credentialed clinical data.
    Sample identifiers (``patient_id``, ``visit_id``, etc.) and ground-truth
    labels are stripped before constructing prompts or sandbox contexts.

    Args:
        model: Trained PyHealth :class:`~pyhealth.models.BaseModel` to explain.
        llm: Backend callable ``(system_prompt, user_prompt) -> reply_str``
            from :mod:`pyhealth.autoimprove.utils.llm` or a local stub/wrapper.
        tools: Subset of :data:`DEFAULT_AGENT_TOOLS` enabled for this agent.
            ``None`` enables all four tools; ``()`` runs a zero-tool ablation.
        interpreters: Optional pre-configured mapping of method names to
            :class:`BaseInterpreter` instances available to ``call_interpreter``.
        max_steps: Maximum LLM turns per sample before falling back (>= 1).
        use_embeddings: If ``True`` (default), compute token-feature gradients
            in embedding space via :meth:`Interpretable.get_embedding_model` and
            :meth:`Interpretable.forward_from_embedding`.
        sandbox_timeout: Wall-clock timeout in seconds for each ``run_python``
            child process.
        credentialed_data: ``True`` to force credentialed-data blocking,
            ``False`` to explicitly confirm synthetic/open data when using a
            third-party cloud LLM backend, or ``None`` (default, which allows
            local loopback/in-process backends and refuses third-party cloud
            LLM backends).
        top_k_summary: Number of top coordinates summarized per feature in
            prompts and tool observations.

    Examples:
        >>> import json
        >>> from pyhealth.datasets import create_sample_dataset, get_dataloader
        >>> from pyhealth.interpret.methods import LLMAgentInterpreter
        >>> from pyhealth.models import MLP
        >>> samples = [
        ...     {
        ...         "patient_id": "p0",
        ...         "visit_id": "v0",
        ...         "conditions": ["c1", "c2"],
        ...         "labs": [1.0, 2.5, -0.5],
        ...         "label": 1,
        ...     },
        ...     {
        ...         "patient_id": "p1",
        ...         "visit_id": "v1",
        ...         "conditions": ["c3"],
        ...         "labs": [0.2, -1.0, 0.4],
        ...         "label": 0,
        ...     },
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples=samples,
        ...     input_schema={"conditions": "sequence", "labs": "tensor"},
        ...     output_schema={"label": "binary"},
        ...     dataset_name="synthetic_demo",
        ... )
        >>> model = MLP(dataset=dataset, embedding_dim=16, hidden_dim=16)
        >>> step = {"n": 0}
        >>> def stub_llm(system: str, prompt: str) -> str:
        ...     step["n"] += 1
        ...     if step["n"] % 2 == 1:
        ...         return json.dumps({"action": "tool", "tool": "read_gradients"})
        ...     return json.dumps({"action": "final", "use_cached": "gradients"})
        >>> agent = LLMAgentInterpreter(model, stub_llm, max_steps=3)
        >>> batch = next(iter(get_dataloader(dataset, batch_size=2, shuffle=False)))
        >>> attrs = agent.attribute(**batch)
        >>> sorted(attrs.keys())
        ['conditions', 'labs']
        >>> attrs["labs"].shape == batch["labs"].shape
        True
    """

    def __init__(
        self,
        model: BaseModel,
        llm: LLM,
        *,
        tools: Sequence[str] | None = None,
        interpreters: Mapping[str, BaseInterpreter] | None = None,
        max_steps: int = 6,
        use_embeddings: bool = True,
        sandbox_timeout: float = 30.0,
        credentialed_data: bool | None = None,
        top_k_summary: int = 16,
    ) -> None:
        super().__init__(model)
        if not callable(llm):
            raise TypeError("llm must be a callable taking (system, prompt) -> str")
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError("max_steps must be an integer >= 1")
        if sandbox_timeout <= 0:
            raise ValueError("sandbox_timeout must be > 0")
        if (
            isinstance(top_k_summary, bool)
            or not isinstance(top_k_summary, int)
            or top_k_summary < 1
        ):
            raise ValueError("top_k_summary must be an integer >= 1")

        if tools is None:
            resolved_tools = DEFAULT_AGENT_TOOLS
        else:
            if isinstance(tools, str):
                raise ValueError(
                    "tools must be a sequence of tool names (e.g. ('perturb_inputs',)), "
                    "not a bare string"
                )
            deduped = tuple(dict.fromkeys(tools))
            unknown = [t for t in deduped if t not in DEFAULT_AGENT_TOOLS]
            if unknown:
                raise ValueError(
                    f"Unknown tool(s) {unknown}; allowed tools are {DEFAULT_AGENT_TOOLS}"
                )
            resolved_tools = deduped

        self.llm: LLM = llm
        self.tools: tuple[str, ...] = resolved_tools
        self.max_steps: int = max_steps
        self.use_embeddings: bool = bool(use_embeddings)
        self.sandbox_timeout: float = float(sandbox_timeout)
        self.credentialed_data: bool | None = credentialed_data
        self.top_k_summary: int = top_k_summary

        self._interpreters: dict[str, BaseInterpreter] = {}
        if interpreters is not None:
            for name, interp in interpreters.items():
                norm_name = self._normalize_method_name(name)
                if norm_name in _RECURSIVE_NAMES or isinstance(
                    interp, LLMAgentInterpreter
                ):
                    raise ValueError(
                        "interpreters cannot contain LLMAgentInterpreter recursively"
                    )
                if not isinstance(interp, BaseInterpreter):
                    raise TypeError(
                        f"interpreters['{name}'] must inherit from BaseInterpreter"
                    )
                self._interpreters[norm_name] = interp

        self.last_usage: dict[str, Any] = {
            "llm_calls": 0,
            "prompt_tokens_est": 0,
            "completion_tokens_est": 0,
            "total_tokens_est": 0,
            "tool_calls": {},
            "wall_time_seconds": 0.0,
            "batch_size": 0,
            "fallback_samples": 0,
        }
        self.usage_history: list[dict[str, Any]] = []

        self._enforce_privacy_guard()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def attribute(
        self,
        target_class_idx: int | None = None,
        **data: Any,
    ) -> dict[str, torch.Tensor]:
        """Compute feature attributions for a dataloader batch via the LLM agent.

        Args:
            target_class_idx: Optional class index to explain. For single-logit
                binary classifiers, index ``0`` (the positive-class logit) is
                always explained. For multi-class or multi-label models, ``None``
                defaults to the model's predicted argmax class per sample.
            **data: Dataloader batch mapping ``model.feature_keys`` to tensors
                or processor tuples (such as StageNet ``(time, value)`` tuples).
                Identifier fields (e.g., ``patient_id``, ``visit_id``) and labels
                are ignored and never forwarded to the LLM or Python sandbox.

        Returns:
            Dictionary mapping each feature key in ``model.feature_keys`` to a
            floating-point attribution ``torch.Tensor`` on the model's device
            with the exact same shape as the input value tensor.

        Raises:
            PermissionError: If a third-party backend is used with credentialed
                data or with ``credentialed_data=None``.
            ValueError: If required feature keys are missing from ``data``, or
                discrete token features require an embedding model with
                ``use_embeddings=True`` and the model does not provide one.
        """
        t_start = time.perf_counter()
        self._enforce_privacy_guard(batch_kwargs=data)
        if hasattr(self.model, "eval"):
            self.model.eval()

        feature_keys = self._get_feature_keys()
        missing = [k for k in feature_keys if k not in data]
        if missing:
            raise ValueError(f"Missing required model feature keys in batch: {missing}")

        device = self._get_model_device()
        unpacked = self._unpack_batch(data, feature_keys, device)
        batch_size = next(iter(unpacked["values"].values())).shape[0]

        if (
            any(unpacked["is_token"].values())
            and self.use_embeddings
            and (
                not isinstance(self.model, Interpretable)
                or self.model.get_embedding_model() is None
            )
        ):
            raise ValueError(
                "Model must implement Interpretable with get_embedding_model() "
                "when use_embeddings=True on discrete token features."
            )

        # Forward pass on clean feature inputs only (no labels, no patient_id).
        base_logits, base_probs = self._forward_logits_and_probs(
            unpacked["raw_on_device"], unpacked["forward_tuples"], unpacked["has_processors"]
        )
        target_indices = self._resolve_target_indices(base_logits, target_class_idx)

        usage: dict[str, Any] = {
            "llm_calls": 0,
            "prompt_tokens_est": 0,
            "completion_tokens_est": 0,
            "total_tokens_est": 0,
            "tool_calls": {t: 0 for t in self.tools},
            "wall_time_seconds": 0.0,
            "batch_size": int(batch_size),
            "fallback_samples": 0,
        }

        per_sample_results: list[dict[str, torch.Tensor]] = []
        system_prompt = self._build_system_prompt()

        for b_idx in range(batch_size):
            t_idx = int(target_indices[b_idx].item())
            workspace = self._build_sample_workspace(
                b_idx=b_idx,
                feature_keys=feature_keys,
                unpacked=unpacked,
                device=device,
                target_class_idx=t_idx,
                base_logit=float(base_logits[b_idx, t_idx].item()),
                base_prob=float(base_probs[b_idx, t_idx].item()),
            )
            sample_attr, used_fallback = self._run_sample_agent(
                workspace=workspace,
                system_prompt=system_prompt,
                usage=usage,
            )
            if used_fallback:
                usage["fallback_samples"] += 1
            per_sample_results.append(sample_attr)

        batched_attributions: dict[str, torch.Tensor] = {}
        for key in feature_keys:
            stacked = torch.stack([res[key] for res in per_sample_results], dim=0)
            batched_attributions[key] = stacked.to(device=device, dtype=torch.float32)

        usage["total_tokens_est"] = (
            usage["prompt_tokens_est"] + usage["completion_tokens_est"]
        )
        usage["wall_time_seconds"] = time.perf_counter() - t_start
        self.last_usage = usage
        self.usage_history.append(
            {
                **usage,
                "tool_calls": dict(usage["tool_calls"]),
            }
        )
        return batched_attributions

    # ------------------------------------------------------------------
    # Privacy guard
    # ------------------------------------------------------------------
    def _is_credentialed(
        self, batch_kwargs: Mapping[str, Any] | None = None
    ) -> bool:
        if self.credentialed_data is True:
            return True
        if _detect_credentialed_dataset(self.model, batch_kwargs=batch_kwargs):
            return True
        if self.credentialed_data is False:
            return False
        return False

    def _enforce_privacy_guard(
        self, batch_kwargs: Mapping[str, Any] | None = None
    ) -> None:
        if not _is_third_party_llm(self.llm):
            return
        if self._is_credentialed(batch_kwargs):
            raise PermissionError(
                "Credentialed clinical data must never be sent to a third-party "
                "LLM API; use a local LLM endpoint (e.g. localhost vLLM/Ollama) "
                "or a local stub."
            )
        if self.credentialed_data is None:
            raise PermissionError(
                "Refusing to send feature values to a non-local third-party LLM "
                "API while credentialed_data=None because dataset names are "
                "user-supplied and cannot prove data is non-credentialed. Pass "
                "credentialed_data=False explicitly for open/synthetic data, or "
                "use a local loopback LLM endpoint."
            )

    # ------------------------------------------------------------------
    # Batch unpacking & model prediction helpers
    # ------------------------------------------------------------------
    def _get_feature_keys(self) -> list[str]:
        keys = getattr(self.model, "feature_keys", None)
        if keys:
            return list(keys)
        single = getattr(self.model, "feature_key", None)
        if isinstance(single, str) and single:
            return [single]
        raise ValueError("Model must expose non-empty feature_keys or feature_key")

    def _get_model_device(self) -> torch.device:
        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def _get_processor(self, key: str) -> Any | None:
        dataset = getattr(self.model, "dataset", None)
        processors = getattr(dataset, "input_processors", None)
        if isinstance(processors, Mapping) and key in processors:
            return processors[key]
        return None

    def _safe_prediction_mode(self, logits: torch.Tensor) -> str:
        try:
            return self._prediction_mode()
        except Exception:  # noqa: BLE001
            return "binary" if logits.shape[-1] == 1 else "multiclass"

    def _unpack_batch(
        self,
        data: Mapping[str, Any],
        feature_keys: list[str],
        device: torch.device,
    ) -> dict[str, Any]:
        raw_on_device: dict[str, Any] = {}
        forward_tuples: dict[str, tuple[torch.Tensor | None, ...]] = {}
        values: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        schemas: dict[str, tuple[str, ...]] = {}
        is_token: dict[str, bool] = {}
        has_processors = False

        for key in feature_keys:
            raw_feat = data[key]
            processor = self._get_processor(key)
            if processor is not None:
                has_processors = True
                schema = tuple(processor.schema())
            elif isinstance(raw_feat, tuple) and len(raw_feat) >= 2:
                schema = ("time", "value") + tuple(
                    f"aux_{i}" for i in range(len(raw_feat) - 2)
                )
            else:
                schema = ("value",)

            if isinstance(raw_feat, torch.Tensor):
                moved = raw_feat.to(device)
                raw_on_device[key] = moved
                feat_tuple: tuple[torch.Tensor | None, ...] = (moved,)
            elif isinstance(raw_feat, tuple):
                feat_tuple = tuple(
                    t.to(device) if isinstance(t, torch.Tensor) else t
                    for t in raw_feat
                )
                raw_on_device[key] = feat_tuple
            else:
                tensor_val = torch.as_tensor(raw_feat, device=device)
                raw_on_device[key] = tensor_val
                feat_tuple = (tensor_val,)

            val_idx = schema.index("value") if "value" in schema else len(feat_tuple) - 1
            val = feat_tuple[val_idx]
            if not isinstance(val, torch.Tensor):
                raise TypeError(
                    f"Feature '{key}' value component must be a torch.Tensor"
                )
            values[key] = val

            if processor is not None:
                tok = bool(processor.is_token())
            else:
                tok = not (
                    val.is_floating_point()
                    or val.is_complex()
                    or val.dtype == torch.bool
                )
            is_token[key] = tok
            schemas[key] = schema

            if "mask" in schema:
                mask_elem = feat_tuple[schema.index("mask")]
                if not isinstance(mask_elem, torch.Tensor):
                    raise TypeError(f"Feature '{key}' mask must be a torch.Tensor")
                mask = mask_elem
            elif tok:
                mask = (val != 0).int()
            elif val.dim() >= 3:
                mask = (val.abs().sum(dim=-1) != 0).int()
            else:
                mask = (val != 0).int()
            masks[key] = mask

            if "mask" in schema or processor is None:
                forward_tuples[key] = feat_tuple
            else:
                forward_tuples[key] = (*feat_tuple, mask)

        return {
            "raw_on_device": raw_on_device,
            "forward_tuples": forward_tuples,
            "values": values,
            "masks": masks,
            "schemas": schemas,
            "is_token": is_token,
            "has_processors": has_processors,
        }

    def _extract_logits_and_probs(
        self, outputs: Mapping[str, Any]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        logits = outputs.get("logit")
        probs = outputs.get("y_prob")
        if logits is None and probs is None:
            raise ValueError("Model output dictionary must contain 'logit' or 'y_prob'")

        if logits is not None and logits.dim() == 1:
            logits = logits.unsqueeze(-1)
        if probs is not None and probs.dim() == 1:
            probs = probs.unsqueeze(-1)

        if probs is None:
            assert logits is not None
            mode = self._safe_prediction_mode(logits)
            if mode in ("binary", "multilabel") or logits.shape[-1] == 1:
                probs = torch.sigmoid(logits)
            else:
                probs = torch.softmax(logits, dim=-1)
        elif logits is None:
            clamped = probs.clamp(1e-6, 1.0 - 1e-6)
            if clamped.shape[-1] == 1:
                logits = torch.logit(clamped)
            else:
                logits = torch.log(probs.clamp(min=1e-12))

        assert logits is not None and probs is not None
        return logits, probs

    def _forward_logits_and_probs(
        self,
        raw_inputs: Mapping[str, Any],
        forward_tuples: Mapping[str, tuple[torch.Tensor | None, ...]] | None = None,
        has_processors: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del forward_tuples, has_processors
        with torch.no_grad():
            outputs = self.model(**dict(raw_inputs))
        return self._extract_logits_and_probs(outputs)

    def _build_sample_workspace(
        self,
        *,
        b_idx: int,
        feature_keys: list[str],
        unpacked: Mapping[str, Any],
        device: torch.device,
        target_class_idx: int,
        base_logit: float,
        base_prob: float,
    ) -> _SampleWorkspace:
        raw_batch: dict[str, Any] = {}
        forward_tuples: dict[str, tuple[torch.Tensor | None, ...]] = {}
        values: dict[str, torch.Tensor] = {}
        masks: dict[str, torch.Tensor] = {}
        shapes: dict[str, tuple[int, ...]] = {}

        for key in feature_keys:
            raw_item = unpacked["raw_on_device"][key]
            if isinstance(raw_item, torch.Tensor):
                raw_batch[key] = raw_item[b_idx : b_idx + 1].clone()
            else:
                raw_batch[key] = tuple(
                    elem[b_idx : b_idx + 1].clone()
                    if isinstance(elem, torch.Tensor)
                    else elem
                    for elem in raw_item
                )

            fwd_item = unpacked["forward_tuples"][key]
            forward_tuples[key] = tuple(
                elem[b_idx : b_idx + 1].clone()
                if isinstance(elem, torch.Tensor)
                else elem
                for elem in fwd_item
            )

            sample_val = unpacked["values"][key][b_idx].detach().clone()
            sample_mask = unpacked["masks"][key][b_idx].detach().clone()
            values[key] = sample_val
            masks[key] = sample_mask
            shapes[key] = tuple(int(d) for d in sample_val.shape)

        return _SampleWorkspace(
            feature_keys=feature_keys,
            raw_batch=raw_batch,
            forward_tuples=forward_tuples,
            schemas=dict(unpacked["schemas"]),
            is_token=dict(unpacked["is_token"]),
            values=values,
            masks=masks,
            shapes=shapes,
            device=device,
            target_class_idx=target_class_idx,
            base_logit=base_logit,
            base_prob=base_prob,
        )

    # ------------------------------------------------------------------
    # Multi-turn agent loop
    # ------------------------------------------------------------------
    def _run_sample_agent(
        self,
        workspace: _SampleWorkspace,
        system_prompt: str,
        usage: dict[str, Any],
    ) -> tuple[dict[str, torch.Tensor], bool]:
        history: list[dict[str, Any]] = []

        for step_idx in range(self.max_steps):
            user_prompt = self._build_user_prompt(workspace, history, step_idx)
            usage["llm_calls"] += 1
            usage["prompt_tokens_est"] += _estimate_tokens(
                system_prompt
            ) + _estimate_tokens(user_prompt)

            reply = self.llm(system_prompt, user_prompt)
            usage["completion_tokens_est"] += _estimate_tokens(reply)

            try:
                action_obj = _extract_json_object(reply)
            except ValueError as exc:
                history.append(
                    {
                        "step": step_idx + 1,
                        "error": f"JSONParseError: {exc}",
                        "hint": (
                            "Reply with a single JSON object using action='tool' "
                            "or action='final'."
                        ),
                    }
                )
                continue

            action = str(action_obj.get("action", "")).strip().lower()
            has_tool = "tool" in action_obj and action != "final"
            is_final = action == "final" or (
                not has_tool
                and any(
                    k in action_obj
                    for k in ("attributions", "use_cached", "base", "weights")
                )
            )

            if is_final:
                try:
                    resolved = self._resolve_final_attributions(action_obj, workspace)
                    return resolved, False
                except (
                    ValueError,
                    TypeError,
                    KeyError,
                    IndexError,
                    OverflowError,
                    RuntimeError,
                ) as exc:
                    history.append(
                        {
                            "step": step_idx + 1,
                            "error": f"FinalAttributionError: {exc}",
                        }
                    )
                    continue

            if has_tool or action == "tool":
                tool_name = str(action_obj.get("tool", "")).strip()
                raw_args = action_obj.get("args")
                tool_args = raw_args if isinstance(raw_args, dict) else {}
                observation = self._dispatch_tool(
                    tool_name=tool_name,
                    args=tool_args,
                    workspace=workspace,
                    usage=usage,
                )
                logged_args = (
                    {"code_lines": len(str(tool_args.get("code", "")).splitlines())}
                    if tool_name == "run_python" and "code" in tool_args
                    else tool_args
                )
                history.append(
                    {
                        "step": step_idx + 1,
                        "tool": tool_name,
                        "args": logged_args,
                        "observation": observation,
                    }
                )
                continue

            history.append(
                {
                    "step": step_idx + 1,
                    "error": (
                        "Unrecognized JSON schema; specify {'action': 'tool', "
                        "'tool': ..., 'args': ...} or {'action': 'final', "
                        "'attributions': ...}."
                    ),
                }
            )

        logger.warning(
            "LLMAgentInterpreter reached max_steps=%d without a valid final "
            "response; using cached/zero fallback attributions.",
            self.max_steps,
        )
        return self._fallback_attributions(workspace), True

    # ------------------------------------------------------------------
    # Prompt construction (identifier-free)
    # ------------------------------------------------------------------
    def _build_system_prompt(self) -> str:
        tool_docs: dict[str, str] = {
            "perturb_inputs": (
                "- perturb_inputs: Probe counterfactual feature importance by "
                "modifying coordinates and measuring target logit/probability "
                "drops. Args: {'feature': '<key>', 'indices': [i, ...] | [[r, c], ...] "
                "| 'all', 'mode': 'zero'|'baseline'|'scale'|'replace', "
                "'keep_only': false, 'value': optional, 'scale': optional} or "
                "batched {'perturbations': [<spec>, ...]}."
            ),
            "read_gradients": (
                "- read_gradients: Compute signed input*gradient (steps=1) or "
                "path-integrated gradients (steps>1) for target logit and cache "
                "under 'gradients'. Args: {'features': optional [<key>, ...], "
                "'steps': 1}."
            ),
            "call_interpreter": (
                "- call_interpreter: Run an existing PyHealth attribution method "
                "('integrated_gradients'/'ig', 'deeplift', 'gim', 'ig_gim', "
                "'basic_gradient', 'shap', 'lime', 'random', or custom registered "
                "names) and cache under 'interpreter:<name>'. Args: {'method': "
                "'<name>', 'kwargs': optional {...}}."
            ),
            "run_python": (
                "- run_python: Execute sandboxed Python defining "
                "`def analyze(context): ...` (numpy, scipy, torch, math allowed; "
                "no file/network/OS access). `context` holds per-sample arrays "
                "without batch dim: 'shapes', 'is_token', 'values', 'masks', "
                "'base_logit', 'base_prob', 'target_class_idx', "
                "'cached_attributions', and 'perturbations'. Return a dict; if "
                "it includes `'attributions': {key: array_or_list}`, it is "
                "cached under 'python'. Args: {'code': '<python source>'}."
            ),
        }

        if self.tools:
            enabled_block = "\n".join(tool_docs[t] for t in self.tools)
            tool_instruction = (
                "Enabled tools:\n"
                f"{enabled_block}\n\n"
                "To invoke a tool, respond with JSON:\n"
                '{"action": "tool", "tool": "<tool_name>", "args": {...}}\n'
            )
        else:
            tool_instruction = (
                "No tools are enabled for this run. Respond directly with your "
                "final attribution JSON on step 1.\n"
            )

        return (
            "You are an interpretability agent computing faithful feature "
            "attributions for a PyHealth clinical prediction model.\n"
            "Positive attribution scores mark coordinates that increase the "
            "explained target class logit; negative scores mark coordinates that "
            "decrease it.\n\n"
            f"{tool_instruction}\n"
            "When ready to output final attributions matching each feature's "
            "per-sample shape, respond with a single JSON object in one of "
            "these forms:\n"
            '1) Explicit full or sparse attributions:\n'
            '   {"action": "final", "attributions": {"<key>": [...] or {"0": 0.5}}}\n'
            '2) Cached result (with optional sparse adjustments or weights):\n'
            '   {"action": "final", "use_cached": "python", '
            '"adjustments": {"<key>": {"0": 0.8}}}\n'
            '   {"action": "final", "weights": {"gradients": 0.5, '
            '"interpreter:integrated_gradients": 0.5}}\n'
            "Always reply with valid JSON only."
        )

    def _build_user_prompt(
        self,
        workspace: _SampleWorkspace,
        history: list[dict[str, Any]],
        step_idx: int,
    ) -> str:
        feature_summaries: dict[str, Any] = {}
        for key in workspace.feature_keys:
            val = workspace.values[key].detach().cpu()
            mask = workspace.masks[key].detach().cpu()
            shape = workspace.shapes[key]
            flat_val = val.reshape(-1)
            active_entries: list[dict[str, Any]] = []
            max_entries = self.top_k_summary * 2

            for flat_i in range(flat_val.numel()):
                v_num = _scalar_to_json(flat_val[flat_i])
                if workspace.is_token[key] and v_num == 0:
                    continue
                if not workspace.is_token[key] and v_num == 0 and flat_val.numel() > max_entries:
                    continue
                coord: int | list[int]
                if len(shape) == 1:
                    coord = flat_i
                else:
                    coord = [int(c) for c in np.unravel_index(flat_i, shape)]
                active_entries.append({"index": coord, "value": v_num})
                if len(active_entries) >= max_entries:
                    break

            feature_summaries[key] = {
                "shape": list(shape),
                "is_token": workspace.is_token[key],
                "num_elements": int(flat_val.numel()),
                "active_mask_count": int((mask != 0).sum().item()),
                "entries": active_entries,
            }

        payload: dict[str, Any] = {
            "model_class": type(self.model).__name__,
            "step": f"{step_idx + 1}/{self.max_steps}",
            "final_step_warning": step_idx == self.max_steps - 1,
            "enabled_tools": list(self.tools),
            "target_class_idx": workspace.target_class_idx,
            "base_logit": round(workspace.base_logit, 6),
            "base_prob": round(workspace.base_prob, 6),
            "features": feature_summaries,
            "cached_attributions": sorted(workspace.cached_attributions.keys()),
            "history": history,
        }
        return json.dumps(payload, ensure_ascii=True)

    # ------------------------------------------------------------------
    # Tool dispatch
    # ------------------------------------------------------------------
    def _dispatch_tool(
        self,
        *,
        tool_name: str,
        args: dict[str, Any],
        workspace: _SampleWorkspace,
        usage: dict[str, Any],
    ) -> dict[str, Any]:
        if tool_name not in DEFAULT_AGENT_TOOLS:
            return {
                "ok": False,
                "error": "UnknownToolError",
                "detail": (
                    f"Unknown tool '{tool_name}'. Enabled tools: {list(self.tools)}"
                ),
            }
        if tool_name not in self.tools:
            return {
                "ok": False,
                "error": "ToolDisabledError",
                "detail": (
                    f"Tool '{tool_name}' is disabled in this configuration. "
                    f"Enabled tools: {list(self.tools)}"
                ),
            }

        usage["tool_calls"][tool_name] = usage["tool_calls"].get(tool_name, 0) + 1

        try:
            if tool_name == "perturb_inputs":
                return self._tool_perturb_inputs(args, workspace)
            if tool_name == "read_gradients":
                return self._tool_read_gradients(args, workspace)
            if tool_name == "call_interpreter":
                return self._tool_call_interpreter(args, workspace)
            if tool_name == "run_python":
                return self._tool_run_python(args, workspace)
        except (
            TypeError,
            ValueError,
            KeyError,
            IndexError,
            OverflowError,
            RuntimeError,
        ) as exc:
            return {
                "ok": False,
                "error": "InvalidArgsError",
                "detail": f"{type(exc).__name__}: {exc}",
            }
        return {"ok": False, "error": "UnknownToolError"}

    # ------------------------------------------------------------------
    # Tool 1: perturb_inputs
    # ------------------------------------------------------------------
    def _tool_perturb_inputs(
        self, args: dict[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, Any]:
        batch_specs = args.get("perturbations")
        if isinstance(batch_specs, list):
            if not batch_specs:
                return {
                    "ok": False,
                    "error": "InvalidArgsError",
                    "detail": "'perturbations' list cannot be empty",
                }
            results = [
                self._run_single_perturbation(spec, workspace)
                if isinstance(spec, dict)
                else {
                    "ok": False,
                    "error": "InvalidArgsError",
                    "detail": "Each perturbation must be an object",
                }
                for spec in batch_specs
            ]
            return {
                "ok": True,
                "base_logit": round(workspace.base_logit, 6),
                "base_prob": round(workspace.base_prob, 6),
                "results": results,
            }
        return self._run_single_perturbation(args, workspace)

    def _run_single_perturbation(
        self, spec: dict[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, Any]:
        mode = str(spec.get("mode", "zero")).strip().lower()
        if mode not in {"zero", "baseline", "scale", "replace"}:
            return {
                "ok": False,
                "error": "InvalidModeError",
                "detail": f"Unsupported mode '{mode}'",
            }
        keep_only = bool(spec.get("keep_only", False))

        multi_features = spec.get("features")
        if isinstance(multi_features, dict) and multi_features:
            feature_map = dict(multi_features)
        else:
            feature = spec.get("feature")
            if not isinstance(feature, str) or feature not in workspace.feature_keys:
                return {
                    "ok": False,
                    "error": "InvalidFeatureError",
                    "detail": (
                        f"Feature '{feature}' not in model.feature_keys "
                        f"{workspace.feature_keys}"
                    ),
                }
            feature_map = {feature: spec.get("indices", "all")}

        perturbed_raw = dict(workspace.raw_batch)
        normalized_indices_report: dict[str, Any] = {}

        for feat_key, raw_indices in feature_map.items():
            if feat_key not in workspace.feature_keys:
                return {
                    "ok": False,
                    "error": "InvalidFeatureError",
                    "detail": f"Unknown feature '{feat_key}'",
                }
            shape = workspace.shapes[feat_key]
            try:
                selected_mask, norm_repr = self._build_selection_mask(
                    raw_indices, shape, workspace.device
                )
            except (ValueError, TypeError) as exc:
                return {
                    "ok": False,
                    "error": "InvalidIndicesError",
                    "detail": str(exc),
                }

            perturb_mask = ~selected_mask if keep_only else selected_mask
            orig_val = workspace.values[feat_key]
            try:
                new_val = self._apply_tensor_perturbation(
                    orig_val=orig_val,
                    perturb_mask=perturb_mask,
                    is_token=workspace.is_token[feat_key],
                    mode=mode,
                    value=spec.get("value"),
                    scale=spec.get("scale"),
                )
            except (TypeError, ValueError, OverflowError) as exc:
                return {
                    "ok": False,
                    "error": "InvalidArgsError",
                    "detail": str(exc),
                }
            perturbed_raw[feat_key] = self._inject_sample_value(
                workspace.raw_batch[feat_key],
                workspace.schemas[feat_key],
                new_val.unsqueeze(0),
            )
            normalized_indices_report[feat_key] = norm_repr

        try:
            logits, probs = self._forward_logits_and_probs(perturbed_raw)
        except RuntimeError:
            # Models using pack_padded_sequence (e.g. RNN) require >= 1 non-PAD
            # token per sequence; retry preserving UNK at the first valid token.
            fallback_raw = dict(perturbed_raw)
            for feat_key in feature_map:
                if workspace.is_token[feat_key]:
                    cur_val = self._extract_sample_value(
                        fallback_raw[feat_key], workspace.schemas[feat_key]
                    )
                    if not (cur_val != 0).any():
                        fixed = cur_val.clone()
                        orig_nz = (workspace.values[feat_key] != 0).nonzero()
                        if len(orig_nz) > 0:
                            fixed[(0, *tuple(orig_nz[0].tolist()))] = 1
                        else:
                            fixed.reshape(-1)[0] = 1
                        fallback_raw[feat_key] = self._inject_sample_value(
                            fallback_raw[feat_key], workspace.schemas[feat_key], fixed
                        )
            try:
                logits, probs = self._forward_logits_and_probs(fallback_raw)
            except RuntimeError as exc:
                return {
                    "ok": False,
                    "error": "ModelForwardError",
                    "detail": str(exc),
                }

        t_idx = workspace.target_class_idx
        pert_logit = float(logits[0, t_idx].item())
        pert_prob = float(probs[0, t_idx].item())
        logit_drop = workspace.base_logit - pert_logit
        prob_drop = workspace.base_prob - pert_prob

        record: dict[str, Any] = {
            "ok": True,
            "mode": mode,
            "keep_only": keep_only,
            "base_logit": round(workspace.base_logit, 6),
            "base_prob": round(workspace.base_prob, 6),
            "perturbed_logit": round(pert_logit, 6),
            "perturbed_prob": round(pert_prob, 6),
            "logit_drop": round(logit_drop, 6),
            "prob_drop": round(prob_drop, 6),
        }
        if len(feature_map) == 1:
            only_key = next(iter(feature_map))
            record["feature"] = only_key
            record["indices"] = normalized_indices_report[only_key]
        else:
            record["features"] = normalized_indices_report

        workspace.perturbations.append(dict(record))
        return record

    def _build_selection_mask(
        self,
        raw_indices: Any,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> tuple[torch.Tensor, Any]:
        if raw_indices == "all" or raw_indices is None:
            return torch.ones(shape, dtype=torch.bool, device=device), "all"

        mask = torch.zeros(shape, dtype=torch.bool, device=device)
        flat_mask = mask.reshape(-1)
        numel = flat_mask.numel()

        if isinstance(raw_indices, (int, np.integer)) and not isinstance(
            raw_indices, bool
        ):
            items: list[Any] = [int(raw_indices)]
        elif isinstance(raw_indices, str):
            items = [raw_indices]
        elif isinstance(raw_indices, (list, tuple)):
            # Distinguish a single multi-dim coordinate [r, c] from a list of specs
            if (
                len(shape) > 1
                and len(raw_indices) == len(shape)
                and all(
                    isinstance(x, (int, np.integer)) and not isinstance(x, bool)
                    for x in raw_indices
                )
            ):
                items = [list(raw_indices)]
            else:
                items = list(raw_indices)
        else:
            raise TypeError(
                f"Unsupported indices format: {type(raw_indices).__name__}"
            )

        normalized: list[Any] = []
        for item in items:
            parsed = _parse_index_spec(item, shape)
            if isinstance(parsed, int):
                if parsed < 0 or parsed >= numel:
                    raise ValueError(
                        f"Flat index {parsed} out of bounds for shape {shape}"
                    )
                flat_mask[parsed] = True
                normalized.append(parsed)
            else:
                mask[parsed] = True
                normalized.append(list(parsed))
        return mask, normalized

    @staticmethod
    def _apply_tensor_perturbation(
        *,
        orig_val: torch.Tensor,
        perturb_mask: torch.Tensor,
        is_token: bool,
        mode: str,
        value: Any,
        scale: Any,
    ) -> torch.Tensor:
        if isinstance(value, bool) or isinstance(scale, bool):
            raise TypeError("Boolean is not a valid numeric perturbation argument")
        out = orig_val.clone()
        if not perturb_mask.any():
            return out

        if is_token:
            if mode == "zero":
                rep_int = 0
            elif mode == "baseline":
                rep_int = 1 if value is None else int(value)
            elif mode == "replace":
                rep_int = 0 if value is None else int(value)
            elif mode == "scale":
                if scale is None:
                    rep_int = 0
                else:
                    s_val = float(scale)
                    if not math.isfinite(s_val):
                        raise ValueError("Perturbation 'scale' must be finite")
                    rep_int = 0 if s_val == 0.0 else 1
            else:
                rep_int = 0
            replacement = torch.full_like(out, rep_int)
            return torch.where(perturb_mask, replacement, out)

        out_float = out.float()
        if mode == "zero":
            replacement_f = torch.zeros_like(out_float)
        elif mode in {"baseline", "replace"}:
            fill_val = 0.0 if value is None else float(value)
            if not math.isfinite(fill_val):
                raise ValueError("Perturbation 'value' must be finite")
            replacement_f = torch.full_like(out_float, fill_val)
        elif mode == "scale":
            factor = 0.0 if scale is None else float(scale)
            if not math.isfinite(factor):
                raise ValueError("Perturbation 'scale' must be finite")
            replacement_f = out_float * factor
        else:
            replacement_f = torch.zeros_like(out_float)
        return torch.where(perturb_mask, replacement_f, out_float).to(dtype=orig_val.dtype)

    @staticmethod
    def _extract_sample_value(
        raw_entry: Any, schema: tuple[str, ...]
    ) -> torch.Tensor:
        if isinstance(raw_entry, torch.Tensor):
            return raw_entry
        val_idx = schema.index("value") if "value" in schema else len(raw_entry) - 1
        return raw_entry[val_idx]

    @staticmethod
    def _inject_sample_value(
        raw_entry: Any, schema: tuple[str, ...], batched_value: torch.Tensor
    ) -> Any:
        if isinstance(raw_entry, torch.Tensor):
            return batched_value
        val_idx = schema.index("value") if "value" in schema else len(raw_entry) - 1
        return (*raw_entry[:val_idx], batched_value, *raw_entry[val_idx + 1 :])

    # ------------------------------------------------------------------
    # Tool 2: read_gradients
    # ------------------------------------------------------------------
    def _tool_read_gradients(
        self, args: dict[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, Any]:
        req_features = args.get("features")
        if req_features is None:
            target_keys = list(workspace.feature_keys)
        elif isinstance(req_features, list) and all(
            isinstance(k, str) for k in req_features
        ):
            unknown = [k for k in req_features if k not in workspace.feature_keys]
            if unknown:
                return {
                    "ok": False,
                    "error": "InvalidFeatureError",
                    "detail": f"Unknown feature keys: {unknown}",
                }
            target_keys = list(dict.fromkeys(req_features))
        else:
            return {
                "ok": False,
                "error": "InvalidArgsError",
                "detail": "'features' must be a list of feature key strings",
            }

        raw_steps = args.get("steps", 1)
        if isinstance(raw_steps, bool) or not isinstance(raw_steps, int) or raw_steps < 1:
            return {
                "ok": False,
                "error": "InvalidArgsError",
                "detail": "'steps' must be an integer >= 1",
            }
        steps = min(raw_steps, 200)

        use_emb = (
            self.use_embeddings
            and isinstance(self.model, Interpretable)
            and self.model.get_embedding_model() is not None
        )
        if not use_emb and any(workspace.is_token[k] for k in target_keys):
            return {
                "ok": False,
                "error": "UnsupportedGradientMode",
                "detail": (
                    "Discrete token features require an Interpretable model with "
                    "use_embeddings=True; use perturb_inputs instead."
                ),
            }

        grad_attrs = self._compute_sample_gradients(
            workspace=workspace,
            target_keys=target_keys,
            steps=steps,
            use_emb=use_emb,
        )

        existing = dict(workspace.cached_attributions.get("gradients", {}))
        for k in workspace.feature_keys:
            if k in grad_attrs:
                existing[k] = grad_attrs[k]
            elif k not in existing:
                existing[k] = torch.zeros(
                    workspace.shapes[k], dtype=torch.float32, device=workspace.device
                )
        workspace.cached_attributions["gradients"] = existing
        workspace.cache_aliases["gradients"] = "gradients"

        subset_view = {k: existing[k] for k in target_keys}
        return {
            "ok": True,
            "cached_as": "gradients",
            "steps": steps,
            "features": self._summarize_attributions(workspace, subset_view),
        }

    def _compute_sample_gradients(
        self,
        *,
        workspace: _SampleWorkspace,
        target_keys: list[str],
        steps: int,
        use_emb: bool,
    ) -> dict[str, torch.Tensor]:
        target_set = set(target_keys)
        t_idx = torch.tensor(
            [workspace.target_class_idx], dtype=torch.long, device=workspace.device
        )

        with torch.enable_grad():
            if use_emb:
                assert isinstance(self.model, Interpretable)
                emb_model = self.model.get_embedding_model()
                assert emb_model is not None

                token_keys = {k for k in workspace.feature_keys if workspace.is_token[k]}
                raw_batched = {
                    k: workspace.values[k].unsqueeze(0) for k in workspace.feature_keys
                }

                xs: dict[str, torch.Tensor] = {}
                bs: dict[str, torch.Tensor] = {}

                if token_keys:
                    tok_vals = {k: raw_batched[k] for k in token_keys}
                    tok_bases = {k: torch.ones_like(raw_batched[k]) for k in token_keys}
                    with torch.no_grad():
                        emb_tok_vals = emb_model(tok_vals)
                        emb_tok_bases = emb_model(tok_bases)
                    for k in token_keys:
                        xs[k] = emb_tok_vals[k].detach()
                        bs[k] = emb_tok_bases[k].detach()

                for k in workspace.feature_keys:
                    if k not in token_keys:
                        xs[k] = raw_batched[k].detach().float()
                        bs[k] = torch.zeros_like(xs[k])

                avg_grads = {k: torch.zeros_like(xs[k]) for k in target_keys}
                alphas = (
                    [1.0]
                    if steps == 1
                    else [step_i / steps for step_i in range(steps + 1)]
                )

                for alpha in alphas:
                    leaf_tensors: dict[str, torch.Tensor] = {}
                    fwd_inputs = dict(workspace.forward_tuples)

                    for k in workspace.feature_keys:
                        schema = workspace.schemas[k]
                        val_idx = (
                            schema.index("value")
                            if "value" in schema
                            else len(fwd_inputs[k]) - 1
                        )
                        if k in target_set:
                            interp = (bs[k] + alpha * (xs[k] - bs[k])).detach()
                            interp.requires_grad_(True)
                            interp.retain_grad()
                            leaf_tensors[k] = interp
                            if k in token_keys:
                                emb_val = interp
                            else:
                                emb_val = emb_model({k: interp})[k]
                        else:
                            with torch.no_grad():
                                if k in token_keys:
                                    emb_val = xs[k]
                                else:
                                    emb_val = emb_model({k: xs[k]})[k]
                        fwd_inputs[k] = (
                            *fwd_inputs[k][:val_idx],
                            emb_val,
                            *fwd_inputs[k][val_idx + 1 :],
                        )

                    self.model.zero_grad(set_to_none=True)
                    outputs = self.model.forward_from_embedding(**fwd_inputs)
                    logits, _ = self._extract_logits_and_probs(outputs)
                    scalar = logits.gather(1, t_idx.unsqueeze(1)).squeeze(1).sum()
                    scalar.backward()

                    for k in target_keys:
                        grad = leaf_tensors[k].grad
                        if grad is not None:
                            avg_grads[k] += grad.detach()

                self.model.zero_grad(set_to_none=True)
                result: dict[str, torch.Tensor] = {}
                denom = float(len(alphas))
                for k in target_keys:
                    attr = (xs[k] - bs[k]) * (avg_grads[k] / denom)
                    if k in token_keys and attr.dim() >= 3:
                        attr = attr.sum(dim=-1)
                    mapped = self._reshape_to_sample(attr.squeeze(0), workspace.shapes[k])
                    result[k] = mapped.detach().to(
                        device=workspace.device, dtype=torch.float32
                    )
                return result

            # Raw continuous forward path for non-Interpretable or use_embeddings=False
            xs_raw = {
                k: workspace.values[k].unsqueeze(0).detach().float()
                for k in target_keys
            }
            bs_raw = {k: torch.zeros_like(xs_raw[k]) for k in target_keys}
            avg_grads_raw = {k: torch.zeros_like(xs_raw[k]) for k in target_keys}
            alphas = (
                [1.0]
                if steps == 1
                else [step_i / steps for step_i in range(steps + 1)]
            )

            for alpha in alphas:
                leaves: dict[str, torch.Tensor] = {}
                fwd_raw = dict(workspace.raw_batch)
                for k in target_keys:
                    interp = (bs_raw[k] + alpha * (xs_raw[k] - bs_raw[k])).detach()
                    interp.requires_grad_(True)
                    interp.retain_grad()
                    leaves[k] = interp
                    fwd_raw[k] = self._inject_sample_value(
                        fwd_raw[k], workspace.schemas[k], interp
                    )

                self.model.zero_grad(set_to_none=True)
                outputs = self.model(**fwd_raw)
                logits, _ = self._extract_logits_and_probs(outputs)
                scalar = logits.gather(1, t_idx.unsqueeze(1)).squeeze(1).sum()
                scalar.backward()

                for k in target_keys:
                    grad = leaves[k].grad
                    if grad is not None:
                        avg_grads_raw[k] += grad.detach()

            self.model.zero_grad(set_to_none=True)
            denom = float(len(alphas))
            return {
                k: self._reshape_to_sample(
                    ((xs_raw[k] - bs_raw[k]) * (avg_grads_raw[k] / denom)).squeeze(0),
                    workspace.shapes[k],
                )
                .detach()
                .to(device=workspace.device, dtype=torch.float32)
                for k in target_keys
            }

    # ------------------------------------------------------------------
    # Tool 3: call_interpreter
    # ------------------------------------------------------------------
    @staticmethod
    def _normalize_method_name(name: str) -> str:
        return re.sub(r"[\s\-]+", "_", name.strip().lower())

    def _resolve_interpreter_instance(
        self, raw_name: str, extra_kwargs: dict[str, Any]
    ) -> tuple[str, BaseInterpreter, dict[str, Any]]:
        norm = self._normalize_method_name(raw_name)
        if norm in _RECURSIVE_NAMES:
            raise PermissionError(
                "LLMAgentInterpreter cannot call itself recursively."
            )

        if norm in self._interpreters and not extra_kwargs:
            return norm, self._interpreters[norm], {}

        canonical = _INTERPRETER_ALIASES.get(norm, norm)
        if canonical in _RECURSIVE_NAMES:
            raise PermissionError(
                "LLMAgentInterpreter cannot call itself recursively."
            )

        if canonical in self._interpreters and not extra_kwargs:
            return canonical, self._interpreters[canonical], {}

        cls = self._load_builtin_interpreter_class(canonical)
        if cls is None:
            if norm in self._interpreters:
                return norm, self._interpreters[norm], extra_kwargs
            if canonical in self._interpreters:
                return canonical, self._interpreters[canonical], extra_kwargs
            available = sorted(
                set(_INTERPRETER_ALIASES.values()) | set(self._interpreters.keys())
            )
            raise ValueError(
                f"Unknown interpreter '{raw_name}'. Available methods: {available}"
            )

        init_sig = inspect.signature(cls.__init__)
        init_params = set(init_sig.parameters.keys()) - {"self", "model"}
        attr_sig = inspect.signature(cls.attribute)
        attr_params = set(attr_sig.parameters.keys()) - {"self"}

        init_kwargs: dict[str, Any] = {}
        attr_kwargs: dict[str, Any] = {}
        if "use_embeddings" in init_params:
            init_kwargs["use_embeddings"] = self.use_embeddings

        for k, v in extra_kwargs.items():
            if k in attr_params:
                attr_kwargs[k] = v
            elif k in init_params:
                init_kwargs[k] = v

        can_reuse_cached = not any(k in init_params for k in extra_kwargs)
        if can_reuse_cached and canonical in self._interpreters:
            return canonical, self._interpreters[canonical], attr_kwargs

        instance = cls(self.model, **init_kwargs)
        if can_reuse_cached:
            self._interpreters[canonical] = instance
        return canonical, instance, attr_kwargs

    @staticmethod
    def _load_builtin_interpreter_class(
        canonical: str,
    ) -> type[BaseInterpreter] | None:
        if canonical == "integrated_gradients":
            from .integrated_gradients import IntegratedGradients

            return IntegratedGradients
        if canonical == "deeplift":
            from .deeplift import DeepLift

            return DeepLift
        if canonical == "gim":
            from .gim import GIM

            return GIM
        if canonical == "ig_gim":
            from .ig_gim import IntegratedGradientGIM

            return IntegratedGradientGIM
        if canonical == "basic_gradient":
            from .basic_gradient import BasicGradientSaliencyMaps

            return BasicGradientSaliencyMaps
        if canonical == "shap":
            from .shap import ShapExplainer

            return ShapExplainer
        if canonical == "lime":
            from .lime import LimeExplainer

            return LimeExplainer
        if canonical == "random":
            from .baseline import RandomBaseline

            return RandomBaseline
        if canonical == "chefer":
            from .chefer import CheferRelevance

            return CheferRelevance
        if canonical == "attention_rollout":
            from .attention_rollout import AttentionRollout

            return AttentionRollout
        if canonical == "raw_attention":
            from .raw_attention import RawAttention

            return RawAttention
        if canonical == "grad_cam":
            from .grad_cam import GradCAM

            return GradCAM
        return None

    def _tool_call_interpreter(
        self, args: dict[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, Any]:
        raw_method = args.get("method") or args.get("name")
        if not isinstance(raw_method, str) or not raw_method.strip():
            return {
                "ok": False,
                "error": "InvalidArgsError",
                "detail": "call_interpreter requires a non-empty 'method' string",
            }
        raw_kwargs = args.get("kwargs")
        extra_kwargs = dict(raw_kwargs) if isinstance(raw_kwargs, dict) else {}

        try:
            canonical, interp, attr_kwargs = self._resolve_interpreter_instance(
                raw_method, extra_kwargs
            )
        except PermissionError as exc:
            return {
                "ok": False,
                "error": "RecursiveInterpreterError",
                "detail": str(exc),
            }
        except (ValueError, TypeError) as exc:
            return {
                "ok": False,
                "error": "InterpreterResolutionError",
                "detail": str(exc),
            }

        if isinstance(interp, LLMAgentInterpreter):
            return {
                "ok": False,
                "error": "RecursiveInterpreterError",
                "detail": "LLMAgentInterpreter cannot call itself recursively.",
            }

        call_data: dict[str, Any] = dict(workspace.raw_batch)
        attr_sig = inspect.signature(interp.attribute)
        accepts_var_kw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD
            for p in attr_sig.parameters.values()
        )
        if "target_class_idx" in attr_sig.parameters or accepts_var_kw:
            call_data["target_class_idx"] = workspace.target_class_idx
        call_data.update(attr_kwargs)

        try:
            with torch.enable_grad():
                raw_out = interp.attribute(**call_data)
        except Exception as exc:  # noqa: BLE001
            self.model.zero_grad(set_to_none=True)
            return {
                "ok": False,
                "error": type(exc).__name__,
                "detail": f"Interpreter '{canonical}' raised {type(exc).__name__}",
            }
        self.model.zero_grad(set_to_none=True)

        sample_attrs: dict[str, torch.Tensor] = {}
        for key in workspace.feature_keys:
            if key in raw_out:
                t = raw_out[key].detach()
                shape = workspace.shapes[key]
                # BasicGradientSaliencyMaps reduces channels by max, returning
                # one spatial map per image. Restore channels for this tool only.
                if canonical == "basic_gradient" and t.shape == (1, *shape[1:]):
                    t = t.expand(shape).clone()
                sample_attrs[key] = self._reshape_to_sample(t, shape).to(
                    device=workspace.device, dtype=torch.float32
                )
            else:
                sample_attrs[key] = torch.zeros(
                    workspace.shapes[key],
                    dtype=torch.float32,
                    device=workspace.device,
                )

        cache_key = f"interpreter:{canonical}"
        workspace.cached_attributions[cache_key] = sample_attrs
        workspace.cache_aliases[cache_key] = cache_key
        workspace.cache_aliases[canonical] = cache_key
        norm_alias = self._normalize_method_name(raw_method)
        workspace.cache_aliases[norm_alias] = cache_key
        workspace.cache_aliases[f"interpreter:{norm_alias}"] = cache_key

        return {
            "ok": True,
            "method": canonical,
            "cached_as": cache_key,
            "features": self._summarize_attributions(workspace, sample_attrs),
        }

    # ------------------------------------------------------------------
    # Tool 4: run_python
    # ------------------------------------------------------------------
    def _tool_run_python(
        self, args: dict[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, Any]:
        code = args.get("code")
        if not isinstance(code, str) or not code.strip():
            return {
                "ok": False,
                "error": "InvalidArgsError",
                "detail": "run_python requires non-empty Python 'code' defining analyze(context)",
            }

        _, SandboxError, run_sandboxed, static_check = _get_sandbox_api()
        problems = static_check(code, "analyze")
        if problems:
            return {
                "ok": False,
                "error": "StaticCheckError",
                "problems": problems,
            }

        context_payload: dict[str, Any] = {
            "shapes": {k: tuple(v) for k, v in workspace.shapes.items()},
            "is_token": dict(workspace.is_token),
            "values": {
                k: workspace.values[k].detach().cpu().numpy()
                for k in workspace.feature_keys
            },
            "masks": {
                k: workspace.masks[k].detach().cpu().numpy()
                for k in workspace.feature_keys
            },
            "base_logit": float(workspace.base_logit),
            "base_prob": float(workspace.base_prob),
            "target_class_idx": int(workspace.target_class_idx),
            "cached_attributions": {
                c_name: {
                    k: tensor.detach().cpu().numpy()
                    for k, tensor in c_map.items()
                }
                for c_name, c_map in workspace.cached_attributions.items()
            },
            "perturbations": [dict(p) for p in workspace.perturbations],
        }

        try:
            sandbox_out = run_sandboxed(
                code,
                f"{__name__}:_run_agent_python",
                {"context": context_payload},
                timeout=self.sandbox_timeout,
                label="llm_agent_interpret",
            )
        except SandboxError as err:
            return {
                "ok": False,
                "error": "SandboxError",
                "detail": err.brief,
            }

        obs: dict[str, Any] = {"ok": True}
        if sandbox_out.get("attributions") is not None:
            py_attrs: dict[str, torch.Tensor] = {}
            returned_map = sandbox_out["attributions"]
            for key in workspace.feature_keys:
                if key in returned_map:
                    py_attrs[key] = torch.as_tensor(
                        returned_map[key],
                        dtype=torch.float32,
                        device=workspace.device,
                    )
                else:
                    py_attrs[key] = torch.zeros(
                        workspace.shapes[key],
                        dtype=torch.float32,
                        device=workspace.device,
                    )
            workspace.cached_attributions["python"] = py_attrs
            workspace.cache_aliases["python"] = "python"
            obs["cached_as"] = "python"
            obs["features"] = self._summarize_attributions(workspace, py_attrs)

        if sandbox_out.get("result") is not None:
            obs["result"] = sandbox_out["result"]
        return obs

    # ------------------------------------------------------------------
    # Summarization, final attribution parsing, and fallbacks
    # ------------------------------------------------------------------
    def _summarize_attributions(
        self,
        workspace: _SampleWorkspace,
        attr_map: Mapping[str, torch.Tensor],
    ) -> dict[str, Any]:
        summary: dict[str, Any] = {}
        for key, tensor in attr_map.items():
            cpu_attr = tensor.detach().cpu().float()
            flat = cpu_attr.reshape(-1)
            val_flat = workspace.values[key].detach().cpu().reshape(-1)
            shape = workspace.shapes[key]

            k_count = min(self.top_k_summary, flat.numel())
            if k_count > 0:
                _, top_indices = torch.topk(flat.abs(), k=k_count)
                top_list: list[dict[str, Any]] = []
                for idx_t in top_indices:
                    fi = int(idx_t.item())
                    coord: int | list[int]
                    if len(shape) == 1:
                        coord = fi
                    else:
                        coord = [int(c) for c in np.unravel_index(fi, shape)]
                    top_list.append(
                        {
                            "index": coord,
                            "value": _scalar_to_json(val_flat[fi]),
                            "attribution": round(float(flat[fi].item()), 6),
                        }
                    )
            else:
                top_list = []

            summary[key] = {
                "shape": list(shape),
                "l1_norm": round(float(flat.abs().sum().item()), 6),
                "l2_norm": round(
                    float(torch.linalg.vector_norm(flat).item()), 6
                ),
                "sum": round(float(flat.sum().item()), 6),
                "top_k": top_list,
            }
        return summary

    def _lookup_cached_source(
        self, name: str, workspace: _SampleWorkspace
    ) -> dict[str, torch.Tensor]:
        key = name.strip()
        if key in workspace.cached_attributions:
            return workspace.cached_attributions[key]
        norm = self._normalize_method_name(key)
        if norm in workspace.cache_aliases:
            target = workspace.cache_aliases[norm]
            return workspace.cached_attributions[target]
        if key.lower() in workspace.cache_aliases:
            target = workspace.cache_aliases[key.lower()]
            return workspace.cached_attributions[target]
        raise ValueError(
            f"Cached attribution '{name}' not found; available: "
            f"{sorted(workspace.cached_attributions.keys())}"
        )

    def _resolve_final_attributions(
        self, action_obj: Mapping[str, Any], workspace: _SampleWorkspace
    ) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {
            k: torch.zeros(
                workspace.shapes[k], dtype=torch.float32, device=workspace.device
            )
            for k in workspace.feature_keys
        }
        has_source = False

        weights_spec = action_obj.get("weights")
        if isinstance(weights_spec, Mapping) and weights_spec:
            for src_name, weight in weights_spec.items():
                src_map = self._lookup_cached_source(str(src_name), workspace)
                w = float(weight)
                for k in workspace.feature_keys:
                    out[k] = out[k] + w * src_map[k]
            has_source = True

        cached_ref = action_obj.get("use_cached") or action_obj.get("base")
        if isinstance(cached_ref, str) and cached_ref.strip():
            src_map = self._lookup_cached_source(cached_ref, workspace)
            for k in workspace.feature_keys:
                out[k] = src_map[k].clone()
            has_source = True

        raw_attrs = action_obj.get("attributions")
        if isinstance(raw_attrs, Mapping):
            unknown = sorted(set(raw_attrs.keys()) - set(workspace.feature_keys))
            if unknown:
                raise ValueError(f"Unknown feature keys in attributions: {unknown}")
            for k, spec in raw_attrs.items():
                out[k] = self._apply_attribution_update(
                    base=out[k],
                    spec=spec,
                    shape=workspace.shapes[k],
                    device=workspace.device,
                )
            has_source = True

        raw_adj = action_obj.get("adjustments")
        if isinstance(raw_adj, Mapping):
            unknown = sorted(set(raw_adj.keys()) - set(workspace.feature_keys))
            if unknown:
                raise ValueError(f"Unknown feature keys in adjustments: {unknown}")
            for k, spec in raw_adj.items():
                out[k] = self._apply_attribution_update(
                    base=out[k],
                    spec=spec,
                    shape=workspace.shapes[k],
                    device=workspace.device,
                )
            has_source = True

        if not has_source:
            raise ValueError(
                "Final response must provide 'attributions', 'use_cached', or 'weights'"
            )

        for k in workspace.feature_keys:
            out[k] = torch.nan_to_num(
                out[k], nan=0.0, posinf=0.0, neginf=0.0
            ).to(device=workspace.device, dtype=torch.float32)
        return out

    def _apply_attribution_update(
        self,
        *,
        base: torch.Tensor,
        spec: Any,
        shape: tuple[int, ...],
        device: torch.device,
    ) -> torch.Tensor:
        if isinstance(spec, Mapping):
            updated = base.clone()
            flat = updated.reshape(-1)
            numel = flat.numel()
            for idx_key, val in spec.items():
                try:
                    coord = _parse_index_spec(idx_key, shape)
                except (TypeError, ValueError) as exc:
                    raise ValueError(str(exc)) from exc
                fval = float(val)
                if isinstance(coord, int):
                    if coord < 0 or coord >= numel:
                        raise ValueError(
                            f"Sparse index {coord} out of bounds for shape {shape}"
                        )
                    flat[coord] = fval
                else:
                    updated[coord] = fval
            return updated

        tensor = torch.as_tensor(spec, dtype=torch.float32, device=device)
        return self._reshape_to_sample(tensor, shape)

    @staticmethod
    def _reshape_to_sample(
        tensor: torch.Tensor, expected_shape: tuple[int, ...]
    ) -> torch.Tensor:
        if tuple(tensor.shape) == expected_shape:
            return tensor.float()
        if tuple(tensor.shape) == (1, *expected_shape):
            return tensor.squeeze(0).float()
        expected_numel = int(math.prod(expected_shape)) if expected_shape else 1
        if tensor.numel() == expected_numel:
            return tensor.reshape(expected_shape).float()
        raise ValueError(
            f"Cannot reshape attribution of shape {tuple(tensor.shape)} "
            f"to expected sample shape {expected_shape}"
        )

    def _fallback_attributions(
        self, workspace: _SampleWorkspace
    ) -> dict[str, torch.Tensor]:
        if "python" in workspace.cached_attributions:
            return {
                k: workspace.cached_attributions["python"][k].clone()
                for k in workspace.feature_keys
            }

        sources = [
            cmap
            for cname, cmap in workspace.cached_attributions.items()
            if cname == "gradients" or cname.startswith("interpreter:")
        ]
        if sources:
            averaged: dict[str, torch.Tensor] = {}
            n_src = float(len(sources))
            for k in workspace.feature_keys:
                acc = torch.zeros(
                    workspace.shapes[k],
                    dtype=torch.float32,
                    device=workspace.device,
                )
                for src in sources:
                    acc = acc + src[k]
                averaged[k] = acc / n_src
            return averaged

        return {
            k: torch.zeros(
                workspace.shapes[k], dtype=torch.float32, device=workspace.device
            )
            for k in workspace.feature_keys
        }


__all__ = ["DEFAULT_AGENT_TOOLS", "LLMAgentInterpreter"]
