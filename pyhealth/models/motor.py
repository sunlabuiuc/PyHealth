"""MOTOR, a time-to-event EHR foundation model, in plain PyTorch.

MOTOR (Steinberg et al., "MOTOR: A Time-To-Event Foundation Model For
Structured Medical Records", ICLR 2024; https://arxiv.org/abs/2301.03150)
pretrains an autoregressive transformer on longitudinal EHR timelines with a
piecewise-exponential survival objective across thousands of future clinical
events (e.g., 8,192 outcomes in the paper). Its published checkpoint is the
gated ``StanfordShahLab/motor-t-base`` Hugging Face repo, built for femr 0.2.x
(https://github.com/som-shahlab/femr, Apache-2.0).

This module reimplements femr 0.2's MOTOR architecture in plain PyTorch on top
of :class:`~pyhealth.models.EHRFoundationModelBase` without femr or xformers:

- flat (``nn.Embedding``) and hierarchical (``nn.EmbeddingBag`` over ontology
  ancestors, normalized units, numeric quantile bins and text values) femr
  ``dictionary.msgpack`` tokenizers with same-day deduplication;
- age-based rotary position embeddings, local causal banded attention, RMSNorm
  and parallel attention / feed-forward layers matching femr's
  ``FEMRTransformer``;
- MOTOR's piecewise-exponential time-to-event head (:class:`MOTORTaskHead`),
  supporting both femr 0.2.3 (``final_layer`` + ``task_layer``) and femr 0.2.4
  (adding ``RMSNorm`` and ``task_time_bias``), exact piecewise-exponential
  negative log-likelihood loss (:func:`compute_motor_targets`), and analytical
  survival / cumulative incidence probabilities over arbitrary horizons;
- ``"frozen"`` (cached linear probe) and ``"finetune"`` (end-to-end) modes
  compatible with :class:`~pyhealth.tasks.EHRFoundationModelTask` and
  :class:`~pyhealth.trainer.Trainer`.
"""

from __future__ import annotations

import bisect
import contextlib
import json
import logging
import math
import os
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import date, datetime, timedelta
from typing import Any

import numpy as np
import torch
from torch import nn

from ..datasets import SampleDataset
from .clmbr import (
    CLMBRConfig,
    CLMBRLayer,
    RMSNorm,
    age_rotary_embedding,
    local_causal_mask,
)
from .ehr_fm import EHRFoundationModelBase, TokenizedTimeline, as_value

logger = logging.getLogger(__name__)

MOTOR_T_BASE = "StanfordShahLab/motor-t-base"


def _require(module: str) -> Any:
    """Imports an optional dependency, with an install hint if missing."""
    import importlib

    try:
        return importlib.import_module(module)
    except ImportError as e:  # pragma: no cover - depends on the environment
        raise ImportError(
            f"{module} is not installed; MOTOR needs it to load checkpoints: "
            "`pip install huggingface-hub safetensors msgpack`"
        ) from e


def normalize_unit(unit: Any) -> str | None:
    """Normalizes a measurement unit string as in femr's hierarchical tokenizer.

    Lowercases and removes spaces; returns ``None`` for missing or empty units.

    Args:
        unit: Raw unit value from an event tuple.

    Returns:
        Normalized unit string, or ``None``.

    Examples:
        >>> normalize_unit(" mg / dL "), normalize_unit("")
        ('mg/dl', None)
    """
    if not unit or not isinstance(unit, str):
        return None
    normalized = unit.lower().replace(" ", "")
    return normalized or None


def _as_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, date):
        return datetime(value.year, value.month, value.day)
    raise TypeError(f"event times must be datetimes, not {type(value).__name__}")


def _parse_bin_edge(value: Any, is_last: bool) -> float:
    """Parses a time-bin boundary from JSON or Python values."""
    if value is None:
        if is_last:
            return float("inf")
        raise ValueError("only the final time_bins boundary may be None")
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("inf", "+inf", "infinity", "+infinity"):
            return float("inf")
    return float(value)


# ---------------------------------------------------------------------------
# configs
# ---------------------------------------------------------------------------
@dataclass
class MOTORConfig(CLMBRConfig):
    """The ``transformer_config`` of a femr 0.2 MOTOR ``FEMRModel``.

    Inherits all fields and strict checkpoint validation from
    :class:`~pyhealth.models.CLMBRConfig`, and supports both flat
    (``is_hierarchical=False``) and hierarchical (``is_hierarchical=True``)
    vocabularies.

    Examples:
        >>> config = MOTORConfig.from_dict({"transformer_config": {
        ...     "vocab_size": 128, "is_hierarchical": True, "n_layers": 2}})
        >>> config.vocab_size, config.is_hierarchical, config.n_layers
        (128, True, 2)
    """


@dataclass
class MOTORTaskConfig:
    """The ``task_config`` of a femr 0.2 MOTOR time-to-event pretraining head.

    Stores the piecewise-exponential pretraining outcomes (code name and
    empirical baseline event rate per second), bin edges in seconds
    (``[0, ..., inf]``), and low-rank projection width ``final_layer_size``.

    Args:
        pretraining_task_info: Sequence of ``(code, base_rate)`` pairs where
            ``base_rate > 0`` is the empirical event rate per second used to
            initialize ``task_layer.bias = log2(base_rate)``.
        time_bins: Strictly increasing bin boundaries in seconds of length
            ``num_time_bins + 1`` starting at ``>= 0`` (typically ``0.0`` to
            ``float("inf")``).
        final_layer_size: Width of the per-time-bin representation fed to
            ``task_layer``.
        use_norm: Apply :class:`RMSNorm` before ``task_layer`` (femr 0.2.4).
        use_time_bias: Add a learned ``(1, num_time_bins, num_tasks)`` bias
            parameter (femr 0.2.4).

    Examples:
        >>> cfg = MOTORTaskConfig(
        ...     pretraining_task_info=[("SNOMED/1", 1e-7), ("SNOMED/2", 2e-7)],
        ...     time_bins=[0.0, 86400.0, float("inf")],
        ...     final_layer_size=16,
        ... )
        >>> cfg.num_time_bins, cfg.num_tasks
        (2, 2)
    """

    pretraining_task_info: list[tuple[str, float]]
    time_bins: list[float]
    final_layer_size: int
    use_norm: bool = False
    use_time_bias: bool = False

    def __post_init__(self) -> None:
        self.pretraining_task_info = [
            (str(code), float(rate)) for code, rate in self.pretraining_task_info
        ]
        if not self.pretraining_task_info:
            raise ValueError("pretraining_task_info must not be empty")
        for code, rate in self.pretraining_task_info:
            if not math.isfinite(rate) or rate <= 0.0:
                raise ValueError(
                    f"baseline rate for task {code!r} must be finite and > 0, "
                    f"got {rate!r}"
                )
        parsed_bins = [
            _parse_bin_edge(v, i == len(self.time_bins) - 1)
            for i, v in enumerate(self.time_bins)
        ]
        if len(parsed_bins) < 2:
            raise ValueError("time_bins must contain at least 2 boundaries")
        if parsed_bins[0] < 0.0 or not math.isfinite(parsed_bins[0]):
            raise ValueError(
                f"time_bins[0] must be finite and >= 0, got {parsed_bins[0]!r}"
            )
        for i in range(len(parsed_bins) - 1):
            lo, hi = parsed_bins[i], parsed_bins[i + 1]
            if i < len(parsed_bins) - 2 and not math.isfinite(hi):
                raise ValueError(
                    "only the final time_bins boundary may be infinite"
                )
            if not (hi > lo):
                raise ValueError(
                    f"time_bins must be strictly increasing, got {lo} then {hi}"
                )
        self.time_bins = parsed_bins
        self.final_layer_size = int(self.final_layer_size)
        if self.final_layer_size < 1:
            raise ValueError("final_layer_size must be positive")

    @property
    def num_time_bins(self) -> int:
        """Number of piecewise-exponential time intervals."""
        return len(self.time_bins) - 1

    @property
    def num_tasks(self) -> int:
        """Number of pretraining time-to-event outcomes."""
        return len(self.pretraining_task_info)

    @classmethod
    def from_dict(cls, config: Mapping[str, Any]) -> MOTORTaskConfig:
        """Reads a femr ``config.json``, ``task_config``, or ``task_kwargs``.

        Args:
            config: Parsed JSON dictionary containing ``task_config`` or
                ``task_kwargs`` or direct ``MOTORTaskConfig`` fields.

        Returns:
            A validated :class:`MOTORTaskConfig`.

        Examples:
            >>> cfg = MOTORTaskConfig.from_dict({
            ...     "task_config": {
            ...         "task_type": "motor",
            ...         "task_kwargs": {
            ...             "pretraining_task_info": [["SNOMED/1", 1e-7]],
            ...             "time_bins": [0.0, 86400.0, "Infinity"],
            ...             "final_layer_size": 8,
            ...         },
            ...     }
            ... })
            >>> cfg.time_bins[-1]
            inf
        """
        if "task_config" in config and config["task_config"] is not None:
            config = config["task_config"]
        if "task_type" in config and config["task_type"] not in ("", "motor"):
            raise ValueError(
                f"expected task_type 'motor', got {config['task_type']!r}"
            )
        kwargs = config.get("task_kwargs", config)
        return cls(
            pretraining_task_info=kwargs["pretraining_task_info"],
            time_bins=kwargs["time_bins"],
            final_layer_size=kwargs["final_layer_size"],
            use_norm=bool(kwargs.get("use_norm", False)),
            use_time_bias=bool(kwargs.get("use_time_bias", False)),
        )


# ---------------------------------------------------------------------------
# timeline & tokenizer
# ---------------------------------------------------------------------------
@dataclass
class MOTORTimeline(TokenizedTimeline):
    """A tokenized MOTOR timeline supporting both flat and hierarchical tokens.

    In flat mode (``bag_ids is None``), ``ids`` holds one token id per event
    step. In hierarchical mode, each step maps to a weighted bag of token ids
    packed in CSR format (``bag_ids``, ``bag_weights``, ``bag_offsets``), while
    ``ids`` stores the first token id of each step so ``len(ids)`` equals the
    number of timeline steps.

    Examples:
        >>> t = MOTORTimeline(
        ...     ids=[1, 2], ages=[0.0, 1.0], extra=[0.0, 0.1],
        ...     bag_ids=[1, 0, 2], bag_weights=[0.5, 0.5, 1.0],
        ...     bag_offsets=[0, 2, 3], n_events=2,
        ... )
        >>> len(t.ids), len(t.bag_offsets)
        (2, 3)
    """

    bag_ids: list[int] | None = None
    bag_weights: list[float] | None = None
    bag_offsets: list[int] | None = None

    def key(self) -> bytes:
        """Deterministic bytes identifying this timeline for embedding caching."""
        if self.bag_ids is None:
            return super().key()
        parts = [
            b"H",
            np.asarray(self.bag_ids, dtype=np.int64).tobytes(),
            np.asarray(self.bag_weights, dtype=np.float64).tobytes(),
            np.asarray(self.bag_offsets, dtype=np.int64).tobytes(),
        ]
        for values in (self.ages, self.extra):
            parts.append(
                b"|"
                if values is None
                else np.asarray(values, dtype=np.float64).tobytes()
            )
        return b"#".join(parts)


def _ontology_parents(ontology: Any, code: str, cache: dict[str, tuple[str, ...]]
                      ) -> tuple[str, ...]:
    """Resolves all ancestors (including ``code``) for a hierarchical code."""
    cached = cache.get(code)
    if cached is not None:
        return cached
    if hasattr(ontology, "get_all_parents") and callable(ontology.get_all_parents):
        parents = tuple(ontology.get_all_parents(code))
    elif callable(ontology):
        parents = tuple(ontology(code))
    elif isinstance(ontology, Mapping):
        visited: list[str] = []
        seen: set[str] = {code}
        queue: deque[str] = deque([code])
        while queue:
            cur = queue.popleft()
            visited.append(cur)
            for parent in ontology.get(cur, ()):
                if parent not in seen:
                    seen.add(parent)
                    queue.append(parent)
        parents = tuple(visited)
    else:
        raise TypeError(
            "ontology must provide get_all_parents(code), be a callable, or be "
            f"a Mapping[str, Iterable[str]], got {type(ontology).__name__}"
        )
    cache[code] = parents
    return parents


class MOTORTokenizer:
    """Reimplementation of femr 0.2's flat and hierarchical ``FEMRTokenizer``.

    Reads femr's ``dictionary.msgpack`` with keys ``vocab``,
    ``is_hierarchical``, and ``age_stats``.

    - When ``is_hierarchical`` is ``False``, lookup follows femr's flat rules:
      numeric values match half-open ``[val_start, val_end)`` entries for the
      same code, text values match ``(code, text)`` entries, and valueless
      events match ``code`` entries.
    - When ``is_hierarchical`` is ``True``, each event maps to a weighted bag
      for ``nn.EmbeddingBag(mode="sum")``: all in-vocabulary ontology ancestors
      of the code each get weight ``1 / len(matched_codes)``, and any matching
      normalized unit, global numeric quantile bin (via ``bisect``), or text
      value appends an additional token with weight ``1.0``.

    In both modes, an event whose tokens have all already appeared on the same
    calendar day is dropped, matching femr's ``BatchCreator``.

    Args:
        dictionary: Parsed ``dictionary.msgpack`` mapping.
        ontology: Required when ``is_hierarchical=True``. Accepts a
            ``femr.ontology.Ontology`` (any object with ``get_all_parents``), a
            callable ``code -> Iterable[str]``, or a parent mapping
            ``{code: Iterable[str]}`` (transitively closed, always including
            ``code`` itself).

    Examples:
        >>> dictionary = {
        ...     "is_hierarchical": True,
        ...     "age_stats": {"mean": 0.0, "std": 1.0},
        ...     "vocab": [
        ...         {"type": "code", "code_string": "ROOT"},
        ...         {"type": "code", "code_string": "CHILD"},
        ...         {"type": "numeric", "val_start": float("-inf"), "val_end": 5.0},
        ...         {"type": "numeric", "val_start": 5.0, "val_end": float("inf")},
        ...         {"type": "text", "text_string": "mg/dl"},
        ...     ],
        ... }
        >>> tok = MOTORTokenizer(dictionary, ontology={"CHILD": ["ROOT"]})
        >>> tok.event_to_features("CHILD", 6.0, "mg/dL")
        ([1, 0, 4, 3], [0.5, 0.5, 1.0, 1.0])
    """

    def __init__(
        self,
        dictionary: Mapping[str, Any],
        ontology: Any = None,
    ) -> None:
        self.dictionary = dictionary
        self.is_hierarchical = bool(dictionary.get("is_hierarchical", False))
        if self.is_hierarchical and ontology is None:
            raise ValueError(
                "hierarchical MOTOR dictionaries require an ontology "
                "(femr Ontology, callable, or parent mapping)"
            )
        self.ontology = ontology
        self._parent_cache: dict[str, tuple[str, ...]] = {}

        vocab = dictionary["vocab"]
        self.vocab_size = len(vocab)
        self._codes: dict[str, int] = {}
        self._numeric_flat: dict[str, list[tuple[float, float, int]]] = {}
        self._text_flat: dict[tuple[str, str], int] = {}
        self._text_hier: dict[str, int] = {}
        self._numeric_values: list[float] = []
        self._numeric_indices: list[int] = []

        if not self.is_hierarchical:
            for i, entry in enumerate(vocab):
                kind = entry.get("type")
                if kind == "code":
                    self._codes[entry["code_string"]] = i
                elif kind == "numeric":
                    self._numeric_flat.setdefault(entry["code_string"], []).append(
                        (float(entry["val_start"]), float(entry["val_end"]), i)
                    )
                elif kind == "text":
                    self._text_flat[(entry["code_string"], entry["text_string"])] = i
                elif kind != "unused":
                    raise ValueError(
                        f"unknown femr dictionary entry type {kind!r} at index {i}"
                    )
        else:
            numeric_entries: list[tuple[float, int]] = []
            for i, entry in enumerate(vocab):
                kind = entry.get("type")
                if kind == "code":
                    self._codes[entry["code_string"]] = i
                elif kind == "numeric":
                    numeric_entries.append((float(entry["val_start"]), i))
                elif kind == "text":
                    self._text_hier[entry["text_string"]] = i
                elif kind != "unused":
                    raise ValueError(
                        f"unknown femr dictionary entry type {kind!r} at index {i}"
                    )
            numeric_entries.sort()
            if numeric_entries:
                self._numeric_values = [val for val, _ in numeric_entries[1:]]
                self._numeric_indices = [idx for _, idx in numeric_entries]

        stats = dictionary.get("age_stats") or {}
        self.has_age_stats = "mean" in stats and "std" in stats
        self.age_mean = float(stats.get("mean", 0.0))
        self.age_std = float(stats.get("std", 1.0)) or 1.0

    @classmethod
    def from_file(cls, path: str, ontology: Any = None) -> MOTORTokenizer:
        """Loads a ``dictionary.msgpack`` file (requires ``msgpack``).

        Examples:
            >>> MOTORTokenizer.from_file("dictionary.msgpack")  # doctest: +SKIP
        """
        msgpack = _require("msgpack")
        with open(path, "rb") as f:
            return cls(msgpack.load(f), ontology=ontology)

    def __len__(self) -> int:
        return self.vocab_size

    def normalize_age(self, age: timedelta) -> float:
        """femr's normalized age: ``(seconds - mean) / std``."""
        return (age.total_seconds() - self.age_mean) / self.age_std

    def event_to_features(
        self, code: str, value: Any = None, unit: Any = None
    ) -> tuple[list[int], list[float] | None]:
        """Maps one event to ``(token_ids, weights)``.

        Returns ``([], None)`` in flat mode or ``([], [])`` in hierarchical
        mode when no dictionary entry matches.
        """
        parsed = as_value(value)
        if not self.is_hierarchical:
            if isinstance(parsed, float):
                for start, end, index in self._numeric_flat.get(code, ()):
                    if start <= parsed < end:
                        return [index], None
                return [], None
            if isinstance(parsed, str):
                index = self._text_flat.get((code, parsed))
                return ([index], None) if index is not None else ([], None)
            index = self._codes.get(code)
            return ([index], None) if index is not None else ([], None)

        parents = _ontology_parents(self.ontology, code, self._parent_cache)
        codes: list[int] = []
        seen_codes: set[int] = set()
        for parent in parents:
            index = self._codes.get(parent)
            if index is not None and index not in seen_codes:
                seen_codes.add(index)
                codes.append(index)
        weights: list[float] = [1.0 / len(codes) for _ in codes]

        norm_unit = normalize_unit(unit)
        if norm_unit is not None:
            unit_idx = self._text_hier.get(norm_unit)
            if unit_idx is not None:
                codes.append(unit_idx)
                weights.append(1.0)

        if isinstance(parsed, float) and self._numeric_indices:
            bin_pos = bisect.bisect(self._numeric_values, parsed)
            codes.append(self._numeric_indices[bin_pos])
            weights.append(1.0)
        elif isinstance(parsed, str):
            text_idx = self._text_hier.get(parsed)
            if text_idx is not None:
                codes.append(text_idx)
                weights.append(1.0)

        return codes, weights

    def encode_timeline(
        self,
        events: Sequence[Sequence[Any]],
        birth: Any = None,
        max_length: int | None = None,
    ) -> MOTORTimeline:
        """Encodes ``(timestamp, code, value, unit)`` events into a timeline.

        Args:
            events: Time-ordered event tuples.
            birth: Patient birth datetime; defaults to the first event's time.
            max_length: Keep only the most recent ``max_length`` steps.

        Returns:
            A :class:`MOTORTimeline` ready for :class:`MOTORTransformer`.
        """
        ids: list[int] = []
        ages: list[float] = []
        normed: list[float] = []
        unknown: list[str] = []
        bag_ids: list[int] = []
        bag_weights: list[float] = []
        bag_offsets: list[int] = [0]

        if not events:
            return MOTORTimeline(
                ids=[],
                ages=[],
                extra=[],
                bag_ids=[] if self.is_hierarchical else None,
                bag_weights=[] if self.is_hierarchical else None,
                bag_offsets=[0] if self.is_hierarchical else None,
                n_events=0,
                n_unknown=0,
                unknown_codes=[],
            )

        birth_dt = _as_datetime(birth if birth is not None else events[0][0])
        day = None
        seen: set[int] = set()

        for event in events:
            when = _as_datetime(event[0])
            if when.date() != day:
                day, seen = when.date(), set()
            code = event[1]
            value = event[2] if len(event) > 2 else None
            unit = event[3] if len(event) > 3 else None
            features, weights = self.event_to_features(code, value, unit)
            if not features:
                unknown.append(code)
                continue
            if all(feature in seen for feature in features):
                continue
            seen.update(features)

            age = when - birth_dt
            ids.append(features[0])
            ages.append(age / timedelta(days=1))
            normed.append(self.normalize_age(age))
            if self.is_hierarchical:
                assert weights is not None
                bag_ids.extend(features)
                bag_weights.extend(weights)
                bag_offsets.append(len(bag_ids))

        if max_length is not None and len(ids) > max_length:
            start = len(ids) - max_length
            ids = ids[start:]
            ages = ages[start:]
            normed = normed[start:]
            if self.is_hierarchical:
                bag_start = bag_offsets[start]
                bag_ids = bag_ids[bag_start:]
                bag_weights = bag_weights[bag_start:]
                bag_offsets = [off - bag_start for off in bag_offsets[start:]]

        return MOTORTimeline(
            ids=ids,
            ages=ages,
            extra=normed,
            bag_ids=bag_ids if self.is_hierarchical else None,
            bag_weights=bag_weights if self.is_hierarchical else None,
            bag_offsets=bag_offsets if self.is_hierarchical else None,
            n_events=len(events),
            n_unknown=len(unknown),
            unknown_codes=unknown,
        )


# ---------------------------------------------------------------------------
# backbone
# ---------------------------------------------------------------------------
class MOTORTransformer(nn.Module):
    """femr 0.2's ``FEMRTransformer`` supporting flat and hierarchical inputs.

    Matches femr's published parameter names (without the ``transformer.``
    prefix): ``embed`` when ``is_hierarchical=False`` and ``embed_bag``
    (``nn.EmbeddingBag(mode="sum", include_last_offset=True)``) when
    ``is_hierarchical=True``, followed by ``in_norm``, local-causal
    age-rotary ``layers``, and ``out_norm``.

    Args:
        config: Transformer configuration (:class:`MOTORConfig` or
            :class:`~pyhealth.models.CLMBRConfig`).

    Examples:
        >>> config = MOTORConfig(vocab_size=10, is_hierarchical=True,
        ...                      hidden_size=8, intermediate_size=16,
        ...                      n_heads=2, n_layers=1)
        >>> model = MOTORTransformer(config)
        >>> out = model.forward_hierarchical(
        ...     bag_tokens=torch.tensor([1, 2, 3]),
        ...     bag_offsets=torch.tensor([0, 2, 3]),
        ...     bag_weights=torch.tensor([0.5, 0.5, 1.0]),
        ...     ages=torch.tensor([[0.0, 1.0]]),
        ...     normed_ages=torch.tensor([[0.0, 0.1]]),
        ...     lengths=torch.tensor([2]),
        ... )
        >>> out.shape
        torch.Size([1, 2, 8])
    """

    def __init__(self, config: CLMBRConfig) -> None:
        super().__init__()
        if config.hidden_size % config.n_heads:
            raise ValueError("hidden_size must be divisible by n_heads")
        self.config = config
        self.in_norm = RMSNorm(config.hidden_size)
        self.out_norm = RMSNorm(config.hidden_size)
        if not config.is_hierarchical:
            self.embed = nn.Embedding(config.vocab_size, config.hidden_size)
        else:
            self.embed_bag = nn.EmbeddingBag(
                num_embeddings=config.vocab_size,
                embedding_dim=config.hidden_size,
                mode="sum",
                include_last_offset=True,
            )
        self.layers = nn.ModuleList(
            CLMBRLayer(config) for _ in range(config.n_layers)
        )

    def _encode_embeddings(
        self,
        x: torch.Tensor,
        ages: torch.Tensor,
        normed_ages: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        x = self.in_norm(x)
        head = self.config.hidden_size // self.config.n_heads
        sin, cos = age_rotary_embedding(ages, head, x.dtype)
        mask = local_causal_mask(lengths, x.shape[1], self.config.attention_width)
        for layer in self.layers:
            x = x + layer(x, normed_ages, sin, cos, mask)
        return self.out_norm(x)

    def forward(
        self,
        tokens: torch.Tensor,
        ages: torch.Tensor,
        normed_ages: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Final hidden states for flat ``[B, L]`` right-padded token batches."""
        if self.config.is_hierarchical:
            raise RuntimeError(
                "hierarchical MOTORTransformer expects forward_hierarchical()"
            )
        x = self.embed(tokens)
        return self._encode_embeddings(x, ages, normed_ages, lengths)

    def forward_hierarchical(
        self,
        bag_tokens: torch.Tensor,
        bag_offsets: torch.Tensor,
        bag_weights: torch.Tensor,
        ages: torch.Tensor,
        normed_ages: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        """Final hidden states for hierarchical ``EmbeddingBag`` batches.

        Args:
            bag_tokens: 1D packed token ids across all real steps in the batch.
            bag_offsets: 1D CSR offsets of length ``sum(lengths) + 1``.
            bag_weights: 1D per-token weights matching ``bag_tokens``.
            ages: ``[B, L]`` ages in days.
            normed_ages: ``[B, L]`` normalized ages.
            lengths: ``[B]`` real step counts per sample.

        Returns:
            ``[B, L, hidden_size]`` hidden states.
        """
        if not self.config.is_hierarchical:
            raise RuntimeError(
                "flat MOTORTransformer expects forward(tokens, ...)"
            )
        batch_size, max_len = ages.shape
        device = ages.device
        dtype = self.embed_bag.weight.dtype
        x = torch.zeros(
            (batch_size, max_len, self.config.hidden_size),
            device=device,
            dtype=dtype,
        )
        total_steps = int(lengths.sum().item())
        if total_steps > 0:
            packed = self.embed_bag(
                bag_tokens,
                bag_offsets,
                per_sample_weights=bag_weights.to(dtype),
            )
            row_idx = torch.repeat_interleave(
                torch.arange(batch_size, device=device), lengths
            )
            starts = torch.cumsum(lengths, dim=0) - lengths
            col_idx = torch.arange(
                total_steps, device=device
            ) - torch.repeat_interleave(starts, lengths)
            x = x.index_put((row_idx, col_idx), packed)
        return self._encode_embeddings(x, ages, normed_ages, lengths)


# ---------------------------------------------------------------------------
# piecewise-exponential time-to-event head & targets
# ---------------------------------------------------------------------------
def compute_motor_targets(
    event_times: torch.Tensor,
    censor_times: torch.Tensor,
    time_bins: Sequence[float],
    event_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Builds MOTOR's piecewise-exponential survival targets ``(log_time, is_event)``.

    Matches femr's ``MOTORTask.cleanup``: for each sample ``n``, time bin
    ``[b_p, b_{p+1})``, and task ``m``, computes the exposure duration spent at
    risk inside the bin (truncated at the event time if uncensored or at the
    censoring time otherwise), its base-2 logarithm (``-inf`` when exposure is
    zero so ``exp2(logit + log_time) == 0``), and whether the event occurred in
    that bin.

    Args:
        event_times: ``[N, M]`` time-to-event in seconds (``0`` for censored
            entries unless ``event_mask`` is given).
        censor_times: ``[N]`` right-censoring duration in seconds (``>= 0``).
        time_bins: Strictly increasing bin boundaries ``[b_0, ..., b_P]``.
        event_mask: Optional ``[N, M]`` boolean tensor marking uncensored
            events. Defaults to ``event_times > 0``.

    Returns:
        ``(log_time, is_event)``, each of shape ``[N, P, M]``.

    Examples:
        >>> log_t, is_ev = compute_motor_targets(
        ...     event_times=torch.tensor([[10.0, 0.0]]),
        ...     censor_times=torch.tensor([20.0]),
        ...     time_bins=[0.0, 8.0, 32.0, float("inf")],
        ... )
        >>> log_t.shape, is_ev[0, :, 0].tolist()
        (torch.Size([1, 3, 2]), [False, True, False])
    """
    if event_times.dim() != 2:
        raise ValueError(
            f"event_times must have shape [N, M], got {tuple(event_times.shape)}"
        )
    if censor_times.dim() != 1 or censor_times.shape[0] != event_times.shape[0]:
        raise ValueError(
            f"censor_times must have shape [{event_times.shape[0]}], "
            f"got {tuple(censor_times.shape)}"
        )
    if len(time_bins) < 2:
        raise ValueError("time_bins must contain at least 2 boundaries")

    device = event_times.device
    ev_t = event_times.to(torch.float32)
    cen_t = censor_times.to(device=device, dtype=torch.float32)
    if event_mask is None:
        is_event_global = ev_t > 0
    else:
        is_event_global = event_mask.to(device=device, dtype=torch.bool)

    n_samples, n_tasks = ev_t.shape
    num_bins = len(time_bins) - 1
    log_time = torch.empty(
        (n_samples, num_bins, n_tasks), device=device, dtype=torch.float32
    )
    is_event = torch.zeros(
        (n_samples, num_bins, n_tasks), device=device, dtype=torch.bool
    )
    neg_inf = torch.tensor(float("-inf"), device=device, dtype=torch.float32)

    for p in range(num_bins):
        start = float(time_bins[p])
        end = float(time_bins[p + 1])
        width = float(end - start)
        censor_in_bin = (cen_t.unsqueeze(-1) - start).clamp(min=0.0, max=width)
        event_in_bin = (ev_t - start).clamp(min=0.0, max=width)
        time_in_bin = torch.where(is_event_global, event_in_bin, censor_in_bin)
        positive = time_in_bin > 0
        safe_time = torch.where(positive, time_in_bin, torch.ones_like(time_in_bin))
        log_time[:, p, :] = torch.where(positive, torch.log2(safe_time), neg_inf)
        is_event[:, p, :] = is_event_global & (ev_t >= start) & (ev_t < end)

    return log_time, is_event


class MOTORTaskHead(nn.Module):
    """Piecewise-exponential time-to-event survival head of MOTOR (arXiv:2301.03150).

    Projects each hidden representation ``h`` of width ``hidden_size`` into
    ``num_time_bins`` vectors of width ``final_layer_size``, then applies a
    shared linear ``task_layer`` to produce base-2 log-hazard rates
    ``ell[n, p, m]`` for every bin ``p`` and clinical outcome ``m``. The
    hazard on interval ``[b_p, b_{p+1})`` is ``lambda_{p, m} = 2 ** ell_{p, m}``.

    Supports both femr 0.2.3 (``final_layer`` + ``task_layer``) and femr 0.2.4
    (``use_norm=True`` for ``RMSNorm`` before ``task_layer`` and
    ``use_time_bias=True`` for a per-bin task bias). Parameter names match
    published ``task_model.*`` keys.

    Args:
        hidden_size: Backbone embedding width.
        pretraining_task_info: Sequence of ``(code, base_rate)`` pairs.
        time_bins: Strictly increasing time-bin edges in seconds.
        final_layer_size: Low-rank per-bin feature width.
        use_norm: Apply :class:`RMSNorm` to per-bin features before
            ``task_layer``.
        use_time_bias: Add learned ``task_time_bias`` parameter.

    Examples:
        >>> head = MOTORTaskHead(
        ...     hidden_size=8,
        ...     pretraining_task_info=[("SNOMED/1", 1e-6), ("SNOMED/2", 2e-6)],
        ...     time_bins=[0.0, 86400.0, float("inf")],
        ...     final_layer_size=4,
        ... )
        >>> features = torch.randn(2, 8)
        >>> surv = head.survival_probability(features, horizons=86400.0)
        >>> surv.shape
        torch.Size([2, 2])
    """

    def __init__(
        self,
        hidden_size: int,
        pretraining_task_info: Sequence[tuple[str, float]],
        time_bins: Sequence[float],
        final_layer_size: int,
        use_norm: bool = False,
        use_time_bias: bool = False,
    ) -> None:
        super().__init__()
        cfg = MOTORTaskConfig(
            pretraining_task_info=list(pretraining_task_info),
            time_bins=list(time_bins),
            final_layer_size=final_layer_size,
            use_norm=use_norm,
            use_time_bias=use_time_bias,
        )
        self.task_config = cfg
        self.task_codes: tuple[str, ...] = tuple(
            code for code, _ in cfg.pretraining_task_info
        )
        self.task_to_index: dict[str, int] = {
            code: i for i, code in enumerate(self.task_codes)
        }
        self.num_time_bins = cfg.num_time_bins
        self.num_tasks = cfg.num_tasks
        self.final_layer_size = cfg.final_layer_size
        self.use_norm = cfg.use_norm
        self.use_time_bias = cfg.use_time_bias

        self.final_layer = nn.Linear(
            hidden_size, self.num_time_bins * self.final_layer_size
        )
        self.task_layer = nn.Linear(self.final_layer_size, self.num_tasks)
        rates = torch.tensor(
            [rate for _, rate in cfg.pretraining_task_info], dtype=torch.float32
        )
        with torch.no_grad():
            self.task_layer.bias.copy_(torch.log2(rates))

        if self.use_norm:
            self.norm: RMSNorm | None = RMSNorm(self.final_layer_size)
        else:
            self.norm = None
        if self.use_time_bias:
            self.task_time_bias: nn.Parameter | None = nn.Parameter(
                torch.zeros(1, self.num_time_bins, self.num_tasks)
            )
        else:
            self.task_time_bias = None

        self.register_buffer(
            "time_bins",
            torch.tensor(cfg.time_bins, dtype=torch.float64),
            persistent=False,
        )

    @classmethod
    def from_config(
        cls, hidden_size: int, task_config: MOTORTaskConfig
    ) -> MOTORTaskHead:
        """Constructs a :class:`MOTORTaskHead` from a :class:`MOTORTaskConfig`.

        Examples:
            >>> cfg = MOTORTaskConfig([("SNOMED/1", 1e-6)], [0.0, float("inf")], 4)
            >>> MOTORTaskHead.from_config(8, cfg).num_tasks
            1
        """
        return cls(
            hidden_size=hidden_size,
            pretraining_task_info=task_config.pretraining_task_info,
            time_bins=task_config.time_bins,
            final_layer_size=task_config.final_layer_size,
            use_norm=task_config.use_norm,
            use_time_bias=task_config.use_time_bias,
        )

    def log_hazards(self, features: torch.Tensor) -> torch.Tensor:
        """Computes base-2 log-hazard logits ``[N, num_time_bins, num_tasks]``."""
        per_bin = self.final_layer(features).reshape(
            features.shape[0], self.num_time_bins, self.final_layer_size
        )
        if self.norm is not None:
            per_bin = self.norm(per_bin)
        logits = self.task_layer(per_bin)
        if self.task_time_bias is not None:
            logits = logits + self.task_time_bias
        return logits

    def forward(
        self,
        features: torch.Tensor,
        log_time: torch.Tensor,
        is_event: torch.Tensor,
        return_logits: bool = False,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor | None]]:
        """Piecewise-exponential negative log-likelihood matching femr.

        Args:
            features: ``[N, hidden_size]`` representations.
            log_time: ``[N, P, M]`` base-2 log exposure durations in each bin.
            is_event: ``[N, P, M]`` boolean event indicators per bin.
            return_logits: Whether to return ``time_dependent_logits``.

        Returns:
            ``(loss, {"time_dependent_logits": logits_or_none})``.
        """
        logits = self.log_hazards(features)
        if log_time.shape != logits.shape:
            raise ValueError(
                f"log_time shape {tuple(log_time.shape)} does not match "
                f"logits shape {tuple(logits.shape)}"
            )
        if is_event.shape != logits.shape:
            raise ValueError(
                f"is_event shape {tuple(is_event.shape)} does not match "
                f"logits shape {tuple(logits.shape)}"
            )
        log_time = log_time.to(device=logits.device, dtype=logits.dtype)
        is_event = is_event.to(device=logits.device, dtype=torch.bool)
        survival_loss = torch.exp2(logits + log_time).mean()
        event_loss = (
            -math.log(2.0)
            * torch.where(is_event, logits, torch.zeros_like(logits)).mean()
        )
        loss = survival_loss + event_loss
        return loss, {"time_dependent_logits": logits if return_logits else None}

    def cumulative_hazard(
        self,
        features: torch.Tensor,
        horizons: torch.Tensor | Sequence[float] | float,
        task_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Integrates the piecewise-constant hazard up to ``horizons`` (seconds).

        Args:
            features: ``[N, hidden_size]`` representations.
            horizons: Non-negative scalar or 1D sequence/tensor of horizon times
                in seconds.
            task_indices: Optional subset of pretraining task indices.

        Returns:
            Cumulative hazard ``H(T)`` of shape ``[N, K, M_sel]`` for 1D
            ``horizons`` of length ``K``, or ``[N, M_sel]`` for a scalar
            horizon.
        """
        scalar = isinstance(horizons, (int, float)) or (
            isinstance(horizons, torch.Tensor) and horizons.dim() == 0
        )
        h_tensor = torch.as_tensor(
            [float(horizons)] if scalar else horizons,
            device=features.device,
            dtype=torch.float64,
        )
        if h_tensor.dim() != 1:
            raise ValueError("horizons must be a scalar or 1D sequence")
        if bool((h_tensor < 0).any()) or bool(torch.isnan(h_tensor).any()):
            raise ValueError("horizons must be finite and non-negative")

        logits = self.log_hazards(features)
        if task_indices is not None:
            idx = torch.as_tensor(
                list(task_indices), device=logits.device, dtype=torch.long
            )
            logits = logits.index_select(2, idx)

        hazards = torch.exp2(logits.to(torch.float64))  # [N, P, M_sel]
        starts = self.time_bins[:-1].to(features.device)  # [P]
        widths = self.time_bins[1:].to(features.device) - starts  # [P]
        # Exposure per horizon and bin: [K, P]
        durations = (h_tensor[:, None] - starts[None, :]).clamp(min=0.0)
        durations = torch.minimum(durations, widths[None, :])
        cum_haz = torch.einsum("kp,npm->nkm", durations, hazards).to(features.dtype)
        return cum_haz[:, 0, :] if scalar else cum_haz

    def survival_probability(
        self,
        features: torch.Tensor,
        horizons: torch.Tensor | Sequence[float] | float,
        task_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Event-free probability ``S(T) = exp(-H(T))`` at ``horizons``."""
        return torch.exp(-self.cumulative_hazard(features, horizons, task_indices))

    def event_probability(
        self,
        features: torch.Tensor,
        horizons: torch.Tensor | Sequence[float] | float,
        task_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Cumulative event probability ``F(T) = 1 - exp(-H(T))`` at ``horizons``."""
        return -torch.expm1(-self.cumulative_hazard(features, horizons, task_indices))


# ---------------------------------------------------------------------------
# weight loading
# ---------------------------------------------------------------------------
def load_motor_weights(
    model: MOTORTransformer,
    state_dict: Mapping[str, torch.Tensor],
    survival_head: MOTORTaskHead | None = None,
) -> list[str]:
    """Loads a published femr ``FEMRModel`` state dict into ``model``.

    Strictly checks every backbone key (``transformer.embed.weight`` for flat
    models or ``transformer.embed_bag.weight`` for hierarchical models, plus
    ``in_norm``, ``out_norm``, and ``layers.*``). When ``survival_head`` is
    given, also strictly loads ``task_model.*`` weights into it.

    Args:
        model: The :class:`MOTORTransformer` backbone to populate.
        state_dict: Published tensors (e.g. from ``model.safetensors``).
        survival_head: Optional :class:`MOTORTaskHead` to load
            ``task_model.*`` weights into.

    Returns:
        Sorted list of keys from ``state_dict`` that were not loaded.

    Examples:
        >>> cfg = MOTORConfig(vocab_size=8, is_hierarchical=True,
        ...                   hidden_size=8, intermediate_size=16,
        ...                   n_heads=2, n_layers=1)
        >>> backbone = MOTORTransformer(cfg)
        >>> published = {f"transformer.{k}": v
        ...              for k, v in backbone.state_dict().items()}
        >>> published["task_model.final_layer.weight"] = torch.zeros(4, 8)
        >>> load_motor_weights(backbone, published)
        ['task_model.final_layer.weight']
    """
    backbone_tensors: dict[str, torch.Tensor] = {}
    head_tensors: dict[str, torch.Tensor] = {}
    skipped: list[str] = []

    for key, value in state_dict.items():
        if key.startswith("transformer."):
            backbone_tensors[key[len("transformer."):]] = value
        elif survival_head is not None and key.startswith("task_model."):
            head_tensors[key[len("task_model."):]] = value
        else:
            skipped.append(key)

    _strict_load(model, backbone_tensors, "MOTOR backbone")
    if survival_head is not None:
        _strict_load(survival_head, head_tensors, "MOTOR survival head")
    return sorted(skipped)


def _strict_load(
    module: nn.Module, tensors: Mapping[str, torch.Tensor], label: str
) -> None:
    expected = module.state_dict()
    missing = sorted(set(expected) - set(tensors))
    unexpected = sorted(set(tensors) - set(expected))
    if missing or unexpected:
        raise ValueError(
            f"{label} weights do not match the config: missing "
            f"{missing[:5]}, unexpected {unexpected[:5]}"
        )
    for key, value in tensors.items():
        if tuple(value.shape) != tuple(expected[key].shape):
            raise ValueError(
                f"{key}: published shape {tuple(value.shape)}, "
                f"config shape {tuple(expected[key].shape)}"
            )
    module.load_state_dict(tensors, strict=True)


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------
class MOTOR(EHRFoundationModelBase):
    """MOTOR time-to-event EHR foundation model on :class:`EHRFoundationModelBase`.

    Implements MOTOR (Steinberg et al., "MOTOR: A Time-To-Event Foundation
    Model For Structured Medical Records", ICLR 2024;
    https://arxiv.org/abs/2301.03150) on PyHealth's foundation-model interface,
    pairing with :class:`~pyhealth.tasks.EHRFoundationModelTask` on datasets
    such as :class:`~pyhealth.datasets.EHRShotDataset`.

    Each sample's raw ``(timestamp, code, value, unit)`` timeline is tokenized
    with :class:`MOTORTokenizer` (supporting both flat and hierarchical femr
    dictionaries), truncated to the most recent ``max_length`` steps, and
    encoded by :class:`MOTORTransformer`. The final hidden state of the last
    token before the prediction time feeds the downstream linear head in
    :meth:`forward` (compatible with :class:`~pyhealth.trainer.Trainer` in
    both ``"frozen"`` and ``"finetune"`` modes).

    When ``load_survival_head=True`` (or ``task_config`` is provided with
    ``load_survival_head=True``), MOTOR also instantiates its piecewise-
    exponential :class:`MOTORTaskHead` for zero-shot survival / event
    probability forecasting (:meth:`predict_survival`) and time-to-event
    pretraining (:meth:`pretraining_loss`).

    Access: ``StanfordShahLab/motor-t-base`` is gated on the Hugging Face Hub
    under CC-BY-NC-4.0 (requires CITI certification and the credentialed health
    data license). Log in with ``huggingface-cli login`` or pass ``token``.

    Citation: Steinberg et al., "MOTOR: A Time-To-Event Foundation Model For
    Structured Medical Records", ICLR 2024 (arXiv:2301.03150).

    Args:
        dataset: Dataset with the ``"raw"`` ``events`` input of
            :class:`~pyhealth.tasks.EHRFoundationModelTask` and one label.
        model_name: Hugging Face repo id or local directory containing
            ``config.json``, ``dictionary.msgpack`` and ``model.safetensors``.
        mode: ``"frozen"`` (linear probe on cached embeddings) or
            ``"finetune"`` (train backbone with head).
        max_length: Maximum steps read per timeline (default 1024).
        revision: Hub revision of ``model_name``.
        token: Hugging Face token for gated repos.
        dtype: Optional backbone dtype, e.g. ``torch.bfloat16``.
        config: A :class:`MOTORConfig` (or ``config.json`` dict) overriding
            the checkpoint's ``transformer_config``.
        task_config: Optional :class:`MOTORTaskConfig` (or dict) for the
            piecewise-exponential survival head.
        dictionary: A :class:`MOTORTokenizer`, dictionary mapping, or path to
            ``dictionary.msgpack``.
        ontology: Ontology for hierarchical dictionaries (``femr.ontology.Ontology``,
            callable ``code -> Iterable[str]``, or parent mapping).
        state_dict: Published-format tensors overriding ``model.safetensors``.
        random_init: Skip loading weights (for tests, smoke runs, or training
            from scratch).
        load_survival_head: Instantiate (and load when ``not random_init``)
            MOTOR's piecewise-exponential :class:`MOTORTaskHead`.
        cache_dir: Directory for on-disk frozen embedding cache.
        cache_name: Backbone identity in cache keys; required with
            ``cache_dir`` when ``state_dict`` or ``random_init`` is given.
        memoize: Cache frozen embeddings in memory.
        events_key: Events input key (default ``"events"``).

    Examples:
        >>> from datetime import datetime
        >>> from pyhealth.datasets import create_sample_dataset
        >>> t = datetime(2020, 1, 1)
        >>> samples = [
        ...     {"patient_id": "p0", "label": 1, "birth_datetime": t,
        ...      "events": [(t, "SNOMED/3950001", None, None),
        ...                 (t, "LOINC/2236-8", "3.0", "mg/dL")]},
        ...     {"patient_id": "p1", "label": 0, "birth_datetime": t,
        ...      "events": [(t, "SNOMED/3950001", None, None)]},
        ... ]
        >>> dataset = create_sample_dataset(
        ...     samples,
        ...     input_schema={"events": "raw", "birth_datetime": "raw"},
        ...     output_schema={"label": "binary"},
        ... )
        >>> dictionary = {
        ...     "is_hierarchical": True,
        ...     "age_stats": {"mean": 0.0, "std": 1.0},
        ...     "vocab": [
        ...         {"type": "code", "code_string": "SNOMED/3950001"},
        ...         {"type": "code", "code_string": "LOINC/2236-8"},
        ...         {"type": "numeric", "val_start": float("-inf"), "val_end": 4.0},
        ...         {"type": "text", "text_string": "mg/dl"},
        ...     ],
        ... }
        >>> config = MOTORConfig(vocab_size=4, is_hierarchical=True,
        ...                      hidden_size=8, intermediate_size=16,
        ...                      n_heads=2, n_layers=1)
        >>> model = MOTOR(dataset, config=config, dictionary=dictionary,
        ...               ontology={}, random_init=True)
        >>> out = model(events=[s["events"] for s in samples],
        ...             birth_datetime=[t, t], label=torch.tensor([[1.0], [0.0]]))
        >>> out["y_prob"].shape
        torch.Size([2, 1])
    """

    def __init__(
        self,
        dataset: SampleDataset,
        model_name: str = MOTOR_T_BASE,
        mode: str = "frozen",
        max_length: int = 1024,
        revision: str | None = None,
        token: str | bool | None = None,
        dtype: torch.dtype | None = None,
        config: CLMBRConfig | Mapping[str, Any] | None = None,
        task_config: MOTORTaskConfig | Mapping[str, Any] | None = None,
        dictionary: MOTORTokenizer | Mapping[str, Any] | str | None = None,
        ontology: Any = None,
        state_dict: Mapping[str, torch.Tensor] | None = None,
        random_init: bool = False,
        load_survival_head: bool = False,
        cache_dir: str | None = None,
        cache_name: str | None = None,
        memoize: bool = True,
        events_key: str | None = None,
    ) -> None:
        if cache_dir and cache_name is None and (
            state_dict is not None or random_init
        ):
            raise ValueError(
                "pass cache_name with cache_dir when state_dict or "
                "random_init is given"
            )
        super().__init__(
            dataset,
            mode=mode,
            cache_dir=cache_dir,
            cache_name=cache_name or f"{model_name}@{revision}",
            memoize=memoize,
            events_key=events_key,
        )
        if max_length < 1:
            raise ValueError("max_length must be positive")
        self.model_name = model_name
        self.revision = revision
        self.max_length = int(max_length)

        def fetch(filename: str) -> str:
            if os.path.isdir(model_name):
                return os.path.join(model_name, filename)
            hub = _require("huggingface_hub")
            return hub.hf_hub_download(
                model_name, filename, revision=revision, token=token
            )

        raw_config: Mapping[str, Any] | None = None
        if config is None:
            with open(fetch("config.json")) as f:
                raw_config = json.load(f)
            parsed_config = MOTORConfig.from_dict(raw_config, strict=True)
        elif isinstance(config, Mapping):
            raw_config = config
            parsed_config = MOTORConfig.from_dict(config)
        else:
            parsed_config = config

        parsed_task_config: MOTORTaskConfig | None = None
        if isinstance(task_config, MOTORTaskConfig):
            parsed_task_config = task_config
        elif isinstance(task_config, Mapping):
            parsed_task_config = MOTORTaskConfig.from_dict(task_config)
        elif raw_config is not None and raw_config.get("task_config"):
            tc = raw_config["task_config"]
            if tc.get("task_type") == "motor":
                parsed_task_config = MOTORTaskConfig.from_dict(tc)

        if dictionary is None:
            tokenizer = MOTORTokenizer.from_file(
                fetch("dictionary.msgpack"), ontology=ontology
            )
        elif isinstance(dictionary, str):
            tokenizer = MOTORTokenizer.from_file(dictionary, ontology=ontology)
        elif isinstance(dictionary, Mapping):
            tokenizer = MOTORTokenizer(dictionary, ontology=ontology)
        else:
            tokenizer = dictionary

        if tokenizer.is_hierarchical != parsed_config.is_hierarchical:
            raise ValueError(
                f"dictionary is_hierarchical={tokenizer.is_hierarchical} does "
                f"not match config is_hierarchical={parsed_config.is_hierarchical}"
            )
        if parsed_config.use_normed_ages and not tokenizer.has_age_stats:
            raise ValueError(
                "the model uses normalized ages but the dictionary has no "
                "age_stats {mean, std}"
            )
        if len(tokenizer) > parsed_config.vocab_size:
            raise ValueError(
                f"the dictionary has {len(tokenizer)} entries but the model "
                f"only {parsed_config.vocab_size} embeddings"
            )

        self.config = parsed_config
        self.task_config = parsed_task_config
        self.tokenizer = tokenizer
        backbone = MOTORTransformer(parsed_config)

        loaded_state: Mapping[str, torch.Tensor] | None = state_dict
        if not random_init and loaded_state is None:
            safetensors = _require("safetensors.torch")
            loaded_state = safetensors.load_file(fetch("model.safetensors"))

        head: MOTORTaskHead | None = None
        if load_survival_head:
            if parsed_task_config is None:
                raise ValueError(
                    "load_survival_head=True requires a MOTOR task_config"
                )
            if loaded_state is not None:
                use_norm = parsed_task_config.use_norm or (
                    "task_model.norm.weight" in loaded_state
                )
                use_time_bias = parsed_task_config.use_time_bias or (
                    "task_model.task_time_bias" in loaded_state
                )
                parsed_task_config = MOTORTaskConfig(
                    pretraining_task_info=parsed_task_config.pretraining_task_info,
                    time_bins=parsed_task_config.time_bins,
                    final_layer_size=parsed_task_config.final_layer_size,
                    use_norm=use_norm,
                    use_time_bias=use_time_bias,
                )
                self.task_config = parsed_task_config
            head = MOTORTaskHead.from_config(
                parsed_config.hidden_size, parsed_task_config
            )

        if not random_init:
            assert loaded_state is not None
            skipped = load_motor_weights(backbone, loaded_state, survival_head=head)
            logger.info("MOTOR: loaded %s; not loaded: %s", model_name, skipped)

        if dtype is not None:
            backbone.to(dtype)

        self.embedding_dim = parsed_config.hidden_size
        if mode == "frozen":
            backbone.eval()
            for p in backbone.parameters():
                p.requires_grad_(False)
            self._frozen: list[nn.Module] = [backbone]
            if head is not None:
                head.eval()
                for p in head.parameters():
                    p.requires_grad_(False)
                self._frozen_survival: list[MOTORTaskHead] = [head]
            else:
                self._frozen_survival = []
        else:
            self._frozen = []
            self._frozen_survival = []
            self.backbone = backbone
            if head is not None:
                self.motor_head = head

        self.fc = nn.Linear(self.embedding_dim, self.label_processor.output_size())

    @property
    def encoder(self) -> MOTORTransformer:
        """The transformer backbone, whether frozen or fine-tuned."""
        return self._frozen[0] if self._frozen else self.backbone

    @property
    def survival_head(self) -> MOTORTaskHead | None:
        """The piecewise-exponential survival head, if loaded."""
        if self._frozen_survival:
            return self._frozen_survival[0]
        return getattr(self, "motor_head", None)

    def cache_settings(self) -> str:
        config = json.dumps(asdict(self.config), sort_keys=True)
        return (
            f"{self.max_length}|{config}|"
            f"{next(self.encoder.parameters()).dtype}"
        )

    def tokenize(
        self, events: Sequence[Sequence[Any]], birth: Any = None
    ) -> MOTORTimeline:
        """Tokenizes one timeline with femr MOTOR rules, up to ``max_length``."""
        return self.tokenizer.encode_timeline(
            events, birth=birth, max_length=self.max_length
        )

    def encode(self, timelines: Sequence[TokenizedTimeline]) -> torch.Tensor:
        """Last real token's final hidden state for each timeline.

        An empty timeline embeds to a zero vector.
        """
        encoder = self.encoder
        device = self.device
        if next(encoder.parameters()).device != device:
            encoder.to(device)

        lengths = torch.tensor([len(t.ids) for t in timelines], dtype=torch.long)
        width = max(1, int(lengths.max()))
        ages = torch.zeros((len(timelines), width), dtype=torch.float32)
        normed = torch.zeros((len(timelines), width), dtype=torch.float32)

        if not self.config.is_hierarchical:
            tokens = torch.zeros((len(timelines), width), dtype=torch.long)
            for row, timeline in enumerate(timelines):
                n = len(timeline.ids)
                if n:
                    tokens[row, :n] = torch.tensor(timeline.ids, dtype=torch.long)
                    ages[row, :n] = torch.tensor(timeline.ages, dtype=torch.float32)
                    normed[row, :n] = torch.tensor(timeline.extra, dtype=torch.float32)
            hidden = encoder(
                tokens.to(device),
                ages.to(device),
                normed.to(device),
                lengths.to(device),
            )
        else:
            bag_ids: list[int] = []
            bag_weights: list[float] = []
            bag_offsets: list[int] = [0]
            for row, timeline in enumerate(timelines):
                n = len(timeline.ids)
                if n:
                    assert isinstance(timeline, MOTORTimeline)
                    assert timeline.bag_ids is not None
                    assert timeline.bag_weights is not None
                    assert timeline.bag_offsets is not None
                    ages[row, :n] = torch.tensor(timeline.ages, dtype=torch.float32)
                    normed[row, :n] = torch.tensor(timeline.extra, dtype=torch.float32)
                    base = len(bag_ids)
                    bag_ids.extend(timeline.bag_ids)
                    bag_weights.extend(timeline.bag_weights)
                    bag_offsets.extend(base + off for off in timeline.bag_offsets[1:])
            hidden = encoder.forward_hierarchical(
                torch.tensor(bag_ids, dtype=torch.long, device=device),
                torch.tensor(bag_offsets, dtype=torch.long, device=device),
                torch.tensor(bag_weights, dtype=torch.float32, device=device),
                ages.to(device),
                normed.to(device),
                lengths.to(device),
            )

        last = (lengths - 1).clamp(min=0).to(device)
        out = hidden[torch.arange(len(timelines), device=device), last]
        empty = (lengths == 0).to(device)
        return torch.where(empty[:, None], torch.zeros_like(out), out)

    def _require_survival_head(self) -> MOTORTaskHead:
        head = self.survival_head
        if head is None:
            raise RuntimeError(
                "survival_head is not loaded; initialize MOTOR with "
                "load_survival_head=True and a MOTOR task_config"
            )
        if next(head.parameters()).device != self.device:
            head.to(self.device)
        return head

    def predict_survival(
        self,
        events: Sequence[Sequence[Sequence[Any]] | None],
        horizons: torch.Tensor | Sequence[float] | float,
        births: Sequence[Any] | None = None,
        task_codes: Sequence[str] | None = None,
    ) -> dict[str, torch.Tensor]:
        """Forecasts piecewise-exponential survival and event probabilities.

        Args:
            events: One list of ``(timestamp, code, value, unit)`` per sample.
            horizons: Non-negative horizon(s) in seconds.
            births: Optional per-sample birth datetimes.
            task_codes: Optional subset of pretraining task codes to score.

        Returns:
            Dict with ``log_hazards``, ``cumulative_hazard``, ``survival_prob``,
            ``event_prob``, and ``embed``.
        """
        head = self._require_survival_head()
        task_indices: list[int] | None = None
        if task_codes is not None:
            missing = [c for c in task_codes if c not in head.task_to_index]
            if missing:
                raise KeyError(
                    f"unknown MOTOR pretraining task code(s): {missing[:5]}"
                )
            task_indices = [head.task_to_index[c] for c in task_codes]

        embeddings = self.embed_events(events, births)
        ctx = (
            torch.no_grad()
            if self.fm_mode == "frozen"
            else contextlib.nullcontext()
        )
        with ctx:
            log_hazards = head.log_hazards(embeddings)
            if task_indices is not None:
                idx = torch.as_tensor(
                    task_indices, device=log_hazards.device, dtype=torch.long
                )
                log_hazards = log_hazards.index_select(2, idx)
            cum_haz = head.cumulative_hazard(embeddings, horizons, task_indices)
            surv_prob = torch.exp(-cum_haz)
            event_prob = -torch.expm1(-cum_haz)
        return {
            "log_hazards": log_hazards,
            "cumulative_hazard": cum_haz,
            "survival_prob": surv_prob,
            "event_prob": event_prob,
            "embed": embeddings,
        }

    def pretraining_loss(
        self,
        events: Sequence[Sequence[Sequence[Any]] | None],
        event_times: torch.Tensor,
        censor_times: torch.Tensor,
        births: Sequence[Any] | None = None,
        event_mask: torch.Tensor | None = None,
        return_logits: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Computes MOTOR's piecewise-exponential time-to-event loss on a batch.

        In ``mode="frozen"`` both the backbone and survival head are frozen, so
        the returned ``loss`` has no gradient path and is intended for
        evaluation; use ``mode="finetune"`` for continued pretraining updates.

        Args:
            events: One list of ``(timestamp, code, value, unit)`` per sample.
            event_times: ``[B, M]`` time-to-event in seconds per pretraining task.
            censor_times: ``[B]`` censoring time in seconds per sample.
            births: Optional per-sample birth datetimes.
            event_mask: Optional ``[B, M]`` uncensored event indicator.
            return_logits: Include ``time_dependent_logits`` in the result.

        Returns:
            Dict with ``loss`` and ``embed`` (and ``time_dependent_logits`` if
            ``return_logits=True``).
        """
        head = self._require_survival_head()
        embeddings = self.embed_events(events, births)
        log_time, is_event = compute_motor_targets(
            event_times=event_times.to(self.device),
            censor_times=censor_times.to(self.device),
            time_bins=head.task_config.time_bins,
            event_mask=event_mask,
        )
        loss, extra = head(
            embeddings, log_time, is_event, return_logits=return_logits
        )
        out: dict[str, torch.Tensor] = {"loss": loss, "embed": embeddings}
        if return_logits and extra["time_dependent_logits"] is not None:
            out["time_dependent_logits"] = extra["time_dependent_logits"]
        return out

    def forward(self, **kwargs) -> dict[str, torch.Tensor]:
        """Predicts the downstream task label from raw event timelines.

        Args:
            **kwargs: Batch yielded by :func:`~pyhealth.datasets.get_dataloader`
                for an :class:`~pyhealth.tasks.EHRFoundationModelTask` dataset.
                ``events`` is required; ``birth_datetime`` and the label are
                optional.

        Returns:
            Dict with ``logit``, ``y_prob`` and ``embed``, plus ``loss`` and
            ``y_true`` when the label is present.
        """
        births = kwargs.get(self.birth_key) if self.birth_key else None
        embeddings = self.embed_events(kwargs[self.events_key], births)
        return self.apply_head(embeddings, kwargs.get(self.label_key))
