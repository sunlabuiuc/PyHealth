# Zhaojie Chai (ZhaojieC)
"""Training-only reuse of fixed structured EHR embeddings."""

import hashlib
import pickle
from collections import defaultdict
from collections.abc import Callable, Iterator, Mapping, Sequence
from datetime import datetime
from typing import Any

import torch

from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.models.clmbr import CLMBR, CLMBRTokenizer, CLMBRTransformer
from pyhealth.models.ehr_fm import (
    HFEHRFoundationModel,
    HFEHRTokenizer,
    TokenizedTimeline,
)

_Model = CLMBR | HFEHRFoundationModel
_Window = tuple[str, str, datetime]


def _digest(value: object) -> bytes:
    # Only trusted in-process metadata. No pickles are persisted or loaded.
    return hashlib.sha256(pickle.dumps(value, protocol=5)).digest()


def _tensor(t: torch.Tensor) -> bytes:
    if t.device.type != "cpu":
        raise ValueError("CPU tensors required")
    data = t.detach().contiguous().reshape(-1).view(torch.uint8).numpy()
    return hashlib.sha256(memoryview(data)).digest()


def _pin(model: _Model) -> bytes:
    if type(model) is HFEHRFoundationModel:
        from transformers import BertModel, GPT2Config, GPT2Model

        expected = (BertModel, HFEHRTokenizer)
        if type(model.encoder) is GPT2Model:
            # Tuple outputs can place past_key_values before hidden_states.
            if (
                type(model.encoder.config) is not GPT2Config
                or not model.encoder.config.use_return_dict
                or not model._takes_mask
                or not model._takes_positions
            ):
                raise ValueError("Require GPT-2 named outputs, mask and positions")
            expected = (GPT2Model, HFEHRTokenizer)
    elif type(model) is CLMBR:
        expected = (CLMBRTransformer, CLMBRTokenizer)
    else:
        raise TypeError("Unsupported encoder")
    backbone = model.encoder
    if (
        (type(backbone), type(model.tokenizer)) != expected
        or model.fm_mode != "frozen"
        or model.training
        or any(m.training for m in backbone.modules())
        or any(t.requires_grad for t in backbone.parameters())
        or model.device.type != "cpu"
        or torch.is_autocast_enabled("cpu")
        or model.cache_dir is not None
        or model._memo
    ):
        raise ValueError("Require frozen CPU eval with an empty, private cache")
    state = (
        model.cache_settings(),
        model.cache_name,
        model.embedding_dim,
        getattr(model, "_takes_mask", None),
        getattr(model, "_takes_positions", None),
        vars(model.tokenizer),
        vars(backbone.config),
        torch.get_float32_matmul_precision(),
        tuple(
            (n, type(m), getattr(m, "variance_epsilon", None), getattr(m, "eps", None))
            for n, m in backbone.named_modules()
        ),
    )
    h = hashlib.sha256(_digest(state))
    for group in (backbone.named_parameters(), backbone.named_buffers()):
        for name, tensor in group:
            h.update(_digest((name, tensor.dtype, tuple(tensor.shape))))
            h.update(_tensor(tensor))
    return h.digest()


class FrozenReuse:
    """Share embeddings across training selections for one immutable CPU model.

    Use exclusively with a deterministic CLMBR or HFEHR (BERT or GPT-2)
    in eval mode. GPT-2 requires named outputs, mask and position inputs.
    Construct a new instance for each dataset, task and preprocessing scope.
    The caller must supply a trusted complete manifest and fixed preprocessing.
    Never build that preprocessing by fitting on the full cohort.

    Args:
        model: Frozen PyHealth model without an existing disk or memory cache.
        windows: Ordered (patient ID, unique window ID, cutoff) metadata.
        load: Reads one authorized row by index. Supply patient_id, window_id,
            cutoff, events, and birth_datetime when applicable. No labels.
        processor_state: Return nonempty bytes identifying the current task,
            preprocessing code, fitted artifacts and fitting provenance.
        max_bytes: Upper bound on retained float32 vector payloads.

    Examples:
        >>> from pyhealth.datasets import create_sample_dataset
        >>> from pyhealth.models.clmbr import CLMBRConfig
        >>> data = create_sample_dataset(
        ...     [{"patient_id": str(i), "events": [], "label": i} for i in (0, 1)],
        ...     input_schema={"events": "raw"}, output_schema={"label": "binary"})
        >>> cfg = CLMBRConfig(vocab_size=2, hidden_size=8, intermediate_size=16,
        ...                   n_heads=2, n_layers=1)
        >>> vocab = {"vocab": [{"type":"code","code_string":"A"}]}
        >>> model = CLMBR(data, config=cfg, dictionary=vocab, random_init=True).eval()
        >>> t = datetime(2020, 1, 1)
        >>> windows = [(str(i), str(i), t) for i in range(10)]
        >>> def load(i):
        ...     return dict(patient_id=str(i), window_id=str(i), cutoff=t,
        ...                 events=[(t,"A",None,None)])
        >>> reuse = FrozenReuse(model, windows, load, lambda: b"demo/raw/v1")
        >>> split = LabelEfficiencySplit(seed=42, fraction=0.5)
        >>> sum(len(ids) for ids, _ in reuse.training_batches(split))
        4
    """

    def __init__(
        self,
        model: _Model,
        windows: Sequence[_Window],
        load: Callable[[int], Mapping[str, Any]],
        processor_state: Callable[[], bytes],
        *,
        max_bytes: int = 256 * 1024 * 1024,
    ) -> None:
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("Invalid cache budget")
        self._model = model
        self._pin = _pin(model)
        self._load = load
        self._state = processor_state
        self._scope = processor_state()
        if not isinstance(self._scope, bytes) or not self._scope:
            raise ValueError("Missing processor provenance")
        self._windows = tuple(tuple(w) for w in windows)
        self._patients = defaultdict(list)
        seen = set()
        for i, (patient, key, t) in enumerate(self._windows):
            if (
                not isinstance(t, datetime)
                or not isinstance(patient, str)
                or not isinstance(key, str)
                or not key.strip()
                or key in seen
                or not patient.strip()
                or patient != patient.strip()
            ):
                raise ValueError("Invalid window manifest")
            self._patients[patient].append(i)
            seen.add(key)
        if not seen:
            raise ValueError("Empty manifest")
        self._capacity = max_bytes // (4 * model.embedding_dim)
        self._bank: dict[int, tuple[bytes, torch.Tensor, bytes]] = {}

    def _timeline(self, i: int) -> tuple[TokenizedTimeline, str, bytes]:
        row = self._load(i)
        cutoff = row["cutoff"]
        if (row["patient_id"], row["window_id"], cutoff) != self._windows[i]:
            raise ValueError("Window identity changed")
        events = tuple(tuple(event) for event in row["events"])
        birth = row.get("birth_datetime")
        if birth is not None and birth > cutoff:
            raise ValueError("Future birth")
        previous = None
        for stamp, code, _, _ in events:
            if (
                stamp > cutoff
                or (previous is not None and stamp < previous)
                or not isinstance(code, str)
                or not code.strip()
            ):
                raise ValueError("Invalid timeline")
            previous = stamp
        timeline = self._model.tokenize(events, birth)
        key = self._model._cache_key(timeline)
        stamp = _digest((i, self._windows[i], events, birth, key))
        return timeline, key, stamp

    def _batch(self, indices: tuple[int, ...]) -> torch.Tensor:
        m = self._model
        if self._state() != self._scope or m.fm_mode != "frozen" or m.training:
            raise ValueError("Changed preprocessing or encoder")
        rows = [self._timeline(i) for i in indices]
        if self._state() != self._scope or _pin(m) != self._pin:
            raise ValueError("Changed preprocessing or encoder")
        memo = {}
        for i, (_, key, stamp) in zip(indices, rows, strict=True):
            entry = self._bank.get(i)
            if entry is not None:
                old, v, checksum = entry
                if old != stamp:
                    raise ValueError("Changed input for cached window")
                if (
                    v.shape != (m.embedding_dim,)
                    or v.dtype != torch.float32
                    or _digest((stamp, _tensor(v))) != checksum
                ):
                    raise ValueError("Invalid cached embedding")
                memo[key] = v
        previous = m._memo
        try:
            m._memo = memo
            out = m._embed_frozen([r[0] for r in rows])
        finally:
            m._memo = previous
        if (
            out.shape != (len(indices), m.embedding_dim)
            or out.dtype != torch.float32
            or not torch.isfinite(out).all()
        ):
            raise ValueError("Invalid embedding output")
        for i, (_, _, stamp), v in zip(indices, rows, out, strict=True):
            if len(self._bank) < self._capacity and i not in self._bank:
                self._bank[i] = (stamp, v.clone(), _digest((stamp, _tensor(v))))
        return out

    def training_batches(
        self, split: LabelEfficiencySplit, *, batch_size: int = 32
    ) -> Iterator[tuple[tuple[int, ...], torch.Tensor]]:
        """Load and embed only selected training rows in original index order.

        Args:
            split: The same native split used to fit the training view.
            batch_size: Maximum windows per encoder call.

        Yields:
            Authorized manifest indices and their detached embeddings.
        """
        if type(split) is not LabelEfficiencySplit:
            raise TypeError("Use LabelEfficiencySplit")
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Invalid batch size")
        train = split.split_indices(self._patients)[0]
        for start in range(0, len(train), batch_size):
            ids = tuple(map(int, train[start : start + batch_size]))
            yield ids, self._batch(ids)
