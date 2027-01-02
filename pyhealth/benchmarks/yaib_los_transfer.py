# Zhaojie Chai (ZhaojieC)
"""Retrospective YAIB remaining ICU hours, with a source-only fit in each direction.

Inputs are raw native sample iterables, before processor fitting or normalization.
A row is one stay. Only use the feature pack as model input. The label offsets,
sequence lengths and presence of a last bin do not certify real-time availability.
"""

from collections import defaultdict
from dataclasses import dataclass
from numbers import Integral, Real

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from pyhealth.datasets import PatientSplit
from pyhealth.processors import (
    JaggedFeatureProcessor,
    TimeseriesRegressionLabelProcessor,
)
from pyhealth.tasks import YAIBLengthOfStayEICU, YAIBLengthOfStayMIMIC4

DOMAINS = ("mimic4", "eicu")
PARTS = ("train", "validation", "source_test", "target_test")
CAP = 168
FIELDS = ("dynamic", "static")


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _identifier(x):
    if isinstance(x, bool) or not isinstance(x, (str, Integral)):
        raise TypeError("Expected a string or integer key")
    _check(str(x) and str(x).strip() == str(x), "Empty or padded key")
    return str(x)


def _processors():
    a, b = YAIBLengthOfStayMIMIC4, YAIBLengthOfStayEICU
    for attr, width in (("DYNAMIC_FEATURES", 48), ("STATIC_FEATURES", 4)):
        names = tuple(getattr(a, attr))
        _check(
            names == tuple(getattr(b, attr)) and len(set(names)) == len(names) == width,
            "Incompatible feature contract",
        )
    config = {"normalization": "minmax", "timeline": ["dynamic"]}
    for task in (a, b):
        _check(
            task.MAX_HOURS == CAP
            and set(task.input_schema) == set(FIELDS)
            and task.output_schema == {"los": ("timeseries_regression", config)},
            "Incompatible LOS contract",
        )
    features = {}
    for field in FIELDS:
        first, params = a.input_schema[field]
        second, other = b.input_schema[field]
        _check(
            {first, second} <= {"jagged", "sequence_v2"} and params == other,
            "Incompatible feature processors",
        )
        features[field] = JaggedFeatureProcessor(**params)
    return features, TimeseriesRegressionLabelProcessor(**config)


def _numeric(x):
    arr = np.asarray(x)
    _check(arr.dtype.kind in "iuf" and not np.isinf(arr).any(), "Invalid numeric input")
    return arr.astype(np.float64, copy=True)


def _payloads(rows):
    """Detect shared row and native value containers, including NumPy views."""
    for row in rows:
        yield id(row)
        for field in (*FIELDS, "los"):
            data = row[field]["values"]
            while isinstance(data, np.ndarray) and data.base is not None:
                data = data.base
            if isinstance(data, (np.ndarray, list)):
                yield id(data)


def _snapshot(domain, rows):
    """Validate complete native grids and detach them from caller-owned storage."""
    indexed, seen = {}, set()
    for row in rows:
        pid, stay = map(_identifier, (row["patient_id"], row["stay_id"]))
        _check(stay not in seen, "Duplicate stay within domain")
        seen.add(stay)
        time = _numeric(row["dynamic"]["time"])
        label_time = _numeric(row["los"]["time"])
        n = time.size
        _check(
            7 <= n <= CAP + 1
            and np.array_equal(time, np.arange(n))
            and np.array_equal(time, label_time),
            "Non-native or misaligned grid",
        )
        dynamic = _numeric(row["dynamic"]["values"])
        static = _numeric(row["static"]["values"])
        los = _numeric(row["los"]["values"])
        _check(
            dynamic.shape == (n, 48) and static.shape == (1, 4),
            "Unexpected feature shape",
        )
        _check(
            los.shape == (n, 1)
            and np.isfinite(los).all()
            and np.equal(los, np.floor(los)).all()
            and (los >= 0).all()
            and (los <= CAP).all(),
            "Invalid raw remaining hours",
        )
        # A terminal value of 168 identifies only a lower bound on the actual end.
        end = (n - 1) if n <= CAP else CAP + int(los[-1, 0])
        _check(
            np.array_equal(los[:, 0], np.minimum(CAP, end - time)),
            "Remaining hours disagree with the native terminal bin",
        )
        indexed[(domain, pid, stay)] = {
            "dynamic": {"time": time, "values": dynamic},
            "static": {"values": static},
            "los": {"time": label_time, "values": los},
        }
    _check(indexed, "Empty dataset")
    return dict(sorted(indexed.items(), key=lambda item: item[0][2]))


@dataclass(frozen=True)
class LOSBatch:
    """CPU batch with native feature packs and (values, times, offsets) labels.

    Examples:
        >>> labels = (torch.zeros(3, 1), torch.tensor([0, 1, 0]), torch.tensor([0, 2, 3]))
        >>> keys = (("eicu", "a", "1"), ("eicu", "b", "2"))
        >>> batch = LOSBatch(keys, {}, labels)
        >>> y, valid = batch.dense()
        >>> valid.tolist(), batch.pack(y, valid).numel()
        ([[True, True], [True, False]], 3)
    """

    keys: tuple
    features: dict
    labels: tuple

    def dense(self):
        """Return B by T scaled labels and an independent boolean validity mask."""
        values, _, offsets = self.labels
        lengths = offsets.diff()
        sequences = values[:, 0].split(lengths.tolist())
        y = pad_sequence(sequences, batch_first=True, padding_value=0.0)
        valid = torch.arange(y.shape[1])[None, :] < lengths[:, None]
        return y, valid

    def pack(self, predictions, valid):
        """Strip padding before native loss or inverse transform. Preserve gradients."""
        _, mask = self.dense()
        _check(
            isinstance(valid, torch.Tensor)
            and valid.dtype == torch.bool
            and torch.equal(valid, mask),
            "Padding mask differs from offsets",
        )
        _check(
            isinstance(predictions, torch.Tensor)
            and predictions.dtype.is_floating_point
            and predictions.device.type == "cpu"
            and predictions.shape == mask.shape,
            "Expected floating CPU predictions of shape B by T",
        )
        selected = predictions[mask].reshape(-1, 1)
        _check(torch.isfinite(selected).all(), "Nonfinite prediction")
        return selected

    def keyed(self, predictions, valid):
        """Attach domain, patient, stay and hour to each unpadded output."""
        values = self.pack(predictions, valid).detach().flatten().tolist()
        keys = (
            (*key, h)
            for key, n in zip(self.keys, self.labels[2].diff().tolist(), strict=True)
            for h in range(n)
        )
        return list(zip(keys, values, strict=True))


class YAIBLengthOfStayTransfer:
    """Prepare one direction per seed. Target stays are used only for testing.

    This in-memory reference accepts retrospective task outputs only. A model
    must not receive the target, future values or padding as a covariate.

    Examples:
        >>> def stay(i):
        ...     return dict(patient_id=i, stay_id=i,
        ...                 dynamic=dict(time=list(range(7)), values=np.zeros((7, 48))),
        ...                 static=dict(values=[[50, 1, 170, 70]]),
        ...                 los=dict(time=list(range(7)), values=[[6 - h] for h in range(7)]))
        >>> view = YAIBLengthOfStayTransfer(
        ...     [stay(i) for i in range(10)], [stay(0)], source="mimic4", seed=42)
        >>> len(view.keys("train")), len(view.keys("target_test"))
        (8, 1)
    """

    def __init__(
        self, mimic4, eicu, *, source, seed, visibility="native_retrospective"
    ):
        _check(source in DOMAINS, "Unknown source")
        _check(
            visibility == "native_retrospective", "Hourly availability is unverified"
        )
        _check(mimic4 is not eicu, "Shared cohort")
        pools = {"mimic4": list(mimic4), "eicu": list(eicu)}
        target = DOMAINS[1 - DOMAINS.index(source)]
        _check(
            set(_payloads(pools[source])).isdisjoint(_payloads(pools[target])),
            "Shared rows across domains",
        )
        self.features, self.label = _processors()
        src = _snapshot(source, pools[source])
        ordered = list(src)
        index = defaultdict(list)
        for i, (_, pid, _) in enumerate(ordered):
            index[pid].append(i)
        groups = PatientSplit((0.8, 0.1, 0.1), seed=seed).split_indices(index)
        self._parts = {
            name: {ordered[i]: src[ordered[i]] for i in indices}
            for name, indices in zip(PARTS[:3], groups, strict=True)
        }
        _check(all(self._parts.values()), "Empty source partition")
        train = list(self._parts["train"].values())
        for field, processor in self.features.items():
            processor.fit(({field: r[field]} for r in train), field)
        # TimeseriesLabelProcessor checks its timeline first and iterates again.
        self.label.fit(
            [{"dynamic": r["dynamic"], "los": r["los"]} for r in train], "los"
        )
        self._parts["target_test"] = _snapshot(target, pools[target])

    def keys(self, part):
        """Domain-qualified stay keys, local use only."""
        return tuple(self._parts[part])

    def batches(self, part, *, batch_size):
        """Pack features and scaled labels, with identical time and offset arrays."""
        _check(type(batch_size) is int and batch_size > 0, "Invalid batch size")
        rows = self._parts[part]
        keys = self.keys(part)
        for start in range(0, len(keys), batch_size):
            selection = keys[start : start + batch_size]
            features = {}
            for field, processor in self.features.items():
                packed = processor.collate(
                    [processor.process(rows[k][field]) for k in selection]
                )
                processor.validate(packed, batched=True)
                features[field] = packed
            labels = self.label.collate(
                [self.label.process(rows[k]["los"]) for k in selection]
            )
            schema = self.features["dynamic"].batch_schema()
            dynamic = dict(zip(schema, features["dynamic"], strict=True))
            _check(
                torch.equal(dynamic[0, "time"], labels[1])
                and torch.equal(dynamic[0, "offsets"], labels[2])
                and torch.isfinite(labels[0]).all(),
                "Processor alignment failure",
            )
            yield LOSBatch(selection, features, labels)

    def restore(self, part, predictions, *, batch_size=32):
        """Align unordered predictions and restore both series in hours."""
        keyed = {}
        for k, v in predictions:
            _check(
                isinstance(k, tuple)
                and len(k) == 4
                and all(type(x) is str for x in k[:3])
                and type(k[3]) is int
                and 0 <= k[3] <= CAP,
                "Malformed hour key",
            )
            _check(k not in keyed, "Duplicate hour key")
            _check(
                isinstance(v, Real) and not isinstance(v, bool) and np.isfinite(v),
                "Expected a finite scaled scalar",
            )
            keyed[k] = float(v)
        restored = {}
        for batch in self.batches(part, batch_size=batch_size):
            flat = []
            for k, n in zip(batch.keys, batch.labels[2].diff().tolist(), strict=True):
                for h in range(n):
                    _check((*k, h) in keyed, "Missing prediction")
                    flat.append(keyed.pop((*k, h)))
            output = torch.tensor(flat, dtype=torch.float64).reshape(-1, 1)
            truth, pred = self.label.gather(*self.label.to_numpy(batch.labels, output))
            for k, y, p in zip(batch.keys, truth, pred, strict=True):
                y, p = y.reshape(-1), p.reshape(-1)
                raw = self._parts[part][k]["los"]["values"][:, 0]
                _check(
                    np.isfinite(p).all() and np.allclose(y, raw, rtol=0, atol=2e-5),
                    "Nonfinite inverse or failed round trip",
                )
                restored[k] = y, p
        _check(not keyed, "Unexpected prediction")
        return restored

    def score(self, part, predictions, *, batch_size=32):
        """Return native pooled-hour MAE and the mean of per-stay MAEs, in hours."""
        restored = self.restore(part, predictions, batch_size=batch_size)
        truth, pred = zip(*restored.values(), strict=True)
        native = self.label.metrics_fn(truth, pred, metrics=["mae"])["mae"]
        means = [np.abs(y - p).mean() for y, p in restored.values()]
        return {"hour_mae": float(native), "stay_mae": float(np.mean(means))}
