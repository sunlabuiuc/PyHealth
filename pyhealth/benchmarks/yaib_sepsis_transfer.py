"""Synthetic reviewer adapter for pinned YAIB sepsis rows. No clinical inference."""

from collections import defaultdict
from copy import deepcopy
from numbers import Integral

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from pyhealth.datasets import PatientSplit
from pyhealth.processors import JaggedFeatureProcessor, TimeseriesBinaryLabelProcessor
from pyhealth.tasks import YAIBSepsisEICU, YAIBSepsisMIMIC4

TASKS = {"mimic4": YAIBSepsisMIMIC4, "eicu": YAIBSepsisEICU}


def require(condition):
    """Reject an inconsistent sepsis input.

    Examples:
        >>> require(False)
        Traceback (most recent call last):
        ...
        ValueError: Inconsistent stay, schema or timeline
    """
    if not condition:
        raise ValueError("Inconsistent stay, schema or timeline")


def identifier(x):
    """Normalize one local identifier without stripping whitespace.

    Examples:
        >>> identifier(17)
        '17'
    """
    require(isinstance(x, (str, Integral)) and not isinstance(x, bool))
    require(str(x) and str(x) == str(x).strip())
    return str(x)


def validate(rows):
    """Check the native hourly grid, feature shapes and binary labels.

    Examples:
        >>> def stay(i):
        ...     return dict(patient_id=i, stay_id=i,
        ...                 dynamic=dict(time=list(range(7)), values=np.zeros((7, 48))),
        ...                 static=dict(values=[[50, 1, 170, 70]]),
        ...                 sepsis=dict(time=list(range(7)), values=[[0.]] * 7))
        >>> validate([stay(1), stay(2)])
    """
    seen = set()
    for r in rows:
        key = identifier(r["stay_id"])
        identifier(r["patient_id"])
        require(key not in seen)
        seen.add(key)
        t = np.asarray(r["dynamic"]["time"])
        n = len(t)
        require(
            7 <= n <= 169 and t.dtype.kind in "iuf" and np.array_equal(t, np.arange(n))
        )
        y = r["sepsis"]
        times = np.asarray(y["time"])
        require(times.dtype.kind in "iuf" and np.array_equal(t, times))
        a = np.asarray(y["values"])
        require(
            a.shape == (n, 1) and a.dtype.kind in "iuf" and np.isin(a, [0, 1]).all()
        )
        for name, shape in (("dynamic", (n, 48)), ("static", (1, 4))):
            v = np.asarray(r[name]["values"])
            require(
                v.shape == shape and v.dtype.kind in "iuf" and not np.isinf(v).any()
            )
    require(seen)


def dense(packed, labels, keys):
    """Validate native ragged offsets and times before padding. Keys include domain.

    Examples:
        >>> t, offsets = torch.tensor([0, 1, 0]), torch.tensor([0, 2, 3])
        >>> data = dict(time=t, offsets=offsets, values=torch.zeros(3, 48),
        ...             mask=torch.zeros(3, 48, dtype=torch.bool))
        >>> keys = [("eicu", "a", "1"), ("eicu", "b", "2")]
        >>> dense(data, (torch.zeros(3, 1), t, offsets), keys)["valid"].tolist()
        [[True, True], [True, False]]
    """
    y, t, offsets = labels
    require(offsets.ndim == 1 and offsets.dtype == torch.long and t.ndim == 1)
    require(torch.isfinite(packed["values"]).all() and len(packed["mask"]) == len(t))
    require(((y == 0) | (y == 1)).all())
    require(torch.equal(offsets, packed["offsets"]) and torch.equal(t, packed["time"]))
    require(len(offsets) == len(keys) + 1 and offsets[0] == 0 and offsets[-1] == len(t))
    require(y.shape == (len(t), 1) and len(packed["values"]) == len(t))
    lengths = offsets.diff()
    require(bool((lengths > 0).all()))
    steps = []
    for key, start, stop in zip(keys, offsets[:-1], offsets[1:], strict=True):
        require(torch.equal(t[start:stop], torch.arange(int(stop - start))))
        steps.extend((*key, hour) for hour in range(int(stop - start)))
    require(len(set(steps)) == len(t))
    valid = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]

    def pad(v):
        return pad_sequence(
            v.split(lengths.tolist()), batch_first=True, padding_value=0
        )

    return {
        "keys": steps,
        "valid": valid,
        "labels": pad(y),
        "dynamic": pad(packed["values"]),
        "feature_mask": pad(packed["mask"]),
    }


class Transfer:
    """Separate fitted state per direction. Fit on source training rows.

    Examples:
        >>> def stay(i):
        ...     return dict(patient_id=i, stay_id=i,
        ...                 dynamic=dict(time=list(range(7)), values=np.zeros((7, 48))),
        ...                 static=dict(values=[[50, 1, 170, 70]]),
        ...                 sepsis=dict(time=list(range(7)), values=[[0.]] * 7))
        >>> view = Transfer("eicu", [stay(0), stay(1)])
        >>> view.train_batch([1])["valid"].sum().item()
        7
    """

    def __init__(self, source, train):
        require(source in TASKS)
        self.source = source
        self.target = next(k for k in TASKS if k != source)
        left, right = TASKS[source], TASKS[self.target]
        for key in ("DYNAMIC_FEATURES", "STATIC_FEATURES", "output_schema"):
            require(getattr(left, key) == getattr(right, key))
        require(
            left.output_schema
            == {"sepsis": ("timeseries_binary", {"timeline": ["dynamic"]})}
        )
        train = tuple(train)
        validate(train)
        require(all(r.get("domain", source) == source for r in train))
        self.train_objects = train
        train = self._snapshot = deepcopy(train)
        self.patients = {identifier(r["patient_id"]) for r in train}
        self.stays = {identifier(r["stay_id"]) for r in train}
        self.procs = {}
        for field in ("dynamic", "static"):
            name, cfg = left.input_schema[field]
            other, alt = right.input_schema[field]
            require({name, other} <= {"sequence_v2", "jagged"} and cfg == alt)
            proc = JaggedFeatureProcessor(**cfg)
            proc.fit(({field: r[field]} for r in train), field)
            self.procs[field] = proc
        self.labels = TimeseriesBinaryLabelProcessor(timeline=["dynamic"])
        self.labels.fit(
            [{"dynamic": r["dynamic"], "sepsis": r["sepsis"]} for r in train], "sepsis"
        )

    def batch(self, domain, rows):
        require(domain in TASKS)
        rows = tuple(rows)
        validate(rows)
        require(all(r.get("domain", domain) == domain for r in rows))
        require(not any(a is b for a in self.train_objects for b in rows))
        keys = [
            (domain, identifier(r["patient_id"]), identifier(r["stay_id"]))
            for r in rows
        ]
        if domain == self.source:
            require(
                all(p not in self.patients and s not in self.stays for _, p, s in keys)
            )
        return self._pack(rows, keys)

    def train_batch(self, indices):
        """Select distinct positions in the frozen source train order."""
        indices = tuple(indices)
        require(
            indices
            and all(type(i) is int and 0 <= i < len(self._snapshot) for i in indices)
        )
        require(len(indices) == len(set(indices)))
        rows = [self._snapshot[i] for i in indices]
        keys = [
            (self.source, identifier(r["patient_id"]), identifier(r["stay_id"]))
            for r in rows
        ]
        return self._pack(rows, keys)

    def _pack(self, rows, keys):
        fields = {}
        for field, proc in self.procs.items():
            packed = proc.collate([proc.process(r[field]) for r in rows])
            proc.validate(packed, batched=True)
            fields[field] = {
                role: v
                for (_, role), v in zip(proc.batch_schema(), packed, strict=True)
            }
        labels = self.labels.collate([self.labels.process(r["sepsis"]) for r in rows])
        expected = torch.tensor(
            [v for r in rows for v in r["sepsis"]["values"]], dtype=torch.float32
        )
        require(torch.equal(labels[0], expected))
        require(labels[2].diff().tolist() == [len(r["dynamic"]["time"]) for r in rows])
        result = dense(fields["dynamic"], labels, keys)
        result["static"] = fields["static"]["values"]
        require(len(result["static"]) == len(keys))
        return result


class SepsisPartitions:
    """Seeded retrospective partitions with distinct native endpoints.

    Supply trusted independent task rows by domain. An optional domain tag
    must agree with the input. No public batch method takes replacement rows.

    Examples:
        >>> def stay(i):
        ...     return dict(patient_id=i, stay_id=i,
        ...                 dynamic=dict(time=list(range(7)), values=np.zeros((7, 48))),
        ...                 static=dict(values=[[50, 1, 170, 70]]),
        ...                 sepsis=dict(time=list(range(7)), values=[[0.]] * 7))
        >>> view = SepsisPartitions([stay(0)], [stay(i) for i in range(10)],
        ...                         source="eicu", seed=42)
        >>> len(view.keys("train")), len(view.keys("target_test"))
        (8, 1)
    """

    def __init__(self, mimic4, eicu, *, source, seed):
        require(source in TASKS and type(seed) is int and seed >= 0)
        require(mimic4 is not eicu)
        inputs = {"mimic4": tuple(mimic4), "eicu": tuple(eicu)}
        target = next(d for d in TASKS if d != source)
        seen = set()
        for domain, rows in inputs.items():
            validate(rows)
            for row in rows:
                require(row.get("domain", domain) == domain)
                # Catch shared rows and shallow aliases before taking snapshots.
                for field in ("dynamic", "static", "sepsis"):
                    require(id(row[field]) not in seen)
            seen.update(id(r[f]) for r in rows for f in ("dynamic", "static", "sepsis"))
        local = sorted(inputs[source], key=lambda r: identifier(r["stay_id"]))
        index = defaultdict(list)
        for i, r in enumerate(local):
            index[identifier(r["patient_id"])].append(i)
        parts = PatientSplit((0.8, 0.1, 0.1), seed=seed).split_indices(index)
        names = ("train", "validation", "source_test")
        groups = {
            name: tuple(local[i] for i in ids)
            for name, ids in zip(names, parts, strict=True)
        }
        require(all(groups.values()))
        groups["target_test"] = tuple(
            sorted(inputs[target], key=lambda r: identifier(r["stay_id"]))
        )
        self._keys = {}
        for part, rows in groups.items():
            domain = target if part == "target_test" else source
            self._keys[part] = tuple(
                (domain, identifier(r["patient_id"]), identifier(r["stay_id"]))
                for r in rows
            )
        self._transfer = Transfer(source, groups.pop("train"))
        self._eval = deepcopy(groups)

    def keys(self, part):
        """Return ordered (domain, patient, stay) triples."""
        return self._keys[part]

    def batches(self, part, *, batch_size):
        """Use the training path only for stored source training positions."""
        require(type(batch_size) is int and batch_size > 0)
        keys = self.keys(part)
        for start in range(0, len(keys), batch_size):
            stop = min(start + batch_size, len(keys))
            if part == "train":
                yield self._transfer.train_batch(range(start, stop))
            else:
                yield self._transfer.batch(keys[start][0], self._eval[part][start:stop])
