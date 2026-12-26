"""Pack native retrospective YAIB AKI rows without deriving new labels."""

from collections import defaultdict
from copy import deepcopy

import numpy as np
import torch

from pyhealth.datasets import PatientSplit
from pyhealth.processors import JaggedFeatureProcessor, TimeseriesBinaryLabelProcessor
from pyhealth.tasks import YAIBAKIEICU, YAIBAKIMIMIC4

from .yaib_transfer import _identifier


def _processors():
    a, b = YAIBAKIMIMIC4, YAIBAKIEICU
    for task in (a, b):
        if task.output_schema != {
            "aki": ("timeseries_binary", {"timeline": ["dynamic"]})
        } or (
            task.HORIZON,
            task.MIN_ONSET_HOURS,
            task.MAX_HOURS,
            task.MAX_BASELINE_CREA,
        ) != (6, 6, 168, 4.0):
            raise ValueError("Unexpected AKI schema or horizon")
    if (
        a.DYNAMIC_FEATURES != b.DYNAMIC_FEATURES
        or a.STATIC_FEATURES != b.STATIC_FEATURES
    ):
        raise ValueError("Incompatible feature order")
    result = {}
    for name in ("dynamic", "static"):
        alias, config = a.input_schema[name]
        other, settings = b.input_schema[name]
        if config != settings or not {alias, other} <= {"sequence_v2", "jagged"}:
            raise ValueError("Incompatible feature processing")
        result[name] = JaggedFeatureProcessor(**config)
    return result


def _index(domain, rows):
    result = []
    seen = set()
    for row in rows:
        pid = _identifier(row["patient_id"])
        stay = _identifier(row["stay_id"])
        if stay in seen:
            raise ValueError("Repeated stay")
        seen.add(stay)
        n = len(row["dynamic"]["time"])
        if not 1 <= n <= 169:
            raise ValueError("Invalid sequence length")
        for name in ("dynamic", "aki"):
            t = np.asarray(row[name]["time"])
            if t.dtype.kind not in "iuf" or not np.array_equal(t, np.arange(n)):
                raise ValueError("Expected aligned consecutive hours from zero")
        for name, shape in (("dynamic", (n, 48)), ("static", (1, 4)), ("aki", (n, 1))):
            values = np.asarray(row[name]["values"])
            if (
                values.dtype.kind not in "iuf"
                or values.shape != shape
                or np.isinf(values).any()
            ):
                raise ValueError("Malformed YAIB row")
            if name == "aki" and not np.isin(values, [0, 1]).all():
                raise ValueError("Expected a native binary label at every real hour")
        result.append(((domain, pid, stay), row))
    if not result:
        raise ValueError("Empty dataset")
    return sorted(result, key=lambda entry: entry[0][2])


def _snapshot(indexed):
    fields = ("patient_id", "stay_id", "dynamic", "static", "aki")
    return [(key, deepcopy({f: row[f] for f in fields})) for key, row in indexed]


class AKITransfer:
    """Fit features on source training patients and keep the native AKI timeline.

    Input rows must already have passed their own cohort filters. Each batch
    returns packed features, native (values, time, offsets), row-major keys,
    and a dense validity mask. Index padded logits with this mask before loss.
    Construction snapshots the required fields before fitting. Distinct rows
    may share buffers, but the same row object cannot occur in both domains.
    Never interpret a missing measurement as a missing hour.

    Examples:
        >>> AKITransfer.parts
        ('train', 'validation', 'source_test', 'target_test')
    """

    parts = ("train", "validation", "source_test", "target_test")

    def __init__(self, mimic4, eicu, *, source, seed):
        if source not in ("mimic4", "eicu") or mimic4 is eicu:
            raise ValueError("Expected distinct cohorts and a known source")
        self.features = _processors()
        self.labels = TimeseriesBinaryLabelProcessor(timeline=["dynamic"])
        cohorts = {"mimic4": mimic4, "eicu": eicu}
        local = _index(source, cohorts.pop(source))
        domain, rows = cohorts.popitem()
        shifted = _index(domain, rows)
        if {id(r) for _, r in local}.intersection(id(r) for _, r in shifted):
            raise ValueError("Shared rows across domains")
        # Check original row identity first. Separate copies detach shared views.
        local = _snapshot(local)
        shifted = _snapshot(shifted)
        index = defaultdict(list)
        for i, (key, _) in enumerate(local):
            index[key[1]].append(i)
        split = PatientSplit((0.8, 0.1, 0.1), seed=seed).split_indices(index)
        self.rows = {
            part: [local[i] for i in ids]
            for part, ids in zip(self.parts[:3], split, strict=True)
        }
        if not all(self.rows.values()):
            raise ValueError("Empty source partition")
        self.rows["target_test"] = shifted
        train = [row for _, row in self.rows["train"]]
        for name, proc in self.features.items():
            proc.fit([{name: r[name]} for r in train], name)
        self.labels.fit(train, "aki")

    def batches(self, part, *, batch_size):
        """Yield stay batches without padding the loss or reordering hours."""
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Expected positive batch size")
        records = self.rows[part]
        for start in range(0, len(records), batch_size):
            batch = records[start : start + batch_size]
            features = {}
            for name, proc in self.features.items():
                packed = proc.collate([proc.process(row[name]) for _, row in batch])
                proc.validate(packed, batched=True)
                features[name] = packed
            labels = self.labels.collate(
                [self.labels.process(r["aki"]) for _, r in batch]
            )
            _, times, offsets = labels
            schema = self.features["dynamic"].batch_schema()
            inputs = features["dynamic"]
            if not torch.equal(
                times, inputs[schema.index((0, "time"))]
            ) or not torch.equal(offsets, inputs[-1]):
                raise ValueError("Packed timelines disagree")
            lengths = offsets.diff()
            valid = torch.arange(int(lengths.max()))[None, :] < lengths[:, None]
            keys = tuple(
                (*key, h) for key, row in batch for h in range(len(row["aki"]["time"]))
            )
            yield features, labels, keys, valid
