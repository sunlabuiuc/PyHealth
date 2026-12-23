# Zhaojie Chai (ZhaojieC)
"""Keyed, source-only YAIB kidney transfer. Uses native kidney labels."""

import math
from copy import deepcopy

import numpy as np
import torch

from pyhealth.benchmarks.yaib_kidney_labels import KidneyLabels
from pyhealth.processors import JaggedFeatureProcessor
from pyhealth.tasks import YAIBKidneyFunctionEICU, YAIBKidneyFunctionMIMIC4

M = YAIBKidneyFunctionMIMIC4
E = YAIBKidneyFunctionEICU
DOMAINS = ("mimic4", "eicu")


class KidneyTransfer:
    """Pair two raw native cohorts. Only synthetic stress tests may use prefixes.

    Features are copied per stay before fitting. Caller keys and creatinine
    labels are still checked against the indexed rows at batch time.

    Examples:
        >>> def cohort():
        ...     return [dict(patient_id=i, stay_id=i, creatinine=1. + i / 10,
        ...                  dynamic=dict(time=list(range(25)),
        ...                               values=np.full((25, 48), float(i))),
        ...                  static=dict(values=[[40 + i, 0, 170, 70]]))
        ...             for i in range(10)]
        >>> view = KidneyTransfer(cohort(), cohort(), "mimic4", seed=1337)
        >>> len(view.order["train"]), len(view.order["target_test"])
        (8, 10)
    """

    def __init__(self, mimic4, eicu, source, *, prefixes=False, seed=42):
        self.labels = KidneyLabels(mimic4, eicu, source=source, seed=seed)
        self.rows = {}
        self._originals = {}
        for domain, rows in zip(DOMAINS, (mimic4, eicu), strict=True):
            for row in rows:
                key = (domain, str(row["patient_id"]), str(row["stay_id"]))
                if key in self.rows:
                    raise ValueError("Duplicate key")
                t = np.asarray(row["dynamic"]["time"])
                if not (1 <= len(t) <= 25 and np.array_equal(t, np.arange(len(t)))):
                    raise ValueError("Invalid observation bins")
                if not prefixes and len(t) != 25:
                    raise ValueError("Expected full observation grid")
                for field, shape in (("dynamic", (len(t), 48)), ("static", (1, 4))):
                    x = np.asarray(row[field]["values"])
                    if (
                        x.shape != shape
                        or x.dtype.kind not in "iuf"
                        or np.isinf(x).any()
                    ):
                        raise ValueError("Bad feature array")
                self._originals[key] = row
                self.rows[key] = {
                    **row,
                    "dynamic": deepcopy(row["dynamic"]),
                    "static": deepcopy(row["static"]),
                }
        keys = [k for ks in self.labels.keys.values() for k in ks]
        if set(keys) != set(self.rows) or len(keys) != len(self.rows):
            raise ValueError("Incomplete key join")
        self.order = {part: tuple(keys) for part, keys in self.labels.keys.items()}
        self.proc = {}
        for field in ("dynamic", "static"):
            attr = field.upper() + "_FEATURES"
            alias, cfg = M.input_schema[field]
            other, cfg2 = E.input_schema[field]
            if (
                getattr(M, attr) != getattr(E, attr)
                or cfg != cfg2
                or not {alias, other} <= {"sequence_v2", "jagged"}
            ):
                raise ValueError("Schema mismatch")
            p = JaggedFeatureProcessor(**cfg)
            p.fit(({field: self.rows[k][field]} for k in self.order["train"]), field)
            self.proc[field] = p

    def batches(self, part, size=4):
        if type(size) is not int or size < 1:
            raise ValueError("Invalid size")
        keys = self.order[part]
        y = self.labels.scaled[part]
        if self.labels.keys[part] != keys or y.shape != (len(keys), 1):
            raise ValueError("Misaligned keys")
        for i in range(0, len(keys), size):
            block = keys[i : i + size]
            rows = [self.rows[k] for k in block]
            for key, r in zip(block, rows, strict=True):
                _, person, stay = key
                original = self._originals[key]
                if (str(original["patient_id"]), str(original["stay_id"])) != (
                    person,
                    stay,
                ):
                    raise ValueError("Misaligned row")
                if original["creatinine"] != r["creatinine"]:
                    raise ValueError("Misaligned labels")
                if (str(r["patient_id"]), str(r["stay_id"])) != (person, stay):
                    raise ValueError("Misaligned row")
            expected = torch.stack(
                [self.labels.processor.process(r["creatinine"]) for r in rows]
            )
            target = y[i : i + size]
            if not torch.equal(expected, target):
                raise ValueError("Misaligned labels")
            x = {}
            for field, p in self.proc.items():
                packed = p.collate([p.process(r[field]) for r in rows])
                p.validate(packed, batched=True)
                x[field] = {
                    k[1]: v for k, v in zip(p.batch_schema(), packed, strict=True)
                }
            yield block, x, target


def design(view, part, size=4):
    """Time-weighted processed creatinine and standardized static age.

    Examples:
        >>> def cohort():
        ...     return [dict(patient_id=i, stay_id=i, creatinine=1. + i / 10,
        ...                  dynamic=dict(time=list(range(25)),
        ...                               values=np.full((25, 48), float(i))),
        ...                  static=dict(values=[[40 + i, 0, 170, 70]]))
        ...             for i in range(10)]
        >>> view = KidneyTransfer(cohort(), cohort(), "mimic4", seed=1337)
        >>> x, y = design(view, "train", size=3)
        >>> tuple(x.shape), tuple(y.shape)
        ((8, 2), (8, 1))
    """
    features = []
    targets = []
    order = []
    for block, x, y in view.batches(part, size):
        d = x["dynamic"]
        s = x["static"]
        offsets = d["offsets"].tolist()
        assert s["offsets"].tolist() == list(range(len(block) + 1))
        for j, k in enumerate(block):
            a, b = offsets[j : j + 2]
            t = d["time"][a:b].reshape(-1).float()
            assert t.tolist() == list(view.rows[k]["dynamic"]["time"])
            z = d["values"][a:b, M.DYNAMIC_FEATURES.index("crea")]
            age = s["values"][j, M.STATIC_FEATURES.index("age")]
            features.append(torch.stack(((z * (1 + t)).sum() / (1 + t).sum(), age)))
        order.extend(block)
        targets.append(y)
    assert tuple(order) == view.order[part]
    X = torch.stack(features)
    assert torch.isfinite(X).all()
    return X, torch.cat(targets)


def experiment(view):
    """Fit a small source-only linear model and restore both test errors in mg/dL.

    Examples:
        >>> def cohort():
        ...     return [dict(patient_id=i, stay_id=i, creatinine=1. + i / 10,
        ...                  dynamic=dict(time=list(range(25)),
        ...                               values=np.full((25, 48), float(i))),
        ...                  static=dict(values=[[40 + i, 0, 170, 70]]))
        ...             for i in range(10)]
        >>> view = KidneyTransfer(cohort(), cohort(), "mimic4", seed=1337)
        >>> report, params = experiment(view)
        >>> params.numel(), report["train_mse_scaled"][1] < report["train_mse_scaled"][0]
        (3, True)
    """
    X, y = design(view, "train")
    layer = torch.nn.Linear(2, 1)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
    optimizer = torch.optim.SGD(layer.parameters(), lr=0.04)
    loss = torch.nn.MSELoss()
    start = loss(layer(X), y).item()
    for _ in range(80):
        optimizer.zero_grad()
        loss(layer(X), y).backward()
        optimizer.step()
    layer.eval().requires_grad_(False)
    end = loss(layer(X), y).item()
    assert end < start
    report = {"train_mse_scaled": [start, end]}
    raw = [float(view.rows[k]["creatinine"]) for k in view.order["train"]]
    low = min(raw)
    scale = max(raw) - low or 1.0
    for part in ("source_test", "target_test"):
        x, _ = design(view, part)
        pred = layer(x)
        actual, estimated = view.labels.mg_dl(part, pred)
        err = estimated.astype(float) - actual.astype(float)
        metrics = [float(np.abs(err).mean()), float(np.sqrt(np.mean(err**2)))]
        truth = [view.rows[k]["creatinine"] for k in view.order[part]]
        manual = [low + scale * v for v in pred.flatten().tolist()]
        np.testing.assert_allclose(actual.ravel(), truth, atol=2e-6)
        np.testing.assert_allclose(estimated.ravel(), manual, atol=2e-6)
        residual = [a - b for a, b in zip(manual, truth, strict=True)]
        check = [
            math.fsum(map(abs, residual)) / len(residual),
            math.sqrt(math.fsum(v * v for v in residual) / len(residual)),
        ]
        np.testing.assert_allclose(metrics, check, atol=2e-6)
        report[part] = {"mae": metrics[0], "rmse": metrics[1], "independent": check}
    return report, torch.cat([p.flatten() for p in layer.parameters()])
