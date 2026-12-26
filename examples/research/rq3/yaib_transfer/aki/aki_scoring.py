"""Fixed pointwise classifier. No fit on any holdout, no model selection."""

import math

import numpy as np
import torch
from pyhealth.benchmarks.yaib_aki_transfer import AKITransfer
from pyhealth.metrics.binary import timeseries_binary_metrics_fn


def metrics(ys, ps):
    y = np.concatenate(ys).astype(float)
    p = np.concatenate(ps).astype(float)
    assert (
        np.isin(y, [0, 1]).all() and ((0 <= p) & (p <= 1)).all() and y.shape == p.shape
    )
    n = len(y)
    pos = int(y.sum())
    neg = n - pos
    reasons = {}
    names = {"auroc": "roc_auc", "auprc": "pr_auc", "ece": "ECE", "brier": "brier"}
    if not pos or not neg:
        reasons["auroc"] = "Only one class"
    if not pos:
        reasons["auprc"] = "No positive hours, recall undefined"
    got = timeseries_binary_metrics_fn(
        ys, ps, metrics=[v for k, v in names.items() if k not in reasons]
    )
    scores = {k: None if k in reasons else float(got[v]) for k, v in names.items()}
    # Independent grouped ranks, step precision, residual bins and squared error.
    _, g = np.unique(p, return_inverse=True)
    a = np.bincount(g, weights=y)
    b = np.bincount(g, weights=1 - y)
    tp = a[::-1].cumsum()
    fp = b[::-1].cumsum()
    bins = np.searchsorted(np.arange(1, 20) / 20, p, side="left")
    check = {
        "ece": sum(abs(np.bincount(bins, weights=p - y))) / n,
        "brier": math.fsum((p - y) ** 2) / n,
    }
    if pos and neg:
        check["auroc"] = float(a @ (b.cumsum() - 0.5 * b)) / (pos * neg)
    if pos:
        check["auprc"] = float(a[::-1] @ (tp / (tp + fp))) / pos
    assert set(check) == set(names) - set(reasons)
    err = max(abs(scores[k] - float(v)) for k, v in check.items())
    assert err < 1e-10
    return scores, reasons, err


def summary(items):
    return {
        "patients": len({k[1] for k, _ in items}),
        "stays": len(items),
        "steps": sum(len(r["aki"]["time"]) for _, r in items),
        "positives": sum(int(np.sum(r["aki"]["values"])) for _, r in items),
    }


def matrix(proc, packed, batched=True):
    schema = proc.batch_schema() if batched else proc.schema()

    def get(name):
        return packed[schema.index((0, name))].double()

    # Only current-bin features and their own missingness; no label mask.
    x = torch.cat((get("values"), get("mask")), dim=1)
    assert x.shape[1] == 96 and torch.isfinite(x).all()
    return x


def pack(view, part):
    xs, ys, ns = [], [], []
    pad = 0
    items = view.rows[part]
    offset = 0
    for fields, (labels, times, offsets), keys, valid in view.batches(
        part, batch_size=64
    ):
        x = matrix(view.features["dynamic"], fields["dynamic"])
        y = labels.flatten().double()
        lengths = offsets.diff().tolist()
        rows = items[offset : offset + len(lengths)]
        offset += len(rows)
        assert lengths == [len(r["aki"]["time"]) for _, r in rows]
        assert keys == tuple(
            (*k, i) for k, r in rows for i in range(len(r["aki"]["time"]))
        )
        assert len(x) == len(y) == len(keys) == valid.sum().item()
        assert valid.nonzero()[:, 1].tolist() == times.flatten().tolist()
        np.testing.assert_array_equal(
            y.numpy(),
            np.concatenate([np.asarray(r["aki"]["values"]).ravel() for _, r in rows]),
        )
        pad += valid.numel() - len(y)
        xs.append(x)
        ys.append(y)
        ns.extend(lengths)
    assert offset == len(items)
    return torch.cat(xs), torch.cat(ys), ns, pad


def fit(view):
    x, y, _, _ = pack(view, "train")
    model = torch.nn.Linear(96, 1, dtype=torch.float64)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    opt = torch.optim.Adam(model.parameters(), lr=0.02)

    def objective():
        return torch.nn.functional.binary_cross_entropy_with_logits(
            model(x).flatten(), y
        )

    initial = objective().item()
    for _ in range(40):
        opt.zero_grad()
        loss = objective()
        assert torch.isfinite(loss)
        loss.backward()
        opt.step()
    model.eval().requires_grad_(False)
    final = objective().item()
    assert final < initial
    return model, [initial, final]


def evaluate(view, part, model, intervals=None, source=None, seed=None):
    x, y, lengths, pad = pack(view, part)
    pred = model(x).flatten()
    proc = view.features["dynamic"]
    # Reprocess each raw first half separately under the frozen training transform.
    offset = 0
    peak = 0.0
    for (_, row), n in zip(view.rows[part], lengths, strict=True):
        cut = max(1, n // 2)
        first = {k: row["dynamic"][k][:cut] for k in ("time", "values")}
        z = matrix(proc, proc.process(first), False)
        assert torch.equal(z, x[offset : offset + cut])
        peak = max(
            peak, (model(z).flatten() - pred[offset : offset + cut]).abs().max().item()
        )
        offset += n
    assert peak < 1e-10 and offset == len(pred)

    def split(v):
        return [t.numpy() for t in v.split(lengths)]

    ys, ps = split(y), split(pred.sigmoid())
    scores, reasons, err = metrics(ys, ps)
    if intervals is not None:
        assert not model.training and not any(
            p.requires_grad for p in model.parameters()
        )
        intervals.add(source, seed, part, view.rows[part], ys, ps, scores)
    return dict(
        split=part,
        metrics=scores,
        reasons=reasons,
        excluded_padding=pad,
        prefix_logit_max_delta=peak,
        metric_max_delta=err,
        **summary(view.rows[part]),
    )


def checked_transfer(m, e, source, seed):
    """Observe native fit calls without changing the records or fitted state."""
    from unittest.mock import patch

    from pyhealth.processors import (
        JaggedFeatureProcessor,
        TimeseriesBinaryLabelProcessor,
    )

    seen = {}

    def observe(original):
        def record(proc, samples, field):
            assert field not in seen and isinstance(samples, list)
            seen[field] = [id(r[field]) for r in samples]
            return original(proc, samples, field)

        return record

    a, b = JaggedFeatureProcessor, TimeseriesBinaryLabelProcessor
    with patch.object(a, "fit", observe(a.fit)), patch.object(b, "fit", observe(b.fit)):
        view = AKITransfer(m, e, source=source, seed=seed)
    assert seen == {
        field: [id(r[field]) for _, r in view.rows["train"]]
        for field in ("dynamic", "static", "aki")
    }
    return view


def run(m, e, intervals=None):
    for c in (0.0, 1.0):
        s, _, _ = metrics([np.full(3, c)], [np.array([0.05, 0.5, 0.99])])
        assert s["auroc"] is None and (s["auprc"] is None) == (not c)
        assert s["ece"] is not None and s["brier"] is not None
    results = []
    fits = []
    for source, target, local, external in (
        ("mimic4", "eicu", m, e),
        ("eicu", "mimic4", e, m),
    ):
        people = sorted({str(r["patient_id"]) for r in local})
        n = len(people)
        for seed in (42, 1337, 2024):
            view = checked_transfer(m, e, source, seed)
            draw = np.random.default_rng(seed).permutation(people)
            for part, group in zip(
                view.parts[:3], np.split(draw, [8 * n // 10, 9 * n // 10]), strict=True
            ):
                assert {k[1] for k, _ in view.rows[part]} == set(group)
                assert all(k[0] == source for k, _ in view.rows[part])
            assert sum(len(view.rows[p]) for p in view.parts[:3]) == len(local)
            assert len(view.rows["target_test"]) == len(external)
            assert all(k[0] == target for k, _ in view.rows["target_test"])
            model, loss = fit(view)
            info = {
                "task": "aki",
                "source": source,
                "target": target,
                "seed": seed,
                "fit_id": f"aki-{source}-{seed}",
            }
            fits.append(
                dict(
                    **info,
                    train=summary(view.rows["train"]),
                    validation=summary(view.rows["validation"]),
                    bce=loss,
                )
            )
            params = [p.clone() for p in model.parameters()]
            for part in view.parts[2:]:
                results.append(
                    dict(**info, **evaluate(view, part, model, intervals, source, seed))
                )
                assert all(
                    torch.equal(a, b)
                    for a, b in zip(params, model.parameters(), strict=True)
                )
    assert len(results) == 12
    return {
        "rows": results,
        "fits": fits,
        "checks": {
            "fit_membership": True,
            "patient_split": True,
            "frozen_pair": True,
            "single_class_controls": True,
        },
        "definitions": {
            "auroc": "Native roc_auc",
            "auprc": "Native pr_auc (average precision)",
            "ece": "Native ECE, 20 equal-width bins, class 1",
            "brier": "Native brier, mean squared probability error",
        },
        "protocol": "Native observed steps, not complete follow-up. No pooling across domains or seeds. See NOTES.md.",
    }
