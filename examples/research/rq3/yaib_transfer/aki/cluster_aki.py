"""Grouped weighted hourly scores for paired patient resampling."""

from collections import Counter
from random import Random

import numpy as np

DOMAINS = ("mimic4", "eicu")
SEEDS = (42, 1337, 2024)
NAMES = ("auroc", "auprc", "ece", "brier")
B = 2000


class Cell:
    def __init__(self, idx, y, p, n):
        idx, y, p = np.asarray(idx), np.asarray(y), np.asarray(p, dtype=float)
        if not (
            idx.shape == y.shape == p.shape
            and y.ndim == 1
            and y.size
            and idx.dtype.kind in "iu"
            and idx.min() >= 0
            and idx.max() < n
            and np.isin(y, [0, 1]).all()
            and np.all((p >= 0) & (p <= 1))
        ):
            raise ValueError
        self.n = n
        self.idx = idx
        self.groups, self.inverse = np.unique(p, return_inverse=True)
        self.pos = y.astype(float)
        self.neg = 1 - self.pos
        self.total = np.bincount(idx, minlength=n)
        self.square = np.bincount(idx, weights=(p - y) ** 2, minlength=n)
        # Right-closed probability bins. Sum residuals before taking absolute values.
        bins = np.searchsorted(np.arange(1, 20) / 20, p, side="left")
        self.residual = np.bincount(
            20 * idx + bins, weights=p - y, minlength=n * 20
        ).reshape(n, 20)

    def score(self, m):
        if m.shape != (self.n,) or m.dtype.kind not in "iu" or m.min() < 0:
            raise ValueError
        den = int(m @ self.total)
        if not den:
            return (None,) * 4
        w = m[self.idx]
        a = np.bincount(self.inverse, weights=w * self.pos)
        b = np.bincount(self.inverse, weights=w * self.neg)
        pos = a.sum()
        neg = b.sum()
        assert pos + neg == den
        auc = ap = None
        if pos:
            if neg:
                auc = float(a @ (b.cumsum() - b * 0.5) / (pos * neg))
            tp = a[::-1].cumsum()
            through = tp + b[::-1].cumsum()
            prec = np.divide(tp, through, out=np.zeros_like(tp), where=through > 0)
            ap = float(a[::-1] @ prec / pos)
        return (
            auc,
            ap,
            float(abs(m @ self.residual).sum() / den),
            float(m @ self.square / den),
        )


def draw(sizes, rng):
    return {
        d: np.bincount(rng.choices(range(sizes[d]), k=sizes[d]), minlength=sizes[d])
        for d in DOMAINS
    }


def aggregate(scores, metric):
    pairs = []
    for seed in SEEDS:
        pair = []
        for role in ("source", "target"):
            values = scores[seed, role]
            if values[metric] is None:
                why = (
                    "empty"
                    if values[3] is None
                    else ("no_positive" if values[1] is None else "no_negative")
                )
                return None, f"{seed}_{role}_{why}"
            pair.append(values[metric])
        pairs.append(pair)
    a, b = np.mean(pairs, axis=0)
    return (float(a), float(b), float(a - b if metric < 2 else b - a)), None


def summarize(point, valid, why):
    values = np.asarray(valid, dtype=float)
    count = len(values)
    assert np.isfinite(values).all() and count + sum(why.values()) == B
    report = point[0] is not None and count * 100 >= 95 * B
    limits = (
        np.percentile(values, [2.5, 97.5], axis=0, method="linear") if report else None
    )
    return dict(
        attempted=B,
        valid=count,
        invalid=B - count,
        first_invalid=dict(why),
        suppression=point[1] or (None if report else "below_95_percent_valid"),
        **{
            name: {
                "estimate": None if point[0] is None else point[0][i],
                "ci95": None if limits is None else limits[:, i].tolist(),
            }
            for i, name in enumerate(("source", "target", "degradation"))
        },
    )


def bootstrap(cells, sizes):
    assert set(cells) == {
        (s, k, r) for s in DOMAINS for k in SEEDS for r in ("source", "target")
    }
    rng = Random(915)
    points = {}
    valid = {(s, i): [] for s in DOMAINS for i in range(4)}
    reasons = {k: Counter() for k in valid}
    for j in range(B + 1):
        counts = (
            draw(sizes, rng)
            if j
            else {s: np.ones(sizes[s], dtype=int) for s in DOMAINS}
        )
        assert all(int(counts[s].sum()) == sizes[s] for s in DOMAINS)
        for source, target in (DOMAINS, DOMAINS[::-1]):
            scores = {
                (k, r): cells[source, k, r].score(counts[d])
                for k in SEEDS
                for r, d in (("source", source), ("target", target))
            }
            for i in range(4):
                key = source, i
                value, why = aggregate(scores, i)
                if not j:
                    points[key] = value, why
                elif why:
                    reasons[key][why] += 1
                else:
                    valid[key].append(value)
    return [
        dict(
            source_domain=s,
            target_domain=t,
            metric=NAMES[i],
            **summarize(points[s, i], valid[s, i], reasons[s, i]),
        )
        for s, t in (DOMAINS, DOMAINS[::-1])
        for i in range(4)
    ]
