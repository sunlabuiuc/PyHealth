"""Fixed-fit, patient-clustered inference on fixed test predictions."""

from collections import Counter
from random import Random

import numpy as np


def percentile(values, p):
    """Linear-interpolated empirical percentile."""
    if not values:
        return None

    x = sorted(values)
    position = (len(x) - 1) * p
    lo = int(position)
    hi = min(lo + 1, len(x) - 1)
    fraction = position - lo

    return x[lo] + fraction * (x[hi] - x[lo])


def draw_patient_counts(patient_ids, rng):
    """One bootstrap draw over a complete domain patient registry."""
    n = len(patient_ids)
    return Counter(rng.choices(patient_ids, k=n))


DOMAINS = ("mimic4", "eicu")
SEEDS = (42, 1337, 2024)
ROLES = ("source_test", "target_test")
B = 2000


def require(ok):
    if not ok:
        raise ValueError("Invalid evaluation")


def cell(task, patients, y, p):
    y, p = (np.asarray(a, dtype=float).ravel().copy() for a in (y, p))
    require(
        len(patients) == len(y) == len(p) > 0
        and np.isfinite(y).all()
        and np.isfinite(p).all()
    )
    if task == "mortality":
        require(np.isin(y, [0, 1]).all() and ((p >= 0) & (p <= 1)).all())
    else:
        require(task == "kidney")
    return tuple(patients), y, p


def score(task, record, counts):
    ids, y, p = record
    w = np.array([counts.get(i, 0) for i in ids], dtype=float)
    require(np.isfinite(w).all() and (w >= 0).all() and (w == np.floor(w)).all())
    n = w.sum()
    names = (
        ("roc_auc", "pr_auc", "ECE", "brier")
        if task == "mortality"
        else ("mae", "rmse")
    )
    if n == 0:
        return dict.fromkeys(names, "empty evaluation")
    err = p - y
    if task == "kidney":
        return {
            "mae": float(w @ abs(err) / n),
            "rmse": float(np.sqrt(w @ (err**2) / n)),
        }
    bins = np.searchsorted(np.arange(1, 20) / 20, p, side="left")
    ece = abs(np.bincount(bins, weights=w * err)).sum() / n
    _, g = np.unique(-p, return_inverse=True)
    pos = np.bincount(g, weights=w * y)
    neg = np.bincount(g, weights=w * (1 - y))
    a, b = pos.sum(), neg.sum()
    # Descending score blocks. Omit thresholds with no positive weight.
    idx = pos > 0
    auc = (
        float(pos @ (b - neg.cumsum() + neg / 2) / (a * b)) if a * b else "single class"
    )
    ap = (
        float(pos[idx] @ (pos.cumsum()[idx] / (pos + neg).cumsum()[idx]) / a)
        if a
        else "no positive cases"
    )
    return {
        "roc_auc": auc,
        "pr_auc": ap,
        "ECE": float(ece),
        "brier": float(w @ (err**2) / n),
    }


def pair(metric, values):
    require(len(values) == 3 and all(len(v) == 2 for v in values))
    reasons = sorted(
        {
            f"{s}/{r}: {x}"
            for s, v in zip(SEEDS, values, strict=True)
            for r, x in zip(ROLES, v, strict=True)
            if isinstance(x, str)
        }
    )
    if reasons:
        return " | ".join(reasons)
    z = np.asarray(values, float)
    require(np.isfinite(z).all())
    delta = z[:, 1] - z[:, 0]
    return (
        float(z[:, 0].mean()),
        float(z[:, 1].mean()),
        float(delta.mean()) * (-1 if metric in ("roc_auc", "pr_auc") else 1),
    )


def summarize(point, draws):
    valid = [v for v in draws if not isinstance(v, str)]
    failures = Counter(v for v in draws if isinstance(v, str))
    ok = not isinstance(point, str)
    show = ok and len(valid) * 100 >= 95 * len(draws)
    result = {
        "attempted": len(draws),
        "valid": len(valid),
        "invalid": sum(failures.values()),
        "invalid_patterns": dict(failures),
        "original_failure": None if ok else point,
        "status": "original incomplete"
        if not ok
        else ("reported" if show else "below 95%"),
    }
    for j, k in enumerate(("source", "target", "degradation")):
        result[k] = {
            "mean": point[j] if ok else None,
            "interval": [percentile([v[j] for v in valid], p) for p in (0.025, 0.975)]
            if show
            else None,
        }
    return result


def bootstrap(task, cells, ref):
    domains = DOMAINS
    registry = {
        d: tuple(sorted(set(cells[domains[1 - i], 42, ROLES[1]][0])))
        for i, d in enumerate(domains)
    }
    expected = {(s, k, r) for s in domains for k in SEEDS for r in ROLES}
    require(set(cells) == expected)
    for (s, _, r), (ids, _, _) in cells.items():
        d = s if r == ROLES[0] else domains[1 - domains.index(s)]
        require(
            set(ids) <= set(registry[d])
            and (r == ROLES[0] or set(ids) == set(registry[d]))
        )

    def evaluate(counts, check=False):
        result = {}
        for i, s in enumerate(domains):
            t = domains[1 - i]
            rows = []
            for k in SEEDS:
                vals = []
                for r, d in zip(ROLES, (s, t), strict=True):
                    v = score(task, cells[s, k, r], counts[d])
                    if check:
                        old = ref[s, k][r]
                        gold = old.get("scores", old)
                        require(v.keys() == gold.keys())
                        for name, x in v.items():
                            require(
                                (gold[name] is None and old["undefined"][name] == x)
                                if isinstance(x, str)
                                else abs(gold[name] - x) < 1e-12
                            )
                    vals.append(v)
                rows.append(vals)
            for name in rows[0][0]:
                result[s, t, name] = pair(
                    name, [[v[name] for v in row] for row in rows]
                )
        return result

    points = evaluate({d: Counter(registry[d]) for d in domains}, True)
    draws = {k: [] for k in points}
    rng = Random(915)
    for _ in range(B):
        counts = {d: draw_patient_counts(registry[d], rng) for d in domains}
        for key, value in evaluate(counts).items():
            draws[key].append(value)
    return {
        f"{s} to {t}": {
            name: summarize(points[a, b, name], draws[a, b, name])
            for a, b, name in points
            if a == s
        }
        for s, t in (domains, domains[::-1])
    }


class Collector:
    """Private evaluation cells for a single worker and a single task."""

    def __init__(self):
        self.cells = {}

    def __call__(self, source, seed, part, keys, y, p):
        require(source in DOMAINS and seed in SEEDS and part in ROLES)
        domain = source if part == ROLES[0] else DOMAINS[1 - DOMAINS.index(source)]
        key = source, seed, part
        require(key not in self.cells and all(d == domain for d, _ in keys))
        self.cells[key] = cell("mortality", [pid for _, pid in keys], y, p)

    def finish(self, result, mode):
        require(mode in ("demo", "full"))
        ref = {(r["source"], r["seed"]): r for r in result["runs"]}
        require(len(ref) == len(result["runs"]) == 6 and len(self.cells) == 12)
        for i, s in enumerate(DOMAINS):
            for k in SEEDS:
                require(ref[s, k]["target"] == DOMAINS[1 - i])
        scope = "public demos" if mode == "demo" else "full data"
        try:
            return {
                "task": "mortality",
                "scope": scope + ", conditional on fixed fits",
                "D206_exact": None,
                "results": bootstrap("mortality", self.cells, ref),
            }
        finally:
            self.cells.clear()
