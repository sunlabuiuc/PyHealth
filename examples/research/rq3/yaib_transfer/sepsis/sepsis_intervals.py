"""Fixed-fit patient bootstrap. All cells and multiplicities stay in memory."""

from collections import Counter
from random import Random

import numpy as np

SEEDS = (42, 1337, 2024)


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
METRICS = ("roc_auc", "pr_auc", "ECE", "brier")
ROLES = ("source", "target")
B = 2000


def require(ok):
    if not ok:
        raise ValueError("Failed aggregate audit")


class Cell:
    """Fixed valid hours mapped to domain registry indices. Group tied scores once."""

    def __init__(self, registry, owners, y, p):
        ids = {k: i for i, k in enumerate(registry)}
        require(len(ids) == len(registry) > 0 and set(owners) <= ids.keys())
        self.n = len(ids)
        self.owner = np.array([ids[k] for k in owners], dtype=np.int64)
        y, p = np.asarray(y), np.asarray(p, dtype=float)
        require(y.shape == p.shape == self.owner.shape and y.size > 0)
        require(
            np.isin(y, [0, 1]).all()
            and np.isfinite(p).all()
            and ((p >= 0) & (p <= 1)).all()
        )
        self.y = y.astype(float)
        self.resid = p - self.y
        self.sq = self.resid**2
        self.bins = np.searchsorted(np.arange(1, 20) / 20, p, side="left")
        # All ranking contributions can be computed at positive score levels.
        thresholds = np.unique(p[y == 1])[::-1]
        self.hit = y == 1
        self.pos_group = np.searchsorted(-thresholds, -p[self.hit])
        neg = p[~self.hit]
        self.above = np.searchsorted(-thresholds, -neg, side="right")
        self.atleast = np.searchsorted(-thresholds, -neg, side="left")
        self.k = len(thresholds)

    def score(self, m):
        m = np.asarray(m)
        require(m.shape == (self.n,) and m.dtype.kind in "iu" and (m >= 0).all())
        w = m[self.owner].astype(float)
        n = w.sum()
        if n == 0:
            return {k: "empty holdout" for k in METRICS}
        ans = {
            "ECE": float(abs(np.bincount(self.bins, weights=w * self.resid)).sum() / n),
            "brier": float((w @ self.sq) / n),
        }
        tp = np.bincount(self.pos_group, weights=w[self.hit], minlength=self.k)
        pos = tp.sum()
        if not pos:
            return dict(ans, roc_auc="no positive hours", pr_auc="no positive hours")
        neg = n - pos

        def cumulative(groups):
            return np.bincount(
                groups, weights=w[~self.hit], minlength=self.k + 1
            ).cumsum()[: self.k]

        greater = cumulative(self.above)
        ge = cumulative(self.atleast)
        active = tp > 0
        recall_n = tp.cumsum()[active]
        ans["pr_auc"] = float(tp[active] @ (recall_n / (recall_n + ge[active])) / pos)
        ans["roc_auc"] = (
            float(tp @ (neg - (greater + ge) / 2) / (pos * neg))
            if neg
            else "no negative hours"
        )
        return ans


def draw(registries, rng):
    result = {}
    for domain in DOMAINS:
        ids = registries[domain]
        c = draw_patient_counts(ids, rng)
        result[domain] = np.fromiter((c[k] for k in ids), dtype=np.int64)
        require(result[domain].sum() == len(ids))
    return result


def pair(scores, metric):
    failed = []
    values = []
    for seed in SEEDS:
        row = []
        for role in ROLES:
            v = scores[seed, role][metric]
            if isinstance(v, str):
                failed.append(f"{seed} {role} {v}")
            else:
                require(np.isfinite(v) and -1e-12 <= v <= 1 + 1e-12)
                row.append(v)
        values.append(row)
    if failed:
        return None, " | ".join(failed)
    a, b = np.asarray(values).mean(axis=0)
    delta = a - b if metric in METRICS[:2] else b - a
    return (float(a), float(b), float(delta)), None


def summarize(original, valid, reasons, total):
    require(total > 0 and len(valid) + sum(reasons.values()) == total)
    point, failure = original
    allowed = point is not None and len(valid) * 100 >= 95 * total
    why = failure or (None if allowed else "fewer than 95% valid draws")
    out = {
        "attempted": total,
        "valid": len(valid),
        "invalid": total - len(valid),
        "invalid_reasons": dict(reasons),
        "suppression": why,
    }
    for i, name in enumerate((*ROLES, "degradation")):
        vals = [v[i] for v in valid]
        ci = None
        if allowed:
            ci = [percentile(vals, p) for p in (0.025, 0.975)]
            require(
                np.allclose(
                    ci,
                    np.quantile(vals, [0.025, 0.975], method="linear"),
                    rtol=0,
                    atol=1e-14,
                )
            )
        out[name] = {"estimate": None if point is None else point[i], "ci95": ci}
    return out


def bootstrap(reg, cells):
    require(
        set(reg) == set(DOMAINS)
        and all(len(ids) == len(set(ids)) > 0 for ids in reg.values())
    )
    require(set(cells) == {(s, k, r) for s in DOMAINS for k in SEEDS for r in ROLES})

    def evaluate(counts):
        result = {}
        for src, dst in (DOMAINS, DOMAINS[::-1]):
            scores = {
                (k, r): cells[src, k, r].score(counts[d])
                for k in SEEDS
                for r, d in zip(ROLES, (src, dst), strict=True)
            }
            for metric in METRICS:
                result[src, metric] = pair(scores, metric)
        return result

    point = evaluate({d: np.ones(len(reg[d]), dtype=int) for d in DOMAINS})
    values = {k: [] for k in point}
    reasons = {k: Counter() for k in point}
    rng = Random(915)
    for _ in range(B):
        counts = draw(reg, rng)
        for k, (v, why) in evaluate(counts).items():
            if v is None:
                reasons[k][why] += 1
            else:
                values[k].append(v)
    return {
        s: {m: summarize(point[s, m], values[s, m], reasons[s, m], B) for m in METRICS}
        for s in DOMAINS
    }


class Collector:
    """Consume only fixed test scores from the same point evaluation."""

    def __init__(self):
        self.reg = {}
        self.cells = {}
        self.checked = 0

    def register(self, data):
        require(not self.reg and set(data) == set(DOMAINS))
        for d in DOMAINS:
            self.reg[d] = tuple(sorted({str(r["patient_id"]) for r in data[d]}))
            require(self.reg[d])

    def add(self, source, seed, part, keys, lookup, y, p, stats):
        require(
            source in DOMAINS
            and seed in SEEDS
            and part in ("source_test", "target_test")
        )
        role = "source" if part == "source_test" else "target"
        domain = source if role == "source" else next(d for d in DOMAINS if d != source)
        key = (source, seed, role)
        require(key not in self.cells and len(keys) == len(set(keys)) == stats["stays"])
        require(all(k[0] == domain for k in keys))
        if role == "target":
            require(set(keys) == {k for k in lookup if k[0] == domain})
        lengths = [len(lookup[k]["dynamic"]["time"]) for k in keys]
        require(sum(lengths) == len(y) == stats["valid_hours"])
        require(len({k[1] for k in keys}) == stats["patients"])
        owners = [k[1] for k, n in zip(keys, lengths, strict=True) for _ in range(n)]
        cell = Cell(self.reg[domain], owners, y, p)
        unit = cell.score(np.ones(cell.n, dtype=int))
        for m in METRICS:
            value = stats["metrics"][m]
            if value is None:
                require(isinstance(unit[m], str) and m in stats["undefined"])
            else:
                require(not isinstance(unit[m], str) and abs(unit[m] - value) < 1e-10)
            self.checked += 1
        self.cells[key] = cell

    def finish(self, points):
        import resource

        require(self.checked == 48 and len(points["pairs"]) == 6)
        report = bootstrap(self.reg, self.cells)
        return {
            "task": "YAIBSepsis",
            "mode": points["mode"],
            "head": points["head"],
            "exact_E195_pairs": None,
            "weighted_unit_checks": self.checked,
            "registry_sizes": {d: len(self.reg[d]) for d in DOMAINS},
            "draws": B,
            "bootstrap_seed": 915,
            "split_seeds": list(SEEDS),
            "condition": "fixed fits; complete paired draws; linear 2.5/97.5 percentiles",
            "minimum_valid_fraction": 0.95,
            "by_source": report,
            "peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        }
