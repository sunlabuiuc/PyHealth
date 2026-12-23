"""Fixed-fit LOS bootstrap. No I/O and no patient or replicate export."""

import math
from collections import Counter
from random import Random

import numpy as np

DOMAINS = ("mimic4", "eicu")
SEEDS = (42, 1337, 2024)
ROLES = ("source_test", "target_test")
METRICS = ("mae", "rmse")
COLUMNS = ("source", "target", "degradation")
DRAWS = 2000
BOOT_SEED = 915


def require(ok):
    if not ok:
        raise ValueError("Invalid LOS bootstrap contract")


class Registry:
    """One table per eligible domain. Axes are patient, role, seed, statistic."""

    def __init__(self, members):
        self.tables = []
        self.index = {}
        self.done = set()
        for d in DOMAINS:
            names = sorted(members[d])
            require(names and len(names) == len(set(names)))
            self.index[d] = dict(zip(names, range(len(names)), strict=True))
            self.tables.append(np.zeros((len(names), 2, 3, 3), dtype=np.float64))

    def add(self, domain, role, seed, restored, expected):
        slot = domain, role, seed
        require(slot not in self.done and restored and set(restored) == expected)
        index = self.index[domain]
        if role == "target_test":
            require({k[1] for k in restored} == set(index))
        table = self.tables[DOMAINS.index(domain)][
            :, ROLES.index(role), SEEDS.index(seed)
        ]
        for (d, pid, _), (truth, pred) in restored.items():
            require(d == domain and pid in index)
            truth, pred = np.asarray(truth, float), np.asarray(pred, float)
            require(truth.ndim == 1 and truth.shape == pred.shape and len(truth) > 0)
            with np.errstate(over="ignore", invalid="ignore"):
                err = pred - truth
                row = np.array([np.abs(err).sum(), np.square(err).sum(), len(err)])
                require(np.isfinite(row).all())
                table[index[pid]] += row
        require(np.isfinite(table).all())
        self.done.add(slot)
        return int(table[:, 2].sum()), int(np.count_nonzero(table[:, 2]))

    def checked(self):
        require(self.done == {(d, r, s) for d in DOMAINS for r in ROLES for s in SEEDS})
        for t in self.tables:
            hours = t[..., 2]
            require(np.isfinite(t).all() and (t >= 0).all())
            require(np.equal(hours, np.floor(hours)).all())
            require((hours.sum(axis=0) > 0).all() and (hours[:, 1] > 0).all())
            require((t[hours == 0] == 0).all())
            # A held subject contributes exactly the same hours as that subject
            # in the opposite direction's complete target, or zero if absent.
            require(np.all(hours[:, 1] == hours[:, 1, :1]))
            require(np.all((hours[:, 0] == 0) | (hours[:, 0] == hours[:, 1])))
        return self.tables


def totals(tables, counts):
    """Share each domain's multiplicities over both roles and all three seeds."""
    out = []
    for t, m in zip(tables, counts, strict=True):
        require(m.shape == (len(t),) and m.dtype.kind in "iu")
        require((m >= 0).all() and int(m.sum()) == len(t))
        out.append((m @ t.reshape(len(t), -1)).reshape(2, 3, 3))
    return np.stack(out)


def paired(values, direction, metric):
    """Average seed estimates. A missing side invalidates this entire triple."""
    seeds = []
    for i in range(3):
        pair = []
        for role, domain in enumerate((direction, 1 - direction)):
            v = values[domain, role, i]
            n = v[2]
            if n == 0:
                return None, COLUMNS[role] + "_no_valid_hours"
            if not math.isfinite(n) or n < 0 or not float(n).is_integer():
                return None, COLUMNS[role] + "_bad_denominator"
            numerator = v[metric]
            if not math.isfinite(numerator) or numerator < 0:
                return None, COLUMNS[role] + "_invalid_error_sum"
            val = float(numerator) / float(n)
            pair.append(val if metric == 0 else math.sqrt(val))
        seeds.append((*pair, pair[1] - pair[0]))
    return tuple(math.fsum(col) / 3 for col in zip(*seeds, strict=True)), None


def linear(data, p):
    ordered = sorted(data)
    at = (len(ordered) - 1) * p
    lo = int(at)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (at - lo) * (ordered[hi] - ordered[lo])


def summarize(point, draws, failures, attempts, point_reason=None):
    require(type(attempts) is int and attempts > 0)
    require(attempts == len(draws) + sum(failures.values()))
    require((point is None) == (point_reason is not None))
    require(all(type(v) is int and v >= 0 for v in failures.values()))
    require(all(len(row) == 3 and all(map(math.isfinite, row)) for row in draws))
    require(point is None or (len(point) == 3 and all(map(math.isfinite, point))))
    valid = len(draws)
    reason = point_reason
    if not reason and valid * 100 < attempts * 95:
        reason = "valid_fraction_below_0.95"
    if not reason and valid < 2:
        reason = "fewer_than_two_valid_draws"
    summary = {
        "attempted": attempts,
        "valid": valid,
        "invalid": attempts - valid,
        "valid_fraction": valid / attempts,
        "invalid_reasons": dict(failures),
        "interval_suppression_reason": reason,
    }
    for j, name in enumerate(COLUMNS):
        interval = None
        if reason is None:
            x = [draw[j] for draw in draws]
            interval = [linear(x, p) for p in (0.025, 0.975)]
            check = np.quantile(x, (0.025, 0.975), method="linear")
            require(np.allclose(interval, check, rtol=0, atol=1e-11))
        summary[name] = {
            "estimate": None if point is None else point[j],
            "ci95_percentile": interval,
        }
    return summary


def bootstrap(registry, reference, attempts=DRAWS):
    require(type(attempts) is int and attempts > 0)
    tables = registry.checked()
    original = totals(tables, [np.ones(len(t), dtype=int) for t in tables])
    keys = [(d, m) for d in range(2) for m in range(2)]
    points, draws, failures = {}, {k: [] for k in keys}, {k: Counter() for k in keys}
    max_point_delta = 0.0
    for d, m in keys:
        base, reason = paired(original, d, m)
        require(reason is None)
        per_seed = []
        for j, seed in enumerate(SEEDS):
            pair = []
            for role, domain in enumerate((d, 1 - d)):
                v = original[domain, role, j]
                val = v[m] / v[2]
                actual = float(val if m == 0 else math.sqrt(val))
                expected = reference.get((DOMAINS[d], seed, ROLES[role], METRICS[m]))
                require(expected is not None and math.isfinite(expected))
                max_point_delta = max(max_point_delta, abs(actual - expected))
                pair.append(expected)
            per_seed.append((*pair, pair[1] - pair[0]))
        point = tuple(math.fsum(col) / 3 for col in zip(*per_seed, strict=True))
        require(np.allclose(point, base, rtol=0, atol=1e-10))
        points[d, m] = point
    require(max_point_delta <= 1e-10)

    rng = Random(BOOT_SEED)
    max_draw_delta = 0.0
    for _ in range(attempts):
        # Match cluster.py's Random.choices with domain order and sorted members.
        picks = [rng.choices(range(len(t)), k=len(t)) for t in tables]
        freq = [
            np.bincount(x, minlength=len(t)) for x, t in zip(picks, tables, strict=True)
        ]
        weighted = totals(tables, freq)
        # Independent calculation by duplicating selected patient contributions.
        explicit = np.stack(
            [t[x].sum(axis=0) for x, t in zip(picks, tables, strict=True)]
        )
        require(np.array_equal(weighted[..., 2], explicit[..., 2]))
        require(np.allclose(weighted, explicit, rtol=2e-12, atol=1e-10))
        for d, m in keys:
            sample, reason = paired(weighted, d, m)
            both = explicit[[d, 1 - d], [0, 1]]
            if reason is not None:
                if reason.endswith("_no_valid_hours"):
                    require((both[..., 2] == 0).any())
                failures[d, m][reason] += 1
                continue
            require((both[..., 2] > 0).all())
            rates = both[..., m] / both[..., 2]
            means = (np.sqrt(rates) if m else rates).mean(axis=1)
            check = (means[0], means[1], means[1] - means[0])
            max_draw_delta = max(
                max_draw_delta,
                max(abs(a - b) for a, b in zip(sample, check, strict=True)),
            )
            draws[d, m].append(sample)
    require(max_draw_delta < 1e-9)
    return {
        "results": [
            {
                "source_domain": DOMAINS[d],
                "target_domain": DOMAINS[1 - d],
                "metric": METRICS[m],
                **summarize(points[d, m], draws[d, m], failures[d, m], attempts),
            }
            for d, m in keys
        ],
        "audit": {
            "max_point_delta_grouped_hours": max_point_delta,
            "max_draw_delta_explicit_hours": float(max_draw_delta),
            "patient_table_bytes": sum(t.nbytes for t in tables),
            "replicated_denominators_equal": True,
            "numpy_linear_quantiles_checked": True,
        },
    }
