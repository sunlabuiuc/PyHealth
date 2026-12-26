"""Synthetic expansion, edge cases, shared draws and gate tests."""

from itertools import product
from random import Random
from unittest.mock import patch

import cluster_aki as c
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def reject(fn):
    try:
        fn()
    except (ValueError, AssertionError):
        return
    raise RuntimeError


def check():
    # Multiple noncontiguous stays for one synthetic cluster, unequal hours and ties.
    idx = np.array([0, 0, 1, 2, 0, 0, 0, 1])
    y = np.array([1, 1, 0, 1, 0, 1, 0, 0])
    p = np.array([0.05, 0.05, 0.8, 0.8, 0.5, 0.51, 0.5, 1.0])
    cell = c.Cell(idx, y, p, 4)
    for counts in product(range(4), repeat=4):
        m = np.array(counts)
        a, b, e, f = cell.score(m)
        u, v = np.repeat(y, m[idx]), np.repeat(p, m[idx])
        if not len(u):
            assert a is b is e is f is None
            continue
        if len(set(u)) > 1:
            assert abs(a - roc_auc_score(u, v)) < 1e-12
        else:
            assert a is None
        if u.sum():
            assert abs(b - average_precision_score(u, v)) < 1e-12
        else:
            assert b is None
        errors = []
        for i in range(20):
            mask = (v <= (i + 1) / 20) & ((v > i / 20) | (i == 0))
            errors.append(abs(sum(v[mask]) - sum(u[mask])))
        assert abs(e - sum(errors) / len(u)) < 1e-12
        assert abs(f - np.mean((u - v) ** 2)) < 1e-12
    for bad in ([1, 2], [0, 0, 0, -1], [0.1, 0.2, 0.3, 0.4]):
        reject(lambda bad=bad: cell.score(np.array(bad)))
    for bad in (np.nan, np.inf, -0.1, 1.1):
        reject(lambda bad=bad: c.Cell([0], [0], [bad], 1))
    reject(lambda: c.Cell([2], [0], [0.5], 2))
    reject(lambda: c.Cell([0], [2], [0.5], 1))
    reject(lambda: c.bootstrap({}, {}))
    pairs = {
        (k, r): ((0.75,) * 4 if r == "source" else (0.25,) * 4)
        for k in c.SEEDS
        for r in ("source", "target")
    }
    assert [c.aggregate(pairs, i)[0][2] for i in range(4)] == [0.5, 0.5, -0.5, -0.5]
    pairs[1337, "target"] = (None, None, 0.3, 0.4)
    assert c.aggregate(pairs, 0) == (None, "1337_target_no_positive")
    assert c.aggregate(pairs, 1)[0] is None and c.aggregate(pairs, 2)[0] is not None
    for n in (1899, 1900):
        seq = [(i / 2000,) * 3 for i in range(n)]
        r = c.summarize(((0.5,) * 3, None), seq, {"empty": 2000 - n})
        if n == 1899:
            assert r["target"]["ci95"] is None
        else:
            np.testing.assert_allclose(
                r["degradation"]["ci95"], [0.025 * 1899 / 2000, 0.975 * 1899 / 2000]
            )
    assert (
        c.summarize((None, "missing"), [(0.0,) * 3] * 2000, {})["source"]["ci95"]
        is None
    )

    # Verify all six uses of the same domain observe one identical vector.
    class Spy:
        def __init__(self, d):
            self.d = d

        def score(self, m):
            assert len(m) == sizes[self.d]
            seen[self.d].append(m)
            return (0.5,) * 4

    sizes = dict(zip(c.DOMAINS, (4, 5), strict=True))
    seen = {d: [] for d in c.DOMAINS}
    cells = {
        (s, k, r): Spy(d)
        for s, t in (c.DOMAINS, c.DOMAINS[::-1])
        for k in c.SEEDS
        for r, d in (("source", s), ("target", t))
    }
    with patch.object(c, "B", 20):
        assert len(c.bootstrap(cells, sizes)) == 8
    rng = Random(915)
    for j in range(21):
        for d, n in sizes.items():
            v = seen[d][6 * j : 6 * j + 6]
            assert len(v) == 6 and all(x is v[0] for x in v)
            want = (
                np.ones(n)
                if not j
                else np.bincount(rng.choices(list(range(n)), k=n), minlength=n)
            )
            np.testing.assert_array_equal(v[0], want)
    print(
        "PASS 256 expansion cases, ties, bins, uneven hours, empty and one-class draws, malformed inputs, sign, gate, pairing, shared counts and RNG"
    )


if __name__ == "__main__":
    check()
