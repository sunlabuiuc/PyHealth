"""Collect the frozen evaluation stream once, then resample patient clusters."""

import resource

import cluster_aki as c
import numpy as np


class Intervals:
    def __init__(self, m, e):
        self.registry = {}
        for domain, rows in zip(c.DOMAINS, (m, e), strict=True):
            patients = sorted({str(r["patient_id"]) for r in rows})
            assert patients
            self.registry[domain] = {p: i for i, p in enumerate(patients)}
        self.sizes = {d: len(r) for d, r in self.registry.items()}
        self.cells = {}
        self.errors = []

    def add(self, source, seed, part, rows, ys, ps, scores):
        assert (
            source in c.DOMAINS
            and seed in c.SEEDS
            and part in ("source_test", "target_test")
        )
        role = part.removesuffix("_test")
        domain = source if role == "source" else c.DOMAINS[1 - c.DOMAINS.index(source)]
        key = (source, seed, role)
        assert key not in self.cells
        ids = []
        for (k, row), y, p in zip(rows, ys, ps, strict=True):
            assert k == (domain, str(row["patient_id"]), str(row["stay_id"]))
            assert len(y) == len(p) == len(row["aki"]["time"])
            ids.append(self.registry[domain][k[1]])
        n = self.sizes[domain]
        if role == "target":
            assert len(set(ids)) == n
        cell = c.Cell(
            np.repeat(ids, [len(y) for y in ys]),
            np.concatenate(ys),
            np.concatenate(ps),
            n,
        )
        weighted = cell.score(np.ones(n, dtype=int))
        for name, v in zip(c.NAMES, weighted, strict=True):
            assert (v is None) == (scores[name] is None)
            if v is not None:
                error = abs(v - scores[name])
                assert error < 1e-10
                self.errors.append(error)
        self.cells[key] = cell

    def finish(self, mode, rows):
        seen = set()
        for row in rows:
            key = (row["source"], row["seed"], row["split"].removesuffix("_test"))
            assert key not in seen
            seen.add(key)
            cell = self.cells[key]
            assert cell.idx.size == row["steps"] and cell.pos.sum() == row["positives"]
            assert (cell.total > 0).sum() == row["patients"]
        assert seen == self.cells.keys()
        result = {
            "task": "aki",
            "mode": mode,
            "registry_sizes": self.sizes,
            "fit_seeds": c.SEEDS,
            "bootstrap_seed": 915,
            "replicates": c.B,
            "method": "Fixed fits, shared patient counts within each domain, valid paired triples, linear percentiles, 95% validity gate",
            "native_max_delta": max(self.errors),
            "matched_metrics": len(self.errors),
            "rows": c.bootstrap(self.cells, self.sizes),
        }
        result["peak_rss_kib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return result
