"""Collect the paired LOS estimates without reading or writing patient files."""

import math
from pathlib import Path

import cluster_los as ci
from cluster_los import require

require(
    Path(ci.__file__).resolve() == Path(__file__).resolve().with_name("cluster_los.py")
)

SCOPES = {
    "demo": "Public MIMIC-IV Demo 2.2 and eICU-CRD Demo 2.0.1",
    "full": "Full MIMIC-IV and eICU-CRD inputs supplied by the launcher",
}


class Intervals:
    """One invocation. No model access and no persisted patient information."""

    def __init__(self):
        self.registry = None
        self.observed = {}
        self.support = {}

    def prepare(self, rows, domains, seeds):
        require(self.registry is None and not self.support)
        require(domains == ci.DOMAINS and seeds == ci.SEEDS)
        self.registry = ci.Registry(
            {d: {k[1] for k in rows if k[0] == d} for d in domains}
        )

    def capture(self, source, seed, role, expected, restored, scores, hours):
        target = ci.DOMAINS[1 - ci.DOMAINS.index(source)]
        domain = source if role == "source_test" else target
        n, patients = self.registry.add(domain, role, seed, restored, expected)
        require(n == hours)
        self.support[source, seed, role] = (patients, len(expected), n)
        for metric in ci.METRICS:
            value = scores["hour_" + metric]
            require(math.isfinite(value) and value >= 0)
            self.observed[source, seed, role, metric] = value

    def finish(self, result, mode):
        """Use the point report as the reference for all 24 hourly scores."""
        require(result["task"] == "YAIBLengthOfStayTransfer")
        require(mode in SCOPES and result["provenance"]["mode"] == mode)
        require(len(result["runs"]) == 6 and len(self.observed) == 24)
        reference = {}
        delta = 0.0
        for item in result["runs"]:
            source, seed = item["source"], item["seed"]
            require(seed in ci.SEEDS and {source, item["target"]} == set(ci.DOMAINS))
            require(item["checks"]["frozen_across_domains"] is True)
            require(all(v is True for v in item["checks"].values()))
            for role in ci.ROLES:
                cell = item[role]
                counts = item["counts"][role]
                require(cell["undefined_reason"] is None)
                require(
                    self.support[source, seed, role]
                    == (counts["patients"], counts["stays"], cell["valid_hours"])
                )
                for metric in ci.METRICS:
                    key = (source, seed, role, metric)
                    value = cell["metrics_hours"]["hour_" + metric]
                    require(key not in reference and math.isfinite(value))
                    delta = max(delta, abs(value - self.observed[key]))
                    reference[key] = value
        require(reference.keys() == self.observed.keys() and delta == 0)
        report = ci.bootstrap(self.registry, reference)
        self.registry = None
        report.update(
            task="YAIBLengthOfStayTransfer",
            units="hours",
            scope=SCOPES[mode],
            fit_seeds=ci.SEEDS,
            bootstrap_seed=ci.BOOT_SEED,
            replicates=ci.DRAWS,
            estimand="Equal seeds, pooled hours. Degradation = target minus source.",
            sampling="Fixed fits. One domain draw shared over all seeds and roles.",
            ci="Linear 2.5/97.5 percentiles. Internal minimum 95% valid.",
        )
        report["audit"].update(
            verified_hourly_points=len(reference),
            max_native_point_delta_hours=delta,
            all_cell_supports_matched=True,
            frozen_state_checked=True,
        )
        return report
