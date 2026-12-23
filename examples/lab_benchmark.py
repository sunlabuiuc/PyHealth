# Zhaojie Chai (ZhaojieC)
"""ModelBenchmark adapter for a training-item support diagnostic, with no labels."""

import math
from collections import defaultdict
from dataclasses import replace
from statistics import mean, pstdev

from examples import demo_lab_coverage as demo
from pyhealth.benchmarks.model import ModelBenchmark
from pyhealth.datasets.splitter import PatientSplit

MODEL = "training_item_support"
RATIOS = (0.8, 0.1, 0.1)
FRACTIONS = (0.01, 0.05, 0.1, 0.25, 1.0)
SEEDS = (42, 1337, 2024)
PARTITIONS = ("validation", "test")
MIN_SUPPORT = 11


def require(ok):
    if not ok:
        raise ValueError("invalid diagnostic")


def key(partition, fraction, measure):
    return f"{partition}.pct{round(fraction * 100):03d}.{measure}"


def rate(num, den):
    require(0 <= num <= den)
    return num / den if den else math.nan


class Windows:
    """A lazy, in-memory dataset over the checked prototype's exact windows."""

    def __init__(self, source, *, native, dev=False, cache_dir=None):
        require(not dev and cache_dir is None)
        self.native = native
        self.rows, self.support = source()
        self.index = demo.index_of(self.rows)
        require(all(w["events"] for w in self.rows))
        self.called = []

    def set_task(self, task, *, split):
        require(isinstance(task, self.native) and type(split) is PatientSplit)
        self.called.append(split.seed)
        parts = tuple(tuple(map(int, v)) for v in split.split_indices(self.index))
        require(
            sorted(i for part in parts for i in part) == list(range(len(self.rows)))
        )
        return tuple((self, part) for part in parts)


def score_seed(data, full, seed, external=None, reserved=()):
    """One unweighted rate per metric per split. Never persist individual splits."""
    rows = data.rows
    values, denoms = {}, {}
    previous, vocabulary = set(), set()
    holders = {}
    for fraction in FRACTIONS:
        train, valid, test = demo.aligned(rows, seed, fraction)
        require((valid, test) == full[1:])
        require(previous <= set(train) <= set(full[0]))
        require(fraction != 1.0 or train == full[0])
        previous = set(train)
        model = demo.fit(rows, train)
        items = {e[1] for i in train for e in rows[i]["events"]}
        require(vocabulary <= items and model.items == items)
        vocabulary = items
        for partition, indices in zip(PARTITIONS, (valid, test), strict=True):
            batch = [rows[i] for i in indices]
            holders[partition] = {w["pid"] for w in batch}
            if external is None:
                counts = demo.score_checked(batch, model, (), items)
            else:
                counts = demo.score_checked(batch, external, reserved)
            for metric, (num, den) in zip(demo.METRICS, counts, strict=True):
                name = key(partition, fraction, metric)
                denoms[name] = int(den)
                values[name] = rate(int(num), int(den))
    return values, denoms, holders


class LabBenchmark(ModelBenchmark):
    """Use upstream evaluation, split iteration, summary, writing and reopening."""

    def __init__(
        self,
        source,
        version,
        output,
        native,
        view,
        kind=MODEL,
        external=None,
        reserved=(),
    ):
        require((external is None) == (kind == MODEL))
        self.external, self.reserved = external, reserved
        self.kind, self.native, self.view = kind, native, view
        self.target = type(external) if external is not None else demo.Support
        require(tuple(demo.SEEDS) == SEEDS and tuple(demo.FRACTIONS) == FRACTIONS)
        require(tuple(demo.RATIOS) == RATIOS)
        config = {
            "task": {
                "id": native.task_name,
                "target": native,
                "dataset": {"target": Windows, "source": source, "native": native},
            },
            "split": {
                "target": PatientSplit,
                "params": {"ratios": RATIOS, "seeds": SEEDS},
            },
            "models": [{"id": kind, "target": self.target, "version": version}],
        }
        super().__init__({"paths": {"output_dir": str(output)}}, [config])
        self.calls = []
        self.opportunities = defaultdict(int)
        self.unions = defaultdict(set)
        self.rechecks = 0

    def _train_and_test(self, task, model, seed, parts, output_dir):
        require(output_dir is None and model["target"] is self.target)
        data = parts[0][0]
        require(all(d is data for d, _ in parts))
        metrics, counts, holders = score_seed(
            data, tuple(v for _, v in parts), seed, self.external, self.reserved
        )
        for name, count in counts.items():
            self.opportunities[name] += count
        for part, pids in holders.items():
            self.unions[part].update(pids)
        self.calls.append(seed)
        return metrics

    def _evaluate_one(self, task, model, dataset, output_dir):
        # A None *inner* output directory disables upstream split.json, which
        # would otherwise contain patient keys. The outer native writer stays on.
        result = super()._evaluate_one(task, model, dataset, None)
        require(tuple(dataset.called) == tuple(self.calls) == SEEDS)
        require(result.status == "success" and result.artifact is None)
        seeds = result.metadata["seeds"]
        require(list(seeds) == list(map(str, SEEDS)))
        require(set(result.metrics) == set(self.opportunities))
        require(
            len(result.metrics) == len(FRACTIONS) * len(PARTITIONS) * len(demo.METRICS)
        )
        for name, summary in result.metrics.items():
            # Fail closed on unsupported or incomplete panels in this fixed demo.
            obs = [seeds[str(seed)]["metrics"][name] for seed in SEEDS]
            require(
                all(v is not None and math.isfinite(v) and 0 <= v <= 1 for v in obs)
            )
            require(len(self.unions[name.split(".")[0]]) >= MIN_SUPPORT)
            require(self.opportunities[name] >= MIN_SUPPORT)
            require(
                math.isclose(summary["mean"], mean(obs), abs_tol=5.1e-11, rel_tol=0)
            )
            require(
                math.isclose(summary["std"], pstdev(obs), abs_tol=5.1e-11, rel_tol=0)
            )
            self.rechecks += 1
        # Replace only private metadata before the upstream atomic write. Keep
        # the upstream Result's original metrics object and status unchanged.
        fields = {
            "estimand": (
                "Training-item membership only, without value bins or weights"
                if self.external is None
                else "Local numeric tokenizer hits under the supplied fixed mapping"
            ),
            "clinical_scores": False,
            "pretrained_coverage": None,
            "pretrained_reason": (
                "No pretrained dictionary evaluated"
                if self.external is None
                else "Local file supplied. Caller must attest provenance and mapping."
            ),
            "measurement": self.kind,
            "dataset": "MIMIC-IV demo 2.2",
            "view": self.view,
            "task": self.native.task_name,
            "split": "PatientSplit with nested LabelEfficiencySplit training prefixes",
            "ratios": list(RATIOS),
            "fractions": list(FRACTIONS),
            "seed_schedule": list(SEEDS),
            "aggregation": "equal seed mean and population SD (ddof=0)",
            "seed_details": "withheld before save",
            "support": dataset.support,
            "pooled_opportunities": dict(sorted(self.opportunities.items())),
            "support_rule": "at least 11 pooled opportunities and 11 union patients",
        }
        public = replace(result, metadata=fields)
        require(public.metrics is result.metrics)
        self.unions.clear()
        return public
