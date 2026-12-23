# Zhaojie Chai (ZhaojieC)
"""Offline eICU demo YAIB density baseline. Run against the official manifest."""

import argparse
import csv
import gzip
import hashlib
import json
import logging
import math
from collections import defaultdict
from contextlib import redirect_stderr
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from statistics import mean, pstdev
from types import SimpleNamespace as Box

import numpy as np
import polars as pl
import torch

from pyhealth.benchmarks import (
    subgroup_events,
    subgroup_keyed,
    subgroup_result,
    subgroups,
)
from pyhealth.benchmarks.model import ModelBenchmark
from pyhealth.datasets import PatientSplit
from pyhealth.tasks import yaib_eicu as ya

FILES = (
    "patient.csv.gz",
    "lab.csv.gz",
    "vitalPeriodic.csv.gz",
    "vitalAperiodic.csv.gz",
    "intakeOutput.csv.gz",
    "respiratoryCharting.csv.gz",
    "nurseCharting.csv.gz",
)
SOURCE = "eadde92e7e73248ce1c70e99fa8499c61c7239d6e7b32d1b4cf4746814870e21"
SEEDS = [42, 1337, 2024]
GROUPS = ("Female", "Male")
PAIR = ("sex_auroc_gap", "worst_auc__sex")
MINIMUM, MAX_UNKNOWN = 5, 0.05
BATCH, EPOCHS = 65536, 10


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def key(stay, patient):
    return {"patient_id": patient, "stay_id": stay, "as_of": "hour-24"}


class Slice:
    def __init__(self, pid, blocks, index):
        self.patient_id = pid
        self.blocks = blocks
        self.index = index

    def get_events(self, event_type, return_df=False):
        frame = self.blocks[event_type]
        start, length = self.index[event_type].get(self.patient_id, (0, 0))
        frame = frame.slice(start, length)
        if return_df:
            return frame
        assert event_type == "patient"
        return [
            Box(
                event_type=event_type,
                attr_dict={k.split("/")[1]: v for k, v in rec.items()},
            )
            for rec in frame.iter_rows(named=True)
        ]


def read(path, name, wanted):
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        cols = {k.lower(): k for k in next(csv.reader(f))}
    raw = pl.read_csv(
        path, columns=[cols[c] for c in sorted(wanted)], infer_schema=False
    )
    return raw.rename({k: name + "/" + k.lower() for k in raw.columns})


def partition(directory):
    stay = "patientunitstayid"
    name = "patient"
    wanted = {
        "uniquepid",
        "patientunitstayid",
        "unitdischargeoffset",
        "hospitalid",
        "unitdischargestatus",
        "age",
        "gender",
        "ethnicity",
        "admissionheight",
        "admissionweight",
    }
    table = read(directory / "patient.csv.gz", name, wanted)
    owners = table.select(
        pl.col("patient/" + stay).alias("sid"), pl.col("patient/uniquepid").alias("pid")
    )
    assert owners["sid"].n_unique() == owners.height and not owners["pid"].null_count()
    blocks, index = {}, {}
    for fname in FILES:
        name = fname.split(".")[0].lower()
        if name == "patient":
            frame = table.with_columns(pl.col("patient/uniquepid").alias("pid"))
        else:
            wanted = {stay, ya._TABLE_OFFSETS[name]}
            if name == "lab":
                wanted.update(("labname", "labresult", "labmeasurenameinterface"))
            else:
                for _, _, items in ya._DYNAMIC_FEATURES.values():
                    for item in items:
                        if item.table == name:
                            wanted.update(
                                k for k in (item.value_column, item.selector) if k
                            )
            raw = read(directory / fname, name, wanted)
            frame = raw.join(
                owners,
                left_on=name + "/" + stay,
                right_on="sid",
                how="inner",
                maintain_order="left",
            )
            assert frame.height == raw.height
            del raw
        frame = frame.sort("pid", maintain_order=True)
        sizes = frame.group_by("pid", maintain_order=True).len()
        index[name] = {}
        start = 0
        for pid, size in sizes.iter_rows():
            index[name][pid] = (start, size)
            start += size
        assert start == frame.height
        blocks[name] = frame.drop("pid")
        print("verified table", name, flush=True)
    assert set(blocks) == {"patient", *ya._TABLE_OFFSETS}
    for pid in index["patient"]:
        yield Slice(pid, blocks, index)


class Population:
    def __init__(self, root, dev, cache_dir):
        assert not dev and cache_dir is None
        self.source = Path(root)
        self.rows, self.index = [], defaultdict(list)
        self.attrs, self.signal = {}, {}

    def set_task(self, task, split):
        if not self.rows:
            vocab = {("patient", "gender", g): g for g in GROUPS}
            vocab.update(
                {
                    ("patient", "ethnicity", g): g
                    for g in (
                        "Caucasian",
                        "African American",
                        "Hispanic",
                        "Asian",
                        "Native American",
                    )
                }
            )
            for person in partition(self.source):
                for sample in task(person):
                    row, _ = subgroup_events.subgroup_row(
                        person,
                        sample,
                        task.task_name,
                        available=lambda e, f: timedelta(0),
                        categories=vocab,
                    )
                    stay = row["stay_id"]
                    assert stay not in self.attrs
                    row["label"] = int(sample["mortality"])
                    self.attrs[stay] = row
                    self.index[row["patient_id"]].append(len(self.rows))
                    # Exclude static fields, the label and the boundary bin.
                    values = sample["dynamic"]["values"]
                    assert values.shape == (25, len(task.DYNAMIC_FEATURES))
                    x = float(np.isfinite(values[:24]).mean())
                    self.signal[stay] = x
                    self.rows.append(
                        {
                            "stay": stay,
                            "x": torch.tensor([x], dtype=torch.float64),
                            "y": torch.tensor([row["label"]], dtype=torch.float64),
                        }
                    )
            assert len(self.rows) < BATCH and len(set(self.signal.values())) > 1
            assert all(
                any(a[k] is not None for a in self.attrs.values())
                for k in ("age_group", "sex", "ethnicity")
            )
            assert all(a["race"] is None for a in self.attrs.values())
            print(
                "eligible stays / distinct patients",
                len(self.rows),
                len(self.index),
                flush=True,
            )
        parts = [[self.rows[i] for i in ids] for ids in split.split_indices(self.index)]
        # Independent split audit using exact rational cuts.
        people = sorted(self.index)
        n = len(people)
        np.random.default_rng(split.seed).shuffle(people)
        bounds = [0, 8 * n // 10, 9 * n // 10, n]
        for j, part in enumerate(parts):
            expected = set(people[bounds[j] : bounds[j + 1]])
            assert {self.attrs[r["stay"]]["patient_id"] for r in part} == expected
            assert len(part) == sum(len(self.index[p]) for p in expected)
            assert {self.attrs[r["stay"]]["label"] for r in part} == {0, 1}
        return parts


class DensityLogit(torch.nn.Module):
    mode = "binary"

    def __init__(self, dataset, observe):
        super().__init__()
        self.observe = observe
        self.slope = torch.nn.Parameter(torch.tensor(0.5, dtype=torch.float64))
        self.bias = torch.nn.Parameter(torch.tensor(-2.0, dtype=torch.float64))

    def forward(self, stay, x, y):
        # Same permutation for all three streams. No stay ID enters the logit.
        order = sorted(range(len(stay)), key=stay.__getitem__)
        logits = self.slope * x.reshape(-1)[order] + self.bias
        truth = y.reshape(-1)[order]
        # Evaluate each distinct logit once so equal inputs remain exact ties.
        values, inverse = torch.unique(logits.detach(), return_inverse=True)
        prob = values.sigmoid()[inverse]
        self.observe(self, [stay[i] for i in order], truth, prob, logits.detach())
        return {
            "loss": torch.nn.functional.binary_cross_entropy_with_logits(logits, truth),
            "y_true": truth,
            "y_prob": prob,
        }


def auc(points):
    pos = [p for y, p in points if y]
    neg = [p for y, p in points if not y]
    return mean((a > b) + 0.5 * (a == b) for a in pos for b in neg)


def independent(rows, probs):
    points = [(a["label"], probs[a["stay_id"]]) for a in rows]
    scores = {
        "roc_auc": auc(points),
        "accuracy": mean((p >= 0.5) == y for y, p in points),
        "loss": mean(-math.log(p if y else 1 - p) for y, p in points),
    }
    groups = defaultdict(set)
    for a in rows:
        if a["sex"]:
            groups[a["patient_id"]].add(a["sex"])
    ok = all(len(s) == 1 for s in groups.values())
    ok &= sum(a["sex"] is None for a in rows) <= MAX_UNKNOWN * len(rows)
    values = []
    for g in GROUPS:
        subset = [a for a in rows if a["sex"] == g]
        if any(
            len({a["patient_id"] for a in subset if a["label"] == y}) < MINIMUM
            for y in (0, 1)
        ):
            ok = False
        elif ok:
            values.append(auc([(a["label"], probs[a["stay_id"]]) for a in subset]))
    scores[PAIR[0]] = max(values) - min(values) if ok else None
    scores[PAIR[1]] = min(values) if ok else None
    return scores


class Demo(ModelBenchmark):
    def __init__(self, source, root, version):
        self.executed = []
        self.checks = {}
        task = {
            "task": {
                "id": "YAIBMortalityEICU",
                "target": ya.YAIBMortalityEICU,
                "dataset": {"target": Population, "root": str(source)},
            },
            "models": [
                {
                    "id": "measurement-density-logit",
                    "target": DensityLogit,
                    "version": version,
                }
            ],
            "split": {
                "target": PatientSplit,
                "params": {"ratios": (0.8, 0.1, 0.1), "seeds": SEEDS},
            },
            "training": {
                "batch_size": BATCH,
                "epochs": EPOCHS,
                "metrics": ["roc_auc", "accuracy"],
                "optimizer": {"params": {"lr": 0.05}},
            },
        }
        super().__init__({"dev": False, "paths": {"output_dir": str(root)}}, [task])

    def _train_and_test(self, task, model, seed, parts, output_dir):
        ids = [{r["stay"] for r in part} for part in parts]
        rows = [self.data.attrs[r["stay"]] for r in parts[2]]
        phases = []

        def observe(net, stays, y, p, logits):
            phase = ids.index(set(stays))
            assert net.training == (phase == 0)
            phases.append(phase)
            if phase != 2:
                return
            assert not torch.is_grad_enabled()
            traces = [key(s, self.data.attrs[s]["patient_id"]) for s in sorted(ids[2])]
            outputs = [key(s, self.data.attrs[s]["patient_id"]) for s in stays]
            self.runs.append(
                subgroup_keyed.keyed_run(
                    rows,
                    outputs,
                    y.tolist(),
                    p.tolist(),
                    expected_keys=traces,
                    seed=seed,
                    threshold=0.5,
                )
            )
            # Reconstruct probabilities independently.
            w, b = net.slope.item(), net.bias.item()
            assert w != 0.5 or b != -2
            probs = {
                s: 1 / (1 + math.exp(-w * self.data.signal[s] - b)) for s in ids[2]
            }
            assert all(
                abs(probs[s] - v) < 1e-12
                for s, v in zip(stays, p.tolist(), strict=True)
            )
            self.checks[str(seed)] = independent(rows, probs)
            # Diagnostic only, with identical weights and no second inference.
            raw = logits.sigmoid()
            ties = torch.unique(logits).numel()
            assert torch.unique(p).numel() == ties
            raw_auc = auc(list(zip(y.tolist(), raw.tolist(), strict=True)))
            print(
                "tie audit, extra distinct raw scores:",
                torch.unique(raw).numel() > ties,
                "max probability shift",
                (raw - p).abs().max().item(),
                "absolute AUC shift",
                abs(raw_auc - self.checks[str(seed)]["roc_auc"]),
            )

        configured = dict(model, params={"observe": observe})
        scores = super()._train_and_test(task, configured, seed, parts, output_dir)
        assert phases == [0, 1] * EPOCHS + [2]
        self.executed.append(seed)
        return scores

    def _evaluate_one(self, task, model, dataset, output_dir):
        self.data, self.runs = dataset, []
        try:
            # Preserve native outer save, suppress per-patient split.json.
            base = super()._evaluate_one(task, model, dataset, None)
            original = deepcopy(base)
            result = subgroup_result.with_sex_auroc_gap(
                base,
                self.runs,
                groups=GROUPS,
                min_patients_per_class=MINIMUM,
                max_unknown=MAX_UNKNOWN,
            )
            assert original == base
            assert list(result.metrics.items())[: len(base.metrics)] == list(
                base.metrics.items()
            )
            for seed, entry in base.metadata["seeds"].items():
                metrics = result.metadata["seeds"][seed]["metrics"]
                assert list(metrics.items())[:-2] == list(entry["metrics"].items())
                assert list(metrics)[-2:] == list(PAIR)
            validate(result, self.checks)
            return result
        except Exception as exc:
            import traceback

            print(
                "Audit halted",
                type(exc).__name__,
                [
                    t.lineno
                    for t in traceback.extract_tb(exc.__traceback__)
                    if t.filename == __file__
                ],
            )
            raise
        finally:
            del self.data, self.runs


def validate(result, checks):
    assert result.status == "success" and list(result.metadata) == ["seeds"]
    seeds = result.metadata["seeds"]
    assert list(seeds) == list(checks) == list(map(str, SEEDS))
    for seed, entry in seeds.items():
        assert (
            list(entry) == ["metrics"]
            and entry["metrics"].keys() == checks[seed].keys()
        )
        for metric, ref in checks[seed].items():
            got = entry["metrics"][metric]
            if got is not None and ref is not None and abs(got - ref) >= 1e-9:
                print("aggregate discrepancy", metric, abs(got - ref))
            assert got is None if ref is None else abs(got - ref) < 1e-9
    for metric in checks[str(SEEDS[0])]:
        values = [s[metric] for s in checks.values()]
        if None in values:
            assert metric not in result.metrics
        else:
            summary = result.metrics[metric]
            assert abs(summary["mean"] - mean(values)) < 1e-9
            assert abs(summary["std"] - pstdev(values)) < 1e-9
    assert set(result.metrics) <= set(checks[str(SEEDS[0])])


def main():
    parser = argparse.ArgumentParser()
    for name in ("source", "manifest", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    source = args.source.resolve()
    assert digest(args.manifest) == SOURCE
    expected = {
        name: sha
        for sha, name in (
            line.split() for line in args.manifest.read_text().splitlines()
        )
    }
    assert all(digest(source / name) == expected[name] for name in FILES)
    files = [
        ya.__file__,
        subgroup_events.__file__,
        __file__,
        subgroup_keyed.__file__,
        subgroup_result.__file__,
        subgroups.__file__,
    ]
    version = (
        "demo-2.0.1-5aa22261-"
        + hashlib.sha256((SOURCE + "".join(map(digest, files))).encode()).hexdigest()
    )
    root = args.output.resolve() / version
    root.mkdir(mode=0o700, parents=True, exist_ok=False)
    print("verified manifest SHA256", SOURCE, "version", version)
    bench = Demo(source, root, version)
    (ev,) = bench.run_configs
    result = bench.run()[ev]
    assert bench.executed == SEEDS
    validate(result, bench.checks)
    path = bench.run_output_dir(ev, root) / "result.json"
    assert [p for p in root.rglob("*") if p.is_file()] == [path]
    payload = json.loads(path.read_text())
    assert payload == {
        "version": version,
        "metrics": result.metrics,
        "metadata": result.metadata,
    }
    fresh = Demo(source, root, version)
    cached = fresh.run()[ev]
    assert cached == result and not fresh.executed
    changed = Demo(source, root, version + "-changed")
    assert changed.saved(next(iter(changed.run_configs)), root) is None
    print(
        "PASS patient disjointness, keyed predictions, pairwise AUC, loss, accuracy, "
        "population SD, native save, version hit and miss"
    )
    print(json.dumps(payload, allow_nan=False))


if __name__ == "__main__":
    import os
    import traceback

    if not __debug__:
        raise RuntimeError("Assertions required")
    logging.disable(logging.CRITICAL)
    torch.set_num_threads(1)
    try:
        with open(os.devnull, "w") as sink, redirect_stderr(sink):
            main()
    except Exception as exc:  # noqa: BLE001 - redact all data-bearing errors
        print(
            "Probe stopped",
            type(exc).__name__,
            [
                f.lineno
                for f in traceback.extract_tb(exc.__traceback__)
                if f.filename == __file__
            ],
        )
        raise SystemExit(1) from None
