"""Aggregate paired fits without emitting patient rows or weights."""

import statistics

import matrix as m

HEAD = "dfa5e53c6728bce0570c1979353c87c94869f61d"
NAMES = {"roc_auc": "auroc", "pr_auc": "auprc", "ECE": "ece", "brier": "brier"}
LABELS = {
    "los": "hourly_prefix",
    "kidney": "creatinine_regression",
    "mortality": "stay_logistic",
    "sepsis": "hourly_logistic",
    "aki": "hourly_binary",
}


def rows_for(task, data):
    """Only use paired outputs. A generated key identifies a joint report, not weights."""
    if task == "aki":
        assert len(data["fits"]) == 6
        assert all(
            data["checks"][k] is True
            for k in (
                "fit_membership",
                "patient_split",
                "frozen_pair",
                "single_class_controls",
            )
        )
        keys = {
            (v["source"], v["target"], v["seed"], v["fit_id"]) for v in data["fits"]
        }
        assert len(keys) == 6
        for row in data["rows"]:
            assert row["task"] == task and row["steps"] > 0
            assert (row["source"], row["target"], row["seed"], row["fit_id"]) in keys
            assert 0 <= row["prefix_logit_max_delta"] <= 1e-10
            assert 0 <= row["metric_max_delta"] <= 1e-10
            yield {k: row[k] for k in sorted(m.FIELDS)}
        return
    records = data["pairs" if task == "sepsis" else "runs"]
    assert len(records) == 6
    for rec in records:
        source, target, seed = rec["source"], rec["target"], rec["seed"]
        if task == "mortality":
            assert rec["state_verified"] is True
        if task in ("los", "kidney"):
            checks = rec["checks"]
            assert checks and all(v is True for v in checks.values())
        for side in m.SPLITS:
            r = rec[side]
            missing = {}
            if task == "los":
                assert r["valid_hours"] > 0
                metrics = {k: r["metrics_hours"]["hour_" + k] for k in m.REG}
            elif task == "kidney":
                metrics = {k: r[k] for k in m.REG}
            else:
                raw = r["metrics" if task == "sepsis" else "scores"]
                metrics = {NAMES[k]: v for k, v in raw.items()}
                missing = {NAMES[k]: v for k, v in r["undefined"].items()}
                if task == "sepsis":
                    assert r["valid_hours"] > 0
            yield {
                "task": task,
                "source": source,
                "target": target,
                "seed": seed,
                "split": side,
                "fit_id": f"{task}-{source}-{seed}",
                "metrics": metrics,
                "reasons": missing,
            }


def combine(inputs):
    assert set(inputs) == set(m.TASKS)
    rows = [r for t in m.TASKS for r in rows_for(t, inputs[t])]
    result = m.audit(rows)
    assert result["status"] != "REJECT" and not result["errors"]
    assert len(rows) == 60 and result["expected_comparisons"] == 96
    assert all(
        not x["blocked"]
        and all(x[k]["state"] in ("OK", "UNMEASURABLE") for k in m.SPLITS)
        for x in result["gaps"]
    )
    return result


def paired_data(report, task, source):
    metrics = {}
    support = {}
    for metric in m.TASKS[task]:
        rows = sorted(
            (
                x
                for x in report["comparisons"]
                if x["pair"][0] == task
                and x["pair"][1] == source
                and x["metric"] == metric
            ),
            key=lambda x: x["pair"][3],
        )
        support[metric] = [r["pair"][3] for r in rows]
        if len(rows) != len(m.SEEDS):
            continue  # Do not label a partial-support estimate as a full-grid mean.
        for key in (*m.SPLITS, "degradation"):
            x = [r[key] for r in rows]
            metrics[key + "_" + metric] = {
                "mean": round(statistics.fmean(x), 10),
                "std": round(statistics.pstdev(x), 10),
            }
    return metrics, support


def write_native(inputs, root, mode, version):
    """Use ModelBenchmark's writer and cache reader on fresh local aggregate inputs."""
    from pyhealth.benchmarks.model import ModelBenchmark, Result, summarize

    report = combine(inputs)
    assert mode in ("demo", "full")
    assert not root.exists()

    class TransferResults(ModelBenchmark):
        def _load_dataset(self, task, cache_dir):
            return report

        def _evaluate_one(self, task, model, dataset, output_dir):
            source, name = task["domain"], task["task"]["id"]
            metrics, support = paired_data(dataset, name, source)
            runs = []
            for seed in m.SEEDS:
                vals = {
                    key + "_" + r["metric"]: r[key]
                    for r in dataset["comparisons"]
                    if r["pair"][0] == name
                    and r["pair"][1] == source
                    and r["pair"][3] == seed
                    and len(support[r["metric"]]) == 3
                    for key in (*m.SPLITS, "degradation")
                }
                runs.append(vals)
            reference = summarize(runs)
            assert reference.keys() == metrics.keys() and all(
                abs(reference[k][v] - metrics[k][v]) <= 1.01e-10
                for k in metrics
                for v in ("mean", "std")
            )
            return Result(
                "success",
                reference,
                {
                    "seeds": list(m.SEEDS),
                    "paired_seeds": support,
                    "mode": mode,
                    "commit": HEAD,
                },
            )

    for source, target in (m.DOMAINS, m.DOMAINS[::-1]):
        folder = (
            root / "leaderboard" / "research" / "rq3" / f"{source}_to_{target}_{mode}"
        )
        tasks = [
            {
                "task": {"id": t},
                "domain": source,
                "models": [{"id": LABELS[t], "version": version}],
            }
            for t in m.TASKS
        ]
        bench = TransferResults({"paths": {"output_dir": str(folder)}}, tasks)
        runs = bench.run()
        assert len(runs) == 5
        for ev, res in runs.items():
            assert res.status == "success" and res.metrics
            assert res == bench.saved(ev, folder)
            assert res.artifact is None
    assert len(list(root.rglob("result.json"))) == 10
    return report
