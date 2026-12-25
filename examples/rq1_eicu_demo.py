# Author: Derek Jiu
# Description: Runs one or more models per RQ1 arm on the open eICU demo, as
# input for rq1_report.py.
"""Run the three arms of RQ1 on the open eICU demo.

The demo has 12 to 17 deaths per test part. That is far too few to say which arm is
better, so every main comparison says "not tested".

- foundation: a frozen Qwen3-Embedding-0.6B with a trained linear layer.
- specialized: RNN and Transformer.
- feature-engineered: what AutoImprover selects (random search).

The figure has 5 and 100% of the training patients. The protocol's 1% would be
about 10 patients here, and in one seed all of them survived.

Data: put patient, diagnosis, medication and physicalExam (``.csv.gz``) from
https://physionet.org/content/eicu-crd-demo/2.0.1/ in one folder. No account is
needed. On a laptop, expect one to two hours.

Usage:
    python examples/rq1_eicu_demo.py --root <data folder>
    python examples/rq1_report.py --results output/rq1 --output output/report

``output/rq1`` also holds checkpoints, patient ids and predictions, so share only
its ``result.json`` and ``comparisons.json`` files.
"""

import argparse
import logging
from pathlib import Path

from pyhealth.benchmarks import (
    LabelEfficiencyBenchmark,
    ModelBenchmark,
    autoimprove_model_entry,
)
from pyhealth.tasks import InHospitalMortality24hEICU

DATASET = "eicu-crd-demo-2.0.1"
VERSION = "1"  # raise it to train again
METRICS = ["roc_auc", "pr_auc", "ECE"]


def task_config(root: str, target: str, params: dict, models: list[dict]) -> dict:
    """The benchmark settings shared by every arm."""
    return {
        "task": {
            "id": "InHospitalMortality24hEICU",
            "target": target,
            "params": params,
            "dataset": {
                "target": "pyhealth.datasets.eICUDataset",
                "root": root,
                "tables": ["diagnosis", "medication", "physicalexam"],
                "num_workers": 1,
            },
        },
        "split": {
            "target": "pyhealth.datasets.PatientSplit",
            "params": {"ratios": [0.8, 0.1, 0.1], "seeds": [42, 1337, 2024]},
        },
        "training": {
            "batch_size": 32,
            "epochs": 5,
            "metrics": METRICS,
            "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 1e-3}},
            "trainer": {"monitor": "roc_auc"},
        },
        "models": models,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="folder with the demo's tables")
    parser.add_argument("--output", default="output/rq1", help="folder for the results")
    parser.add_argument("--cache", default="output/rq1_cache", help="folder for caches")
    parser.add_argument("--device", default="cpu", help="torch device")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    root, cache = str(Path(args.root).resolve()), Path(args.cache).resolve()

    def model(model_id: str, name: str, params: dict, **extra) -> dict:
        target = f"pyhealth.models.{name}"
        return {
            "id": model_id,
            "version": VERSION,
            "target": target,
            "params": params,
            **extra,
        }

    tokens = {f: [{"tokens": (64,)}] for f in ("conditions", "procedures", "drugs")}
    specialized = [
        model("rnn", "RNN_V2", {"embedding_dim": tokens, "hidden_dim": 64}),
        model("transformer", "Transformer", {"embedding_dim": 64}),
    ]
    encoder = model(
        "llm_ehr_encoder",
        "LLMEHREncoder",
        {
            "max_length": 512,
            # Half precision is very slow on most CPUs.
            "torch_dtype": "float32" if args.device == "cpu" else "float16",
            "cache_dir": str(cache / "embeddings"),
        },
        training={"epochs": 50, "optimizer": {"params": {"lr": 1e-2}}},
    )
    search = autoimprove_model_entry(
        version=VERSION,
        config={"search": {"metric": "roc_auc"}, "budget": {"rounds": 2}},
    )

    codes = ("pyhealth.tasks.InHospitalMortality24hEICU", {})
    text = (
        "pyhealth.tasks.EHRTextSerializationTask",
        {"base_task": InHospitalMortality24hEICU(), "demographics": None},
    )
    for view, task, table_models, figure_models in (
        ("codes", codes, [*specialized, search], specialized[1:]),
        ("text", text, [encoder], [encoder]),
    ):
        env = {
            "compute": {"device": args.device},
            "paths": {
                "cache_dir": str(cache / f"datasets_{view}"),
                "output_dir": str(Path(args.output) / DATASET),
            },
            "save_predictions": True,
        }
        ModelBenchmark(env, [task_config(root, *task, table_models)]).run()
        LabelEfficiencyBenchmark(
            env, [task_config(root, *task, figure_models)], fractions=[0.05, 1.0]
        ).run()


if __name__ == "__main__":
    main()
