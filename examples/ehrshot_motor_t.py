"""Linear probe (or fine-tune) MOTOR-T-base on an EHRSHOT task.

MOTOR (Steinberg et al., "MOTOR: A Time-To-Event Foundation Model For
Structured Medical Records", ICLR 2024; https://arxiv.org/abs/2301.03150) is
a time-to-event EHR foundation model pretrained with a piecewise-exponential
survival objective. :class:`~pyhealth.models.MOTOR` reimplements its femr 0.2
architecture (both flat and hierarchical vocabularies plus the piecewise-
exponential survival head) in plain PyTorch on
:class:`~pyhealth.models.EHRFoundationModelBase`.

Access (both are gated for real EHRSHOT runs):

- EHRSHOT: request access on Redivis (https://redivis.com/datasets/53gc-8rhx41kgt)
  under the EHRSHOT data-use agreement and download ``EHRSHOT_ASSETS``.
- Model: request access on https://huggingface.co/StanfordShahLab/motor-t-base
  (CC-BY-NC-4.0, CITI certificate required), then run ``huggingface-cli login``.
- Ontology (required for the published hierarchical ``motor-t-base`` checkpoint):
  pass either a plain JSON parent mapping ``{code: [parent_codes, ...]}``
  exported from Athena/OMOP (no ``femr`` dependency) or a pickled ``femr``
  ``Ontology`` built from Athena/EHRSHOT assets (unpickling a ``femr`` object
  requires ``femr`` to be installed).

Usage (real EHRSHOT)::

    python examples/ehrshot_motor_t.py \\
        --root /path/to/EHRSHOT_ASSETS \\
        --ontology /path/to/ontology.json \\
        --task guo_icu --mode frozen

Usage (offline synthetic demo, no gated downloads)::

    python examples/ehrshot_motor_t.py --demo --mode frozen
"""

from __future__ import annotations

import argparse
import json
import pickle
from datetime import datetime, timedelta
from pathlib import Path

import torch

from pyhealth.datasets import EHRShotDataset, create_sample_dataset, get_dataloader
from pyhealth.models import MOTOR, MOTORConfig, MOTORTaskConfig
from pyhealth.tasks import BenchmarkEHRShot, EHRFoundationModelTask
from pyhealth.trainer import Trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default=None, help="EHRSHOT_ASSETS folder")
    parser.add_argument("--demo", action="store_true",
                        help="Run on synthetic timelines with a tiny random MOTOR")
    parser.add_argument("--task", default="guo_icu",
                        help="An EHRSHOT task, e.g. guo_icu or new_hypertension")
    parser.add_argument("--model", default="StanfordShahLab/motor-t-base")
    parser.add_argument(
        "--ontology",
        default=None,
        help=(
            "Ontology for hierarchical MOTOR models such as "
            "StanfordShahLab/motor-t-base: path to either a JSON parent "
            "mapping ({code: [parent_codes, ...]}, no femr required) or a "
            "pickled femr Ontology (requires femr installed to unpickle)"
        ),
    )
    parser.add_argument("--mode", choices=("frozen", "finetune"), default="frozen")
    parser.add_argument("--max-length", type=int, default=1024,
                        help="Tokens per timeline")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=None,
                        help="Default 1e-3 frozen, 1e-5 finetune")
    parser.add_argument("--cache-dir", default=None, help="Dataset cache folder")
    parser.add_argument("--embedding-cache", default=None,
                        help="Folder for cached frozen embeddings")
    return parser.parse_args()


def _run_demo(args: argparse.Namespace) -> None:
    torch.manual_seed(42)
    t0 = datetime(2020, 1, 1, 8, 0)
    samples = []
    for i in range(40):
        label = i % 2
        code = "ICD10CM/I50.9" if label else "ICD10CM/Z00.0"
        val = "6.5" if label else "2.0"
        samples.append(
            {
                "patient_id": f"p{i}",
                "split": "train" if i < 24 else "val" if i < 32 else "test",
                "birth_datetime": t0 - timedelta(days=365 * (40 + i % 30)),
                "events": [
                    (t0, "SNOMED/3950001", None, None),
                    (t0 + timedelta(days=1), code, None, None),
                    (t0 + timedelta(days=2), "LOINC/2236-8", val, "mg/dL"),
                ],
                "label": label,
            }
        )
    dataset = create_sample_dataset(
        samples,
        input_schema={"events": "raw", "birth_datetime": "raw"},
        output_schema={"label": "binary"},
        dataset_name="synthetic_motor_demo",
    )
    dictionary = {
        "is_hierarchical": True,
        "age_stats": {"mean": 1.5e9, "std": 5.0e8},
        "vocab": [
            {"type": "code", "code_string": "SNOMED/3950001"},
            {"type": "code", "code_string": "ICD10CM/I50"},
            {"type": "code", "code_string": "ICD10CM/I50.9"},
            {"type": "code", "code_string": "ICD10CM/Z00.0"},
            {"type": "code", "code_string": "LOINC/2236-8"},
            {"type": "numeric", "val_start": float("-inf"), "val_end": 4.0},
            {"type": "numeric", "val_start": 4.0, "val_end": float("inf")},
            {"type": "text", "text_string": "mg/dl"},
        ],
    }
    ontology = {"ICD10CM/I50.9": ["ICD10CM/I50"]}
    config = MOTORConfig(
        vocab_size=8,
        is_hierarchical=True,
        hidden_size=16,
        intermediate_size=32,
        n_heads=2,
        n_layers=2,
        attention_width=8,
    )
    task_config = MOTORTaskConfig(
        pretraining_task_info=[("ICD10CM/I50.9", 1e-7), ("ICD10CM/Z00.0", 2e-7)],
        time_bins=[0.0, 86400.0, 30 * 86400.0, float("inf")],
        final_layer_size=8,
    )
    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, sample in enumerate(dataset):
        splits[sample["split"]].append(index)
    loaders = {
        name: get_dataloader(
            dataset.subset(indices),
            batch_size=args.batch_size,
            shuffle=name == "train",
        )
        for name, indices in splits.items()
    }
    model = MOTOR(
        dataset,
        mode=args.mode,
        max_length=min(args.max_length, 32),
        config=config,
        task_config=task_config,
        dictionary=dictionary,
        ontology=ontology,
        random_init=True,
        load_survival_head=True,
    )
    lr = args.lr or (1e-2 if args.mode == "frozen" else 1e-3)
    trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"], enable_logging=False)
    trainer.train(
        train_dataloader=loaders["train"],
        val_dataloader=loaders["val"],
        epochs=min(args.epochs, 5),
        optimizer_params={"lr": lr},
        monitor="roc_auc",
    )
    print("vocabulary coverage:", model.coverage_report())
    for name in ("val", "test"):
        print(name, trainer.evaluate(loaders[name]))
    surv = model.predict_survival(
        events=[samples[0]["events"]],
        births=[samples[0]["birth_datetime"]],
        horizons=[86400.0, 30 * 86400.0],
    )
    print("survival_prob shape:", tuple(surv["survival_prob"].shape))


def _load_ontology(path: str):
    """Load an ontology from JSON parent mapping or a pickled femr Ontology."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            return json.load(f)
    try:
        with p.open("rb") as f:
            return pickle.load(f)
    except ModuleNotFoundError as exc:
        raise SystemExit(
            f"Failed to unpickle {p} ({exc}). Install femr to load a pickled "
            "femr Ontology, or pass a plain JSON {code: [parent_codes]} mapping."
        ) from exc


def main() -> None:
    args = parse_args()
    if args.demo:
        _run_demo(args)
        return
    if not args.root:
        raise SystemExit("pass --root /path/to/EHRSHOT_ASSETS or --demo")

    ontology = _load_ontology(args.ontology) if args.ontology else None

    dataset = EHRShotDataset(
        root=args.root,
        tables=["ehrshot", "splits", args.task],
        cache_dir=args.cache_dir,
    )
    task = EHRFoundationModelTask(BenchmarkEHRShot(task=args.task))
    samples = dataset.set_task(task)

    splits: dict[str, list[int]] = {"train": [], "val": [], "test": []}
    for index, sample in enumerate(samples):
        splits.setdefault(sample["split"], []).append(index)
    loaders = {
        name: get_dataloader(
            samples.subset(indices),
            batch_size=args.batch_size,
            shuffle=name == "train",
        )
        for name, indices in splits.items()
        if indices
    }

    model = MOTOR(
        samples,
        model_name=args.model,
        mode=args.mode,
        max_length=args.max_length,
        ontology=ontology,
        cache_dir=args.embedding_cache,
    )
    metrics = (
        ["roc_auc", "pr_auc"]
        if model.mode == "binary"
        else ["accuracy", "f1_macro"]
        if model.mode == "multiclass"
        else ["roc_auc_macro", "pr_auc_macro"]
    )
    lr = args.lr or (1e-3 if args.mode == "frozen" else 1e-5)
    trainer = Trainer(model=model, metrics=metrics)
    trainer.train(
        train_dataloader=loaders["train"],
        val_dataloader=loaders.get("val"),
        epochs=args.epochs,
        optimizer_params={"lr": lr},
        monitor=metrics[0],
    )
    print("vocabulary coverage:", model.coverage_report())
    for name in ("val", "test"):
        if name in loaders:
            print(name, trainer.evaluate(loaders[name]))


if __name__ == "__main__":
    main()
