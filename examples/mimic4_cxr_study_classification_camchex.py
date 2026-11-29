"""Compare image-only CaMCheX models on the same held-out chest X-ray studies.

This example adapts the image branch of Sloan, Simpson and Mirmehdi,
"Clinically-aligned Multi-modal Chest X-ray Classification" (ML4H 2025).
https://proceedings.mlr.press/v297/sloan26a.html

The single-view baseline uses the first retained image, which is frontal when
one is available. It sees the same image in both paired test conditions. The
multi-view models fuse image features, with or without view dropout at training
time. All models train on the same official train split. We pick a checkpoint
by loss on the official validation split. For testing, we keep only
studies with a frontal and a lateral image after applying the image cap. We
score each of those studies with all retained views and with its frontal views
alone. This measures sensitivity to removing lateral images on the paired test
cohort, not performance on naturally frontal-only studies.

Run from the PyHealth checkout with the local package installed:

    python -m examples.mimic4_cxr_study_classification_camchex --synthetic
    python -m examples.mimic4_cxr_study_classification_camchex \
        --root /path/to/prepared/mimic-cxr-jpg --cache-dir /path/to/private/cache \
        --models multi_view,multi_view_dropout --epochs 1 --image-size 128

Synthetic mode uses invented images and labels to check that the pipeline runs.
Its scores are not evidence of model performance. The authorized real data
root must be writable because the PyHealth loader creates a metadata CSV there.
Keep that file and the processed caches in private storage.
"""

import argparse
import csv
import gzip
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.nn.utils.rnn import pad_sequence

from pyhealth.datasets import MIMIC4CXRDataset, get_dataloader
from pyhealth.models import CaMCheXMultiView, CaMCheXSingleView
from pyhealth.tasks import MIMICCXRStudyClassification
from pyhealth.trainer import Trainer

SPLITS = ("train", "validate", "test")
MODELS = ("single_view", "multi_view", "multi_view_dropout")
FRONTAL, LATERAL = 1, 2
LABEL_COLUMNS = (
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
)


def write_gz_csv(path, header, rows):
    with gzip.open(path, "wt", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def make_synthetic_root(root, seed=0):
    """Write a tiny MIMIC-CXR-JPG fixture with paired and unpaired studies."""
    rng = np.random.default_rng(seed)
    view_sets = {
        "train": [("PA", "LATERAL"), ("AP",), ("PA", "LL"), ("LATERAL",), ("AP", "LL")],
        "validate": [("AP", "LL"), ("PA",)],
        "test": [
            ("PA", "LATERAL"),
            ("AP", "LL", "LATERAL"),
            ("AP",),
            ("LATERAL",),
            ("PA", "AP", "PA", "AP", "LATERAL"),
            ("PA", "LATERAL"),
        ],
    }
    meta_rows, label_rows, split_rows = [], [], []
    for split, studies in view_sets.items():
        for views in studies:
            i = len(label_rows)
            subject_id = str(10000000 + i)
            study_id = str(50000000 + i)
            folder = root / "files" / "p10" / f"p{subject_id}" / f"s{study_id}"
            folder.mkdir(parents=True)
            for j, view in enumerate(views):
                dicom_id = f"{study_id}-{j}"
                pixels = rng.integers(0, 256, (32, 32), dtype=np.uint8)
                Image.fromarray(pixels).save(folder / f"{dicom_id}.jpg")
                meta_rows.append(
                    [
                        dicom_id,
                        subject_id,
                        study_id,
                        "CHEST",
                        view,
                        32,
                        32,
                        "21500101",
                        "120000.000",
                        "",
                        "",
                        "",
                    ]
                )
                split_rows.append([dicom_id, study_id, subject_id, split])
            # Include one varying and two constant labels to exercise metric eligibility.
            other = rng.choice(["", "1.0", "0.0", "-1.0"], len(LABEL_COLUMNS) - 3)
            label_rows.append([subject_id, study_id, str(i % 2), "0.0", "1.0", *other])

    write_gz_csv(
        root / "mimic-cxr-2.0.0-metadata.csv.gz",
        [
            "dicom_id",
            "subject_id",
            "study_id",
            "PerformedProcedureStepDescription",
            "ViewPosition",
            "Rows",
            "Columns",
            "StudyDate",
            "StudyTime",
            "ProcedureCodeSequence_CodeMeaning",
            "ViewCodeSequence_CodeMeaning",
            "PatientOrientationCodeSequence_CodeMeaning",
        ],
        meta_rows,
    )
    write_gz_csv(
        root / "mimic-cxr-2.0.0-chexpert.csv.gz",
        ["subject_id", "study_id", *LABEL_COLUMNS],
        label_rows,
    )
    write_gz_csv(
        root / "mimic-cxr-2.0.0-split.csv.gz",
        ["dicom_id", "study_id", "subject_id", "split"],
        split_rows,
    )


def sample_id(value):
    if value is None or not str(value).strip():
        raise ValueError("A sample is missing its study or patient ID.")
    return str(value)


def select_splits(samples, max_train=None):
    """Check the study and patient assignment before applying training limits."""
    indices = {split: [] for split in SPLITS}
    patients = {split: set() for split in SPLITS}
    study_ids, patient_splits, train_patients = set(), {}, set()
    paired_indices, paired_studies = [], {}
    unknown_count = 0

    for i, sample in enumerate(samples):
        study = sample_id(sample["study_id"])
        patient = sample_id(sample["patient_id"])
        if study in study_ids:
            raise ValueError("A study ID appears more than once in the task samples.")
        study_ids.add(study)
        split = sample["split"]
        if split not in indices:
            unknown_count += 1
            continue
        if patient_splits.setdefault(patient, split) != split:
            raise ValueError("A patient appears in more than one official split.")
        patients[split].add(patient)
        indices[split].append(i)
        if split == "train" and (max_train is None or len(indices[split]) <= max_train):
            train_patients.add(patient)
        if split == "test":
            views = sample["views"].tolist()
            if FRONTAL in views and LATERAL in views:
                paired_indices.append(i)
                paired_studies[study] = patient

    counts = {
        split: {"studies": len(indices[split]), "patients": len(patients[split])}
        for split in SPLITS
    }
    if max_train is not None:
        indices["train"] = indices["train"][:max_train]
    counts["train_used"] = {
        "studies": len(indices["train"]),
        "patients": len(train_patients),
    }
    counts["test_paired"] = {
        "studies": len(paired_indices),
        "patients": len(set(paired_studies.values())),
    }
    counts["unknown_split"] = {"studies": unknown_count}
    indices["test"] = paired_indices
    return indices, paired_studies, counts


def frontal_only_batch(batch):
    """Remove lateral images and keep each study's labels, IDs and frontal order."""
    image_rows, view_rows = [], []
    for (pixels, times, tag), codes in zip(
        batch["images"], batch["views"], strict=True
    ):
        n_images = len(pixels)
        retained = codes[:n_images]
        keep = retained == FRONTAL
        if (
            len(times) != n_images
            or len(retained) != n_images
            or not bool(keep.any())
            or not bool((retained == LATERAL).any())
            or not bool(((retained == FRONTAL) | (retained == LATERAL)).all())
            or bool((codes[n_images:] != 0).any())
        ):
            raise ValueError(
                "A paired test batch must align retained images and view codes."
            )
        image_rows.append((pixels[keep], times[keep], tag))
        view_rows.append(retained[keep])
    return {
        **batch,
        "images": image_rows,
        "views": pad_sequence(view_rows, batch_first=True),
    }


def paired_metrics(y_true, prob_all, prob_frontal):
    """Average AP and AUROC over the same nonconstant labels for both conditions."""
    if (
        y_true.ndim != 2
        or y_true.shape != prob_all.shape
        or y_true.shape != prob_frontal.shape
    ):
        raise ValueError("Expected aligned study-by-label matrices for paired scoring.")
    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Paired scoring requires binary labels.")
    if not np.isfinite(prob_all).all() or not np.isfinite(prob_frontal).all():
        raise ValueError(
            "A model returned nonfinite predictions on the paired test set."
        )
    positive_counts = y_true.sum(axis=0)
    eligible = (positive_counts > 0) & (positive_counts < len(y_true))
    n_eligible = int(eligible.sum())

    def score(probs):
        if not n_eligible:
            return {"map": None, "auroc": None}
        return {
            "map": float(
                average_precision_score(
                    y_true[:, eligible], probs[:, eligible], average="macro"
                )
            ),
            "auroc": float(
                roc_auc_score(y_true[:, eligible], probs[:, eligible], average="macro")
            ),
        }

    all_scores, frontal_scores = score(prob_all), score(prob_frontal)
    return {
        "all": all_scores,
        "frontal": frontal_scores,
        "frontal_minus_all": {
            name: frontal_scores[name] - value if value is not None else None
            for name, value in all_scores.items()
        },
        "eligible_labels": n_eligible,
        "total_labels": y_true.shape[1],
    }


@torch.inference_mode()
def evaluate_paired(model, loader, paired_studies):
    """Run both conditions on the same batch and discard study-level results."""
    model.eval()
    seen = set()
    targets, all_probs, frontal_probs = [], [], []
    for batch in loader:
        for study, patient in zip(batch["study_id"], batch["patient_id"], strict=True):
            study, patient = sample_id(study), sample_id(patient)
            if study in seen or paired_studies.get(study) != patient:
                raise ValueError(
                    "The test loader did not match the paired study and patient IDs."
                )
            seen.add(study)
        frontal_batch = frontal_only_batch(batch)
        expected = batch["labels"].cpu()
        out_all = model(**batch)
        out_frontal = model(**frontal_batch)
        if not all(
            torch.equal(out["y_true"].cpu(), expected) for out in (out_all, out_frontal)
        ):
            raise ValueError("The model targets did not match the paired test labels.")
        targets.append(expected.numpy())
        all_probs.append(out_all["y_prob"].cpu().numpy())
        frontal_probs.append(out_frontal["y_prob"].cpu().numpy())
    if seen != paired_studies.keys():
        raise ValueError("The test loader did not cover the full paired study set.")
    return paired_metrics(
        np.concatenate(targets),
        np.concatenate(all_probs),
        np.concatenate(frontal_probs),
    )


def build_model(name, train, args):
    backbone_args = {"backbone": args.backbone, "pretrained": args.pretrained}
    if name == "single_view":
        return CaMCheXSingleView(train, **backbone_args)
    return CaMCheXMultiView(
        train,
        **backbone_args,
        embed_dim=args.embed_dim,
        num_heads=args.num_heads,
        num_layers=args.num_layers,
        dropout=args.dropout,
        view_dropout=args.view_dropout if name == "multi_view_dropout" else 0.0,
    )


def dataset_name(root, synthetic):
    """Names the data a run used, so results from different data never mix.

    ``convert_iu_xray.py`` writes ``dataset_source.json`` into its output;
    any other real root is taken to be MIMIC-CXR-JPG.
    """
    if synthetic:
        return "synthetic"
    marker = Path(root) / "dataset_source.json"
    if marker.exists():
        with marker.open(encoding="utf-8") as handle:
            return json.load(handle)["dataset"]
    return "mimic-cxr-jpg"


def run_experiment(args, root, cache_dir):
    dataset = MIMIC4CXRDataset(
        root=str(root.resolve()),
        tables=["metadata", "chexpert", "split"],
        cache_dir=cache_dir,
        config_path=args.config_path,
        num_workers=args.num_workers,
    )
    # Image mode, resize, label vocabulary and label weights are fixed by the task.
    task = MIMICCXRStudyClassification(
        image_size=args.image_size,
        max_images=args.max_images,
        uncertain_as_positive=args.uncertain_as_positive,
    )
    with dataset.set_task(task) as samples:
        indices, paired_studies, counts = select_splits(samples, args.max_train)
        for split, count in counts.items():
            print(f"{split}: " + ", ".join(f"{n} {kind}" for kind, n in count.items()))
        if not all(indices[split] for split in SPLITS):
            raise ValueError(
                "Need nonempty train and validation splits and at least one paired test study."
            )
        train, val, test = (samples.subset(indices[split]) for split in SPLITS)

        def loader(part, shuffle=False):
            return get_dataloader(
                part,
                batch_size=args.batch_size,
                shuffle=shuffle,
                seed=args.seed,
                num_workers=args.loader_workers,
            )

        val_loader, test_loader = loader(val), loader(test)
        results, single_encoder = [], None
        for name in args.models:
            random.seed(args.seed)
            np.random.seed(args.seed)
            torch.manual_seed(args.seed)
            model = build_model(name, train, args)
            if args.two_stage and name != "single_view":
                model.frontal_encoder.load_state_dict(single_encoder)
                model.lateral_encoder.load_state_dict(single_encoder)
            train_loader = loader(train, shuffle=True)
            steps = len(train_loader)
            if args.steps_per_epoch is not None:
                steps = min(steps, args.steps_per_epoch)
            print(
                f"Training {name}: {args.epochs} epochs, {steps} steps per epoch",
                flush=True,
            )
            # metrics=[] avoids the default sample AP and undefined validation AUCs.
            # The 2.1 Trainer restores the best loss checkpoint from memory.
            trainer = Trainer(
                model=model, metrics=[], device=args.device, enable_logging=False
            )
            trainer.train(
                train_dataloader=train_loader,
                val_dataloader=val_loader,
                epochs=args.epochs,
                steps_per_epoch=steps,
                optimizer_params={"lr": args.lr},
                weight_decay=args.weight_decay,
                monitor="loss",
                monitor_criterion="min",
            )
            if args.two_stage and name == "single_view":
                single_encoder = {
                    key: value.detach().to("cpu", copy=True)
                    for key, value in model.encoder.state_dict().items()
                }
            results.append(
                {"model": name, **evaluate_paired(model, test_loader, paired_studies)}
            )
            del trainer, model, train_loader

    shifts = {row["model"]: row["frontal_minus_all"] for row in results}
    comparison = None
    if {"multi_view", "multi_view_dropout"} <= shifts.keys():
        comparison = {
            metric: shifts["multi_view_dropout"][metric] - shifts["multi_view"][metric]
            if shifts["multi_view"][metric] is not None
            else None
            for metric in ("map", "auroc")
        }
    return {
        "settings": {
            "synthetic": args.synthetic,
            "dataset": dataset_name(root, args.synthetic),
            "seed": args.seed,
            "device": args.device,
            "backbone": args.backbone,
            "pretrained": args.pretrained,
            "epochs": args.epochs,
            "steps_per_epoch": steps,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "image_size": args.image_size,
            "max_images": args.max_images,
            "view_dropout": args.view_dropout,
            "embed_dim": args.embed_dim,
            "num_heads": args.num_heads,
            "num_layers": args.num_layers,
            "dropout": args.dropout,
            "uncertain_as_positive": args.uncertain_as_positive,
            "two_stage": args.two_stage,
            "checkpoint_monitor": "validation_loss",
        },
        "counts": counts,
        "results": results,
        "dropout_minus_no_dropout_lateral_removal_shift": comparison,
    }


def print_results(results, comparison):
    def fmt(value):
        return "N/A" if value is None else f"{value:.3f}"

    print("\nPaired test scores (macro AP and AUROC over labels with both classes)")
    print(
        f"{'model':<20} {'mAP(all)':>9} {'AUROC(all)':>10} {'mAP(front)':>10} "
        f"{'AUROC(front)':>12} {'delta mAP':>10} {'delta AUC':>10} {'labels':>7}"
    )
    for row in results:
        scores = [
            fmt(row[mode][metric])
            for mode in ("all", "frontal", "frontal_minus_all")
            for metric in ("map", "auroc")
        ]
        labels = f"{row['eligible_labels']}/{row['total_labels']}"
        print(
            f"{row['model']:<20} {scores[0]:>9} {scores[1]:>10} {scores[2]:>10} "
            f"{scores[3]:>12} {scores[4]:>10} {scores[5]:>10} {labels:>7}"
        )
    print("Delta is frontal minus all views. N/A means no label had both classes.")
    if comparison is not None:
        print(
            "Difference in delta (view dropout minus no view dropout): "
            f"mAP {fmt(comparison['map'])}, AUROC {fmt(comparison['auroc'])}"
        )


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--root", type=Path, help="Local authorized MIMIC-CXR-JPG folder."
    )
    source.add_argument(
        "--synthetic", action="store_true", help="Run a small CPU smoke test."
    )
    parser.add_argument(
        "--cache-dir", "--cache_dir", type=Path, help="Private cache for real data."
    )
    parser.add_argument(
        "--config-path", "--config_path", type=Path, help="Optional CXR dataset YAML."
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        help="Write only settings, counts and aggregate scores.",
    )
    parser.add_argument(
        "--models",
        default=",".join(MODELS),
        help=f"Comma-separated models: {', '.join(MODELS)}.",
    )
    parser.add_argument(
        "--backbone", choices=("convnext_tiny", "convnext_small", "tiny_cnn")
    )
    parser.add_argument(
        "--pretrained", action="store_true", help="Use ImageNet weights for ConvNeXt."
    )
    parser.add_argument("--image-size", "--image_size", type=int)
    parser.add_argument(
        "--max-images",
        "--max_images",
        type=int,
        default=4,
        help="Retained views per study.",
    )
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", "--batch_size", type=int)
    parser.add_argument(
        "--max-train",
        "--max_train",
        type=int,
        help="Limit training studies after preprocessing.",
    )
    parser.add_argument(
        "--steps-per-epoch", type=int, help="Cap optimizer steps on every model."
    )
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--embed-dim", type=int)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--num-layers", type=int)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--view-dropout", type=float, default=0.3)
    parser.add_argument(
        "--uncertain-as-positive",
        action="store_true",
        help="Count uncertain CheXpert labels as positive.",
    )
    parser.add_argument("--device", help="Torch device, for example cpu or cuda:0.")
    parser.add_argument(
        "--num-workers", type=int, default=1, help="Workers for dataset preprocessing."
    )
    parser.add_argument(
        "--loader-workers", type=int, default=0, help="Workers for batch loading."
    )
    parser.add_argument(
        "--torch-threads",
        type=int,
        help="Torch CPU threads. Synthetic mode defaults to one.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--two-stage",
        "--two_stage",
        action="store_true",
        help="Warm-start both multi-view encoders from single_view trained first. This adds pretraining to both arms.",
    )
    args = parser.parse_args(argv)

    synthetic = args.synthetic
    defaults = {
        "backbone": "tiny_cnn" if synthetic else "convnext_tiny",
        "image_size": 32 if synthetic else 224,
        "epochs": 1 if synthetic else 5,
        "batch_size": 4 if synthetic else 16,
        "embed_dim": 32 if synthetic else 256,
        "num_layers": 1 if synthetic else 2,
        "torch_threads": 1 if synthetic else None,
        "device": "cpu" if synthetic or not torch.cuda.is_available() else "cuda",
    }
    for name, value in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, value)
    args.models = tuple(name.strip() for name in args.models.split(","))
    if any(name not in MODELS for name in args.models) or len(set(args.models)) != len(
        args.models
    ):
        parser.error(
            "--models must contain distinct model names from " + ", ".join(MODELS)
        )
    if args.two_stage and (args.models[0] != "single_view" or len(args.models) < 2):
        parser.error(
            "--two-stage needs single_view first and at least one multi-view model."
        )
    if args.synthetic and args.cache_dir is not None:
        parser.error("--synthetic uses a temporary cache and cannot take --cache-dir.")
    if not args.synthetic and args.cache_dir is None:
        parser.error("--root requires --cache-dir pointing to private storage.")

    for name in (
        "image_size",
        "epochs",
        "batch_size",
        "max_train",
        "steps_per_epoch",
        "embed_dim",
        "num_heads",
        "num_layers",
        "num_workers",
        "torch_threads",
    ):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be positive.")
    if args.loader_workers < 0 or not 0 <= args.seed < 2**32:
        parser.error(
            "--loader-workers must be nonnegative and --seed must be in [0, 2**32)."
        )
    if args.max_images < 2:
        parser.error("--max-images must be at least 2 for paired testing.")
    if args.backbone.startswith("convnext") and args.image_size < 32:
        parser.error("ConvNeXt requires --image-size of at least 32.")
    if args.backbone == "tiny_cnn" and args.pretrained:
        parser.error("tiny_cnn has no pretrained weights.")
    if args.embed_dim % args.num_heads:
        parser.error("--embed-dim must be divisible by --num-heads.")
    if not 0 <= args.dropout < 1 or not 0 < args.view_dropout < 1:
        parser.error(
            "--dropout must be in [0, 1) and --view-dropout must be in (0, 1)."
        )
    if (
        not math.isfinite(args.lr)
        or args.lr <= 0
        or not math.isfinite(args.weight_decay)
        or args.weight_decay < 0
    ):
        parser.error(
            "--lr must be positive and --weight-decay must be nonnegative and finite."
        )
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.torch_threads is not None:
        torch.set_num_threads(args.torch_threads)
    if args.synthetic:
        print("Synthetic smoke test. These scores do not measure clinical performance.")
        with tempfile.TemporaryDirectory(prefix="camchex-") as tmp:
            root = Path(tmp) / "cxr"
            make_synthetic_root(root, seed=args.seed)
            result = run_experiment(args, root, Path(tmp) / "cache")
    else:
        result = run_experiment(args, args.root, args.cache_dir)
    print_results(
        result["results"], result["dropout_minus_no_dropout_lateral_removal_shift"]
    )
    if args.output_json is not None:
        with args.output_json.open("w", encoding="utf-8") as handle:
            json.dump(result, handle, indent=2, allow_nan=False)
            handle.write("\n")


if __name__ == "__main__":
    main()
