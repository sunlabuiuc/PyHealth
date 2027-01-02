"""Chest X-ray report generation on MIMIC-CXR: Show-and-Tell vs. simple baselines.

Authors: Caroline Stoklosinski (cstokl3), Sarah Downden (sdowden2)

Reproduces Boag et al., "Baselines for Chest X-Ray Report Generation"
(ML4H @ NeurIPS 2019, PMLR 116:126-140, 2020,
https://proceedings.mlr.press/v116/boag20a.html), end to end in PyHealth:

    MIMICCXRReportDataset -> CXRReportGeneration (shared DenseNet-121 features)
    -> PatientSplit (70/10/20 by patient)
    -> RandomReportRetrieval, NearestNeighborReportRetrieval,
       ConditionalNGramReportGenerator (n = 1, 2, 3), ShowTell (greedy, beam)
    -> BLEU-1..4, CIDEr-D, clinical efficacy over the 14 CheXpert labels.

Paper claims checked (relative order, not absolute values):
    H1  The neural model has the best BLEU/CIDEr, but 1-NN has the best
        clinical F1 (paper: 0.258 for 1-NN vs. 0.186 for CNN-RNN beam).
    H2  Random retrieval beats the 3-gram model on BLEU-1 (0.265 vs. 0.206)
        but loses on clinical F1 (0.148 vs. 0.185).

Ablations and extensions (not in the paper):
    A1  k-NN consensus report: of the k nearest training images, return the
        report closest to the centroid of their TF-IDF report vectors.
    A2  Neighbors used by the conditional 3-gram model.
    A3  Beam width and length bonus of the Show-and-Tell decoder.
    A4  Encoder swap: the same decoders on features from other image encoders
        (``--extra-features``), to see whether the features are the bottleneck.
    A5  Uncertainty: patient-level paired bootstrap 95% intervals for the F1
        gaps behind H1 and H2, and several seeds for the sampling baselines.

Usage:
    # Synthetic data (default): a fabricated MIMIC-CXR folder, ~1 min on CPU.
    python examples/mimic_cxr_report_generation_show_tell.py

    # Real data: MIMIC-CXR-JPG root with the unzipped reports, and features
    # from a DenseNet-121 (see the PR for the extraction script).
    python examples/mimic_cxr_report_generation_show_tell.py \\
        --root /data/mimic-cxr --features features_nih.npz \\
        --extra-features chexpert=features_chex.npz imagenet=features_in.npz \\
        --epochs 64 --device cuda --output results.json

Setup (real-data run):
    MIMIC-CXR-JPG 2.1.0 images with MIMIC-CXR 2.1.0 reports. AP views, one
    image per study, studies whose report has a Findings section. Of the
    ~74k eligible studies, a seeded random subset of whole patients was
    downloaded: 20,004 studies from 7,800 patients, split by patient into
    13,922 / 2,041 / 4,041 studies (test: 1,561 patients). Frozen 1024-d
    mean-pooled DenseNet-121 features (torchxrayvision
    ``densenet121-res224-nih``), shared by every system. ShowTell:
    embedding 256, hidden 512, dropout 0.2, Adam 1e-3 halved every 16
    epochs, 64 epochs with scheduled sampling, best epoch by validation
    loss. One NVIDIA A10, 1 h 43 min including feature extraction.

Results (test set; sampling baselines are the mean of 3 seeds):

    ======================  ======  ======  =======  =====
    System                  BLEU-1  BLEU-4  CIDEr-D  CE-F1
    ======================  ======  ======  =======  =====
    Random retrieval        0.313   0.049   0.039    0.160
    1-NN retrieval          0.332   0.060   0.058    0.211
    1-gram (100 neighbors)  0.245   0.001   0.015    0.164
    2-gram (100 neighbors)  0.257   0.034   0.021    0.173
    3-gram (100 neighbors)  0.267   0.046   0.028    0.180
    ShowTell, greedy        0.284   0.070   0.089    0.127
    ShowTell, beam 4        0.327   0.085   0.087    0.093
    ======================  ======  ======  =======  =====

    H1 reproduced: ShowTell has the best BLEU-4 and CIDEr-D, 1-NN the best
    clinical F1 (1-NN minus beam: +0.118, 95% CI [0.107, 0.128]).
    H2 reproduced: random beats 3-gram on BLEU-1 (0.313 vs. 0.267) and
    loses on clinical F1 (3-gram minus random: +0.025, CI [0.014, 0.035]).
    Not reproduced: the paper's CNN-RNN matched the 3-gram model on
    clinical F1; here the 3-gram model beats beam search by +0.091,
    CI [0.080, 0.100].

    A1  Consensus of k neighbors, k = 1/5/10/25/50: CE-F1 0.211 / 0.223 /
        0.230 / 0.234 / 0.245 and CIDEr-D 0.058 -> 0.095. At k = 50 it has
        the best clinical F1 of any system.
    A2  3-gram neighbors 10/25/100/400: CE-F1 0.175 / 0.179 / 0.184 /
        0.176, inside the seed-to-seed spread (0.173-0.184).
    A3  Clinical F1 falls with beam width (greedy 0.127, beam 2 0.098,
        beam 4 0.073, beam 8 0.044) while CIDEr-D rises to 0.112 at beam 4.
        A length bonus of 0.5 gives the best BLEU (beam 4: BLEU-1 0.327);
        bonuses of 1 and 2 drop CIDEr-D to ~0.01.
    A4  CE-F1 for 1-NN / 3-gram / ShowTell greedy: NIH 0.211 / 0.184 /
        0.127, CheXpert 0.222 / 0.185 / 0.142, ImageNet 0.201 / 0.170 /
        0.074. CheXpert features help every decoder; ImageNet hurts all.

Clinical labels come from :class:`~pyhealth.metrics.CheXpertKeywordLabeler`,
a dependency-free approximation of the CheXpert labeler the paper used, so
absolute clinical scores are not comparable with the paper's; the relative
order of systems is what the hypotheses are about.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import json
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from pyhealth.datasets import MIMICCXRReportDataset, PatientSplit, get_dataloader
from pyhealth.metrics import (
    CheXpertKeywordLabeler,
    bleu_scores,
    cider_d,
    clinical_efficacy,
)
from pyhealth.metrics.report_generation import binarize_labels
from pyhealth.models import (
    ConditionalNGramReportGenerator,
    NearestNeighborReportRetrieval,
    RandomReportRetrieval,
    ShowTell,
)
from pyhealth.tasks import CXRReportGeneration

# --------------------------------------------------------------------------
# Synthetic MIMIC-CXR folder (used when --root is not given)
# --------------------------------------------------------------------------

_CONDITIONS = {
    "normal": [
        "The lungs are clear.",
        "Heart size is normal.",
        "No pleural effusion or pneumothorax.",
    ],
    "effusion": [
        "There is a {size} {side} pleural effusion.",
        "Heart size is normal.",
        "No pneumothorax.",
    ],
    "cardiomegaly": [
        "The heart is {degree} enlarged.",
        "The lungs are clear.",
        "No pleural effusion.",
    ],
    "edema": [
        "There is {degree} pulmonary edema.",
        "Small bilateral pleural effusions.",
        "The heart is mildly enlarged.",
    ],
    "pneumothorax": [
        "There is a {size} {side} apical pneumothorax.",
        "No pleural effusion.",
    ],
    "devices": [
        "Endotracheal tube terminates above the carina.",
        "Enteric tube courses into the stomach.",
        "No focal consolidation.",
    ],
}
_FILL = {
    "size": ["small", "moderate", "large"],
    "side": ["left", "right"],
    "degree": ["mildly", "moderately", "severely"],
}


def make_synthetic_mimic(root: Path, n_patients: int = 60, seed: int = 0) -> Path:
    """Writes a fake MIMIC-CXR-JPG folder with reports, JPGs and features.

    Each study gets one condition; its report is built from templates and its
    16-d "image features" are the condition's direction plus noise, so image
    similarity carries information about the report, as in real data.

    Args:
        root: Empty directory to fill.
        n_patients: Number of fake patients (1-3 AP studies each).
        seed: Random seed.

    Returns:
        Path of the features ``.npz``.
    """
    rng = np.random.default_rng(seed)
    names = list(_CONDITIONS)
    directions = rng.normal(size=(len(names), 16)) * 3
    lines = ["dicom_id,subject_id,study_id,ViewPosition,StudyDate,StudyTime"]
    ids, features = [], []
    for p in range(n_patients):
        subject = f"1{p:07d}"
        for s in range(int(rng.integers(1, 4))):
            study, dicom = f"5{p:05d}{s:02d}", f"d{p}x{s}"
            condition = int(rng.integers(len(names)))
            sentences = [
                t.format(**{k: rng.choice(v) for k, v in _FILL.items()})
                for t in _CONDITIONS[names[condition]]
            ]
            folder = root / "files" / f"p{subject[:2]}" / f"p{subject}"
            folder.mkdir(parents=True, exist_ok=True)
            (folder / f"s{study}.txt").write_text(
                " FINAL REPORT\n FINDINGS:\n "
                + " ".join(sentences)
                + "\n\n IMPRESSION: See above.\n"
            )
            (folder / f"s{study}").mkdir(exist_ok=True)
            Image.new("L", (8, 8)).save(folder / f"s{study}" / f"{dicom}.jpg")
            lines.append(f"{dicom},{subject},{study},AP,2150{s + 1:02d}01,120000")
            ids.append(dicom)
            features.append(directions[condition] + rng.normal(size=16))
    with gzip.open(root / "mimic-cxr-2.0.0-metadata.csv.gz", "wt") as f:
        f.write("\n".join(lines) + "\n")
    path = root / "features.npz"
    np.savez(path, dicom_ids=np.array(ids), features=np.array(features, np.float32))
    return path


# --------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------


def load_splits(
    root: Path,
    features: Path,
    cache_dir: Path,
    seed: int,
    workers: int,
    refresh: bool = False,
):
    """Dataset -> task -> patient-level train/val/test SampleDatasets.

    ``refresh`` rebuilds the report table, e.g. after more images were
    downloaded. Studies without a feature vector are skipped by the task.
    """
    dataset = MIMICCXRReportDataset(
        root=str(root), cache_dir=cache_dir, num_workers=workers, refresh=refresh
    )
    task = CXRReportGeneration(image_features_path=features, max_tokens=100)
    return dataset.set_task(
        task, split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=seed), num_workers=workers
    )


def to_arrays(split) -> dict:
    """Features, reference reports and ids of a split, in index order."""
    rows = [split[i] for i in range(len(split))]
    return {
        "features": np.stack([r["image_features"].numpy() for r in rows]),
        "references": [r["reference"] for r in rows],
        "tokens": [r["reference"].split() for r in rows],
        "patients": np.array([r["patient_id"] for r in rows]),
        "studies": [r["study_id"] for r in rows],
    }


# --------------------------------------------------------------------------
# Show-and-Tell training (Boag et al.: 64 epochs, lr 1e-3 halved every 16,
# scheduled sampling +0.05 every 16 epochs)
# --------------------------------------------------------------------------


def train_show_tell(train, val, args) -> ShowTell:
    torch.manual_seed(args.seed)
    model = ShowTell(
        train, embedding_dim=256, hidden_dim=args.hidden_dim, dropout=args.dropout
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    every = max(1, args.epochs // 4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=every, gamma=0.5)
    train_loader = get_dataloader(train, batch_size=64, shuffle=True, seed=args.seed)
    val_loader = get_dataloader(val, batch_size=128)
    best, best_loss = None, float("inf")
    for epoch in range(args.epochs):
        model.train()
        model.sampling_probability = ShowTell.sampling_schedule(epoch, every=every)
        total, batches, start = 0.0, 0, time.time()
        for batch in train_loader:
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total, batches = total + loss.item(), batches + 1
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = np.mean([model(**b)["loss"].item() for b in val_loader])
        if val_loss < best_loss:
            best, best_loss = copy.deepcopy(model.state_dict()), val_loss
        print(
            f"  epoch {epoch + 1:3d}/{args.epochs}  train {total / batches:.3f}  "
            f"val {val_loss:.3f}  p_sample {model.sampling_probability:.2f}  "
            f"{time.time() - start:.0f}s",
            flush=True,
        )
    model.load_state_dict(best)
    return model


def show_tell_reports(model, split, studies, **decode) -> list[list[str]]:
    """Decodes every example of ``split``; returns reports in ``studies`` order."""
    by_study = {}
    for batch in get_dataloader(split, batch_size=128):
        for study, report in zip(batch["study_id"], model.generate(**batch, **decode)):
            by_study[study] = report
    return [by_study[s] for s in studies]


# --------------------------------------------------------------------------
# Evaluation
# --------------------------------------------------------------------------


class Evaluator:
    """Scores generated reports against the test references."""

    def __init__(self, test: dict):
        self.references = test["references"]
        self.patients = test["patients"]
        self.labeler = CheXpertKeywordLabeler()
        self.reference_labels = self.labeler(self.references)
        self.generated_labels: dict[str, np.ndarray] = {}

    def __call__(self, name: str, reports: list[list[str]]) -> dict[str, float]:
        texts = [" ".join(r) for r in reports]
        labels = self.labeler(texts)
        self.generated_labels[name] = labels
        clinical = clinical_efficacy(self.reference_labels, labels)
        scores = {
            **bleu_scores(self.references, texts),
            "cider": cider_d(self.references, texts),
            **{k: clinical[k] for k in ("accuracy", "precision", "recall", "f1")},
        }
        print(
            f"  {name:<28s} " + "  ".join(f"{k} {v:.3f}" for k, v in scores.items()),
            flush=True,
        )
        return scores

    def f1_gap(self, a: str, b: str, n_boot: int = 1000, seed: int = 0) -> dict:
        """Paired, patient-level bootstrap of macro-F1(a) - macro-F1(b)."""
        truth = binarize_labels(self.reference_labels).astype(bool)
        preds = [binarize_labels(self.generated_labels[x]).astype(bool) for x in (a, b)]
        groups, index = np.unique(self.patients, return_inverse=True)
        rng = np.random.default_rng(seed)
        draws = rng.integers(len(groups), size=(n_boot, len(groups)))
        weights = np.stack([np.bincount(d, minlength=len(groups)) for d in draws])
        weights = weights[:, index].astype(float)  # (n_boot, n_samples)

        def macro_f1(pred: np.ndarray, w: np.ndarray) -> np.ndarray:
            tp = w @ (truth & pred)
            fp = w @ (~truth & pred)
            fn = w @ (truth & ~pred)
            denom = 2 * tp + fp + fn
            f1 = np.divide(2 * tp, denom, out=np.zeros_like(denom), where=denom > 0)
            return f1.mean(axis=-1)

        full = np.ones((1, len(truth)))
        estimate = float(macro_f1(preds[0], full)[0] - macro_f1(preds[1], full)[0])
        diffs = macro_f1(preds[0], weights) - macro_f1(preds[1], weights)
        low, high = np.percentile(diffs, [2.5, 97.5])
        return {"estimate": estimate, "lower": float(low), "upper": float(high)}


def run(args) -> dict:
    tmp = tempfile.TemporaryDirectory()
    if args.root is None:
        root = Path(tmp.name) / "mimic-cxr"
        root.mkdir()
        features = make_synthetic_mimic(root, seed=args.seed)
        extra = {}
        print(f"Synthetic MIMIC-CXR folder: {root}")
    else:
        root, features = args.root, args.features
        extra = dict(item.split("=", 1) for item in args.extra_features)
    cache = args.cache_dir or Path(tmp.name) / "cache"

    train, val, test = load_splits(
        root, features, cache, args.seed, args.workers, refresh=args.refresh
    )
    tr, te = to_arrays(train), to_arrays(test)
    print(
        f"Samples: train {len(train)}, val {len(val)}, test {len(test)}; "
        f"patients: train {len(set(tr['patients']))}, test {len(set(te['patients']))}"
    )
    evaluate = Evaluator(te)
    results: dict = {"n": {"train": len(train), "val": len(val), "test": len(test)}}
    main = results["main"] = {}

    def save() -> None:
        """Writes the results so far, so a failure late in the run keeps them."""
        if args.output:
            args.output.write_text(json.dumps(results, indent=2))

    print("\nBaselines")
    for seed in range(args.seeds):
        name = "random" if seed == 0 else f"random (seed {seed})"
        main[name] = evaluate(
            name,
            RandomReportRetrieval(seed=seed).fit(tr["tokens"]).generate(te["features"]),
        )
    main["1-nn"] = evaluate(
        "1-nn",
        NearestNeighborReportRetrieval(k=1)
        .fit(tr["features"], tr["tokens"])
        .generate(te["features"]),
    )
    for n in (1, 2, 3):
        for seed in range(args.seeds):
            name = f"{n}-gram" if seed == 0 else f"{n}-gram (seed {seed})"
            generator = ConditionalNGramReportGenerator(
                n=n, num_neighbors=100, seed=seed
            )
            main[name] = evaluate(
                name,
                generator.fit(tr["features"], tr["tokens"]).generate(te["features"]),
            )

    print("\nShow-and-Tell")
    model = train_show_tell(train, val, args)
    main["show-tell greedy"] = evaluate(
        "show-tell greedy", show_tell_reports(model, test, te["studies"])
    )
    main["show-tell beam-4"] = evaluate(
        "show-tell beam-4",
        show_tell_reports(
            model, test, te["studies"], beam_size=4, length_bonus=args.length_bonus
        ),
    )

    print("\nHypotheses")
    neural = ("show-tell greedy", "show-tell beam-4")
    others = [k for k in main if k not in neural]
    best_neural = max(main[k]["bleu_4"] for k in neural)
    results["H1"] = {
        "neural best bleu_4": best_neural > max(main[k]["bleu_4"] for k in others),
        "neural best cider": max(main[k]["cider"] for k in neural)
        > max(main[k]["cider"] for k in others),
        "1-nn f1 - beam f1": evaluate.f1_gap("1-nn", "show-tell beam-4"),
    }
    results["H2"] = {
        "random bleu_1 > 3-gram": main["random"]["bleu_1"] > main["3-gram"]["bleu_1"],
        "3-gram f1 - random f1": evaluate.f1_gap("3-gram", "random"),
        "3-gram f1 - beam f1": evaluate.f1_gap("3-gram", "show-tell beam-4"),
    }
    print(json.dumps({k: results[k] for k in ("H1", "H2")}, indent=2))
    save()

    print("\nA1: k-NN consensus")
    results["A1"] = {
        k: evaluate(
            f"consensus k={k}",
            NearestNeighborReportRetrieval(k=k)
            .fit(tr["features"], tr["tokens"])
            .generate(te["features"]),
        )
        for k in (1, 5, 10, 25, 50)
    }
    save()
    print("\nA2: 3-gram neighbors")
    results["A2"] = {
        k: evaluate(
            f"3-gram neighbors={k}",
            ConditionalNGramReportGenerator(n=3, num_neighbors=k, seed=0)
            .fit(tr["features"], tr["tokens"])
            .generate(te["features"]),
        )
        for k in (10, 25, 100, 400)
    }
    save()
    print("\nA3: beam width and length bonus")
    results["A3"] = {}
    for width, bonus in [
        (1, 0.0),
        (2, 0.0),
        (4, 0.0),
        (8, 0.0),
        (4, 0.5),
        (4, 1.0),
        (4, 2.0),
    ]:
        name = f"beam={width} bonus={bonus}"
        results["A3"][name] = evaluate(
            name,
            show_tell_reports(
                model, test, te["studies"], beam_size=width, length_bonus=bonus
            ),
        )
        save()

    if extra:
        print("\nA4: encoder swap")
        results["A4"] = {}
        for encoder, path in extra.items():
            e_train, e_val, e_test = load_splits(
                root, Path(path), cache, args.seed, args.workers
            )
            e_tr, e_te = to_arrays(e_train), to_arrays(e_test)
            assert e_te["studies"] == te["studies"], (
                "encoders must cover the same studies"
            )
            scores = {
                "1-nn": evaluate(
                    f"{encoder} 1-nn",
                    NearestNeighborReportRetrieval()
                    .fit(e_tr["features"], e_tr["tokens"])
                    .generate(e_te["features"]),
                ),
                "3-gram": evaluate(
                    f"{encoder} 3-gram",
                    ConditionalNGramReportGenerator(n=3, seed=0)
                    .fit(e_tr["features"], e_tr["tokens"])
                    .generate(e_te["features"]),
                ),
            }
            e_model = train_show_tell(e_train, e_val, args)
            scores["show-tell greedy"] = evaluate(
                f"{encoder} show-tell greedy",
                show_tell_reports(e_model, e_test, e_te["studies"]),
            )
            results["A4"][encoder] = scores
            save()

    save()
    if args.output:
        print(f"\nSaved {args.output}")
    tmp.cleanup()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--root", type=Path, help="MIMIC-CXR-JPG root (default: synthetic)"
    )
    parser.add_argument("--features", type=Path, help=".npz of image features")
    parser.add_argument(
        "--extra-features",
        nargs="*",
        default=[],
        metavar="NAME=PATH",
        help="feature files for ablation A4",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Show-and-Tell epochs (default 64 real, 8 synthetic)",
    )
    parser.add_argument("--hidden-dim", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--length-bonus", type=float, default=0.5)
    parser.add_argument(
        "--seeds", type=int, default=3, help="seeds for the random and n-gram baselines"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--refresh",
        action="store_true",
        help="rebuild the report table (e.g. after downloading more images)",
    )
    args = parser.parse_args()
    if args.root is not None and args.features is None:
        parser.error("--features is required with --root")
    if args.epochs is None:
        args.epochs = 8 if args.root is None else 64
    run(args)


if __name__ == "__main__":
    main()
