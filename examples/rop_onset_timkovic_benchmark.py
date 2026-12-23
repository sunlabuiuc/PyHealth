"""ROP onset within a window on the Ostrava (Timkovič et al.) fundus images.

Two models predict, from one ROP-free screening exam, whether the
infant shows ROP at a later exam within ``--window-weeks``:

- ``clinical_logreg``: logistic regression on gestational age, birth weight and
  postmenstrual age at the exam. No image. The reference to beat.
- ``resnet18_scratch`` / ``resnet18_imagenet``: ``TorchvisionModel`` on the
  exam's images; an exam's score is the mean over its images.

Folds are split by infant and stratified by whether the infant is ever
positive. Out-of-fold exam scores are pooled per seed, then metrics are averaged
over seeds. The 95% intervals resample infants, not exams, on the scores averaged
over seeds. Only aggregate numbers are written.

Run (CPU is enough at 128 pixels):

    python examples/rop_onset_timkovic_benchmark.py --root /path/to/ostrava \
        --output-dir leaderboard/research/rq7

Finished folds are kept in ``--work-dir``, so an interrupted run continues.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from pyhealth.datasets import TimkovicROPDataset
from pyhealth.models import TorchvisionModel
from pyhealth.tasks import ROPOnsetPrediction

CLINICAL = ["gestational_age", "birth_weight", "index_age"]
LABEL = "rop_within_window"


def infant_folds(table: pd.DataFrame, folds: int, seed: int) -> np.ndarray:
    """Return a fold number per row; an infant's rows share one fold."""
    infants = table.groupby("patient_id")[LABEL].max()
    splitter = StratifiedKFold(folds, shuffle=True, random_state=seed)
    fold_of = {}
    for fold, (_, test) in enumerate(splitter.split(infants.index, infants)):
        fold_of.update(dict.fromkeys(infants.index[test], fold))
    return table.patient_id.map(fold_of).to_numpy()


def exam_scores(table: pd.DataFrame, scores: np.ndarray) -> pd.DataFrame:
    """Average image scores within each index exam."""
    return (
        table.assign(score=scores)
        .groupby("exam_id")
        .agg(
            patient_id=("patient_id", "first"),
            y=(LABEL, "first"),
            score=("score", "mean"),
        )
    )


def metrics(y: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """AUROC and average precision."""
    return {
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }


def bootstrap(exams: pd.DataFrame, draws: int, seed: int = 0) -> dict[str, list]:
    """95% intervals from resampling infants with replacement."""
    rng = np.random.default_rng(seed)
    groups = [g[["y", "score"]].to_numpy() for _, g in exams.groupby("patient_id")]
    values = []
    for _ in range(draws):
        picked = np.concatenate(
            [groups[i] for i in rng.integers(len(groups), size=len(groups))]
        )
        if 0 < picked[:, 0].sum() < len(picked):
            values.append(metrics(picked[:, 0], picked[:, 1]))
    frame = pd.DataFrame(values)
    return {
        k: [round(float(q), 4) for q in frame[k].quantile([0.025, 0.975])]
        for k in frame
    }


def fit_clinical(table, train, test, seed, args, samples) -> np.ndarray:
    """Fit on one row per training exam, score the test rows."""
    exams = table[train].drop_duplicates("exam_id")
    model = make_pipeline(
        StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=1000)
    )
    model.fit(exams[CLINICAL], exams[LABEL])
    return model.predict_proba(table.loc[test, CLINICAL])[:, 1]


def fit_resnet(table, train, test, seed, args, samples) -> np.ndarray:
    """Train ResNet-18 with class-balanced sampling and flips."""
    dataset, images = samples
    torch.manual_seed(seed)
    weights = "DEFAULT" if args.pretrained else None
    model = TorchvisionModel(dataset, "resnet18", {"weights": weights})
    y = torch.tensor(table[LABEL].to_numpy(), dtype=torch.float32)
    rows = torch.tensor(np.flatnonzero(train))
    positive = y[rows] == 1
    chance = torch.where(positive, 0.5 / positive.sum(), 0.5 / (~positive).sum())
    steps = args.epochs * (len(rows) // args.batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, args.lr, total_steps=steps
    )
    model.train()
    for _ in range(steps):
        batch = rows[torch.multinomial(chance, args.batch_size, replacement=True)]
        x = images[batch]
        flip = torch.rand(len(batch)) < 0.5
        x = torch.where(flip[:, None, None, None], x.flip(-1), x)
        loss = model(image=x, **{LABEL: y[batch][:, None]})["loss"]
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
    model.eval()
    out = []
    with torch.no_grad():
        for batch in torch.tensor(np.flatnonzero(test)).split(64):
            result = model(image=images[batch], **{LABEL: y[batch][:, None]})
            out.append(result["y_prob"][:, 0])
    return torch.cat(out).cpu().numpy()


def commit() -> str:
    """Current git commit, or "unknown" outside a checkout."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).parent,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Command line options."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--output-dir", default="leaderboard/research/rq7")
    parser.add_argument("--work-dir", default="rop_onset_work")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--window-weeks", type=float, default=4)
    parser.add_argument("--image-size", type=int, default=128)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--pretrained", action="store_true", help="ImageNet weights")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run both models and write one result.json each."""
    args = parse_args(argv)
    base = TimkovicROPDataset(args.root, cache_dir=args.cache_dir)
    task = ROPOnsetPrediction(args.window_weeks, args.image_size)
    dataset = base.set_task(task, num_workers=1)
    keys = ["patient_id", "image_id", "exam_id", "index_age"]
    rows, images = [], []
    for sample in dataset:
        rows.append({k: sample[k] for k in keys} | {LABEL: int(sample[LABEL])})
        images.append(sample["image"])
    images = torch.stack(images)
    meta = pd.read_csv(base.metadata_path, dtype={"patient_id": str, "image_id": str})
    table = pd.DataFrame(rows).merge(
        meta[["image_id", "gestational_age", "birth_weight"]],
        on="image_id",
        how="left",
        validate="one_to_one",
    )
    exams = table.drop_duplicates("exam_id")
    data_key = hashlib.sha256(
        Path(base.metadata_path).read_bytes() + table.to_csv(index=False).encode()
    ).hexdigest()[:10]
    image_model = "resnet18_imagenet" if args.pretrained else "resnet18_scratch"
    window = f"{args.window_weeks:g}w"
    for name, fit in (("clinical_logreg", fit_clinical), (image_model, fit_resnet)):
        # Every setting that changes a fold's scores is part of its file name;
        # data_key covers the images' paths, the labels and the clinical inputs.
        tag = (
            f"{name}_{window}_folds{args.folds}_px{args.image_size}"
            f"_ep{args.epochs}_bs{args.batch_size}_lr{args.lr}_{data_key}"
        )
        per_seed, pooled = [], []
        for seed in args.seeds:
            fold = infant_folds(table, args.folds, seed)
            scores = np.zeros(len(table))
            for k in range(args.folds):
                train, test = fold != k, fold == k
                assert not set(table.patient_id[train]) & set(table.patient_id[test])
                saved = Path(args.work_dir) / f"{tag}_s{seed}_f{k}.npy"
                if not saved.exists():
                    saved.parent.mkdir(parents=True, exist_ok=True)
                    np.save(
                        saved, fit(table, train, test, seed, args, (dataset, images))
                    )
                    print("finished", saved.name, flush=True)
                scores[test] = np.load(saved)
            result = exam_scores(table, scores)
            pooled.append(result)
            per_seed.append(metrics(result.y, result.score))
        mean = pooled[0].assign(score=sum(p.score for p in pooled) / len(pooled))
        frame = pd.DataFrame(per_seed)
        config = {"folds": args.folds, "seeds": args.seeds}
        if fit is fit_resnet:
            config |= {
                "image_size": args.image_size,
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "pretrained": args.pretrained,
            }
        else:
            config["features"] = CLINICAL
        report = {
            "dataset": "timkovic_rop",
            "task": task.task_name,
            "window_weeks": args.window_weeks,
            "model": name,
            "unit": "index exam",
            "split": "cross-validation by infant, stratified by ever positive",
            "n_images": len(table),
            "n_exams": len(exams),
            "n_exams_positive": int(exams[LABEL].sum()),
            "n_infants": int(exams.patient_id.nunique()),
            "n_infants_positive": int(exams[exams[LABEL] == 1].patient_id.nunique()),
            "prevalence": round(float(exams[LABEL].mean()), 4),
            "metrics_mean": frame.mean().round(4).to_dict(),
            "metrics_std": frame.std(ddof=0).round(4).to_dict(),
            "ci95_infant_bootstrap": bootstrap(mean, args.bootstrap),
            "config": config,
            "commit": commit(),
        }
        folder = Path(args.output_dir) / "timkovic_rop" / f"{task.task_name}_{window}"
        (folder / name).mkdir(parents=True, exist_ok=True)
        (folder / name / "result.json").write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
        print(name, report["metrics_mean"], report["ci95_infant_bootstrap"])


if __name__ == "__main__":
    main()
