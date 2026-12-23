"""Run one RQ5 signal spec: the port, its GRU baseline and patient bootstraps.

    python leaderboard/research/rq5/signal/run.py SPEC.yaml \
        --data-root /data/ptb-xl/1.0.3 --output-dir ~/rq5-runs --device cuda

Both models see the same samples, the same official folds and the same seeds.
Model selection uses the validation fold only, and the test fold is scored once
per seed. ``result.json`` holds aggregates only. Per-ECG predictions stay in
``predictions.npz`` in the same private directory and must not be committed.

Supported so far: ``split.strategy: official_folds`` with a frozen encoder that
has ``embed()`` (HeartLang's linear probe).
"""

import argparse
import copy
import json
import math
import subprocess
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import rankdata
from torch.nn.functional import binary_cross_entropy_with_logits

import pyhealth.datasets
import pyhealth.models
import pyhealth.tasks
from pyhealth.datasets import SubjectSplit, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed


def official_folds(dataset, split: dict) -> SubjectSplit:
    """Patients of the train, validation and test folds, as a ``SubjectSplit``.

    Processors are then fitted on the training folds only.

    Raises:
        ValueError: If a patient has ECGs in more than one part.
    """
    column = f"records/{split['field']}"
    rows = dataset.global_event_df.select(["patient_id", column]).unique().collect()
    parts = []
    for name in ("train", "validation", "test"):
        folds = set(split[name])
        parts.append(
            sorted({p for p, fold in rows.iter_rows() if int(float(fold)) in folds})
        )
    return SubjectSplit(parts)  # rejects a patient listed twice


def macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Mean AUROC over the classes that have both outcomes in ``y_true``."""
    positives = y_true.sum(0)
    negatives = len(y_true) - positives
    keep = (positives > 0) & (negatives > 0)
    if not keep.any():
        return math.nan
    ranks = rankdata(y_score[:, keep], axis=0)
    rank_sum = (ranks * y_true[:, keep]).sum(0)
    n_pos = positives[keep]
    auc = (rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * negatives[keep])
    return float(auc.mean())


@torch.no_grad()
def _features(model, part, batch_size: int):
    model.eval()
    xs, ys = [], []
    for batch in get_dataloader(part, batch_size):
        xs.append(model.embed(**batch))
        ys.append(batch[model.label_key].float().to(model.device))
    return torch.cat(xs), torch.cat(ys)


def linear_probe(model, features, recipe: dict, seed: int) -> tuple:
    """Trains a linear head on frozen features.

    The encoder is frozen and in evaluation mode, so its features are constant
    and are computed once. The rate warms up linearly, then follows a cosine.

    Returns:
        Test scores, the best validation macro AUROC and its epoch.
    """
    (x, y), (x_val, y_val), (x_test, _) = features
    set_seed(seed)
    head = torch.nn.Linear(x.shape[1], y.shape[1]).to(x.device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"]
    )
    steps = math.ceil(len(x) / recipe["batch_size"])
    total, warmup = recipe["epochs"] * steps, recipe["warmup_epochs"] * steps

    def factor(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))

    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, factor)
    y_val = y_val.cpu().numpy()
    best, best_epoch, state = -math.inf, -1, None
    for epoch in range(recipe["epochs"]):
        for index in torch.randperm(len(x), device=x.device).split(recipe["batch_size"]):
            loss = binary_cross_entropy_with_logits(head(x[index]), y[index])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
        with torch.no_grad():
            score = macro_auroc(y_val, head(x_val).cpu().numpy())
        if score > best:
            best, best_epoch, state = score, epoch, copy.deepcopy(head.state_dict())
    head.load_state_dict(state)
    with torch.no_grad():
        return torch.sigmoid(head(x_test)).cpu().numpy(), best, best_epoch


def train_gru(parts, recipe: dict, lr: float, seed: int, device: str, out: Path):
    """Trains PyHealth's GRU. Returns test scores and validation macro AUROC."""
    train, validation, test = parts
    set_seed(seed)
    model = pyhealth.models.RNN(dataset=train, rnn_type="GRU")
    trainer = Trainer(
        model=model, metrics=["roc_auc_macro"], device=device,
        output_path=str(out), exp_name=f"lr{lr}_seed{seed}",
    )
    batch_size = recipe["batch_size"]
    trainer.train(
        train_dataloader=get_dataloader(train, batch_size, shuffle=True, seed=seed),
        val_dataloader=get_dataloader(validation, batch_size),
        epochs=recipe["max_epochs"],
        optimizer_class=torch.optim.AdamW,
        optimizer_params={"lr": lr},
        weight_decay=recipe["weight_decay"],
        max_grad_norm=recipe["max_grad_norm"],
        monitor="roc_auc_macro",
        monitor_criterion="max",
        patience=recipe["patience"],
        load_best_model_at_last=True,
    )
    y_val, p_val, _ = trainer.inference(get_dataloader(validation, batch_size))
    _, p_test, _ = trainer.inference(get_dataloader(test, batch_size))
    return p_test, macro_auroc(y_val, p_val)


def bootstrap(y_true, port, baseline, patients, reported: float, draws: int) -> dict:
    """95% intervals from resampling test patients, paired across models and seeds.

    Each draw averages the metric over seeds. The published value is a fixed
    reference. A class without both outcomes in a draw is left out of that
    draw's mean, for both models. A draw with no such class is dropped, and
    ``draws`` counts the draws that were kept.
    """
    _, codes = np.unique(patients, return_inverse=True)
    rows_of = np.split(
        np.argsort(codes, kind="stable"), np.cumsum(np.bincount(codes))[:-1]
    )
    rng = np.random.default_rng(0)
    samples = np.empty((draws, 2))
    for draw in range(draws):
        chosen = rng.integers(len(rows_of), size=len(rows_of))
        rows = np.concatenate([rows_of[i] for i in chosen])
        for column, scores in enumerate((port, baseline)):
            samples[draw, column] = np.mean(
                [macro_auroc(y_true[rows], s[rows]) for s in scores]
            )
    samples = samples[~np.isnan(samples).any(1)]
    if not len(samples):
        raise ValueError("No bootstrap draw has a class with both outcomes")
    interval = lambda v: [round(float(q), 6) for q in np.quantile(v, [0.025, 0.975])]
    return {
        "draws": len(samples),
        "unit": "patient",
        "reproduction": interval(samples[:, 0]),
        "baseline": interval(samples[:, 1]),
        "reproduction_minus_reported": interval(samples[:, 0] - reported),
        "reproduction_minus_baseline": interval(samples[:, 0] - samples[:, 1]),
    }


def _summary(values) -> dict:
    return {
        "mean": round(float(np.mean(values)), 6),
        "std": round(float(np.std(values)), 6),
        "per_seed": [round(float(v), 6) for v in values],
    }


def run(
    spec: dict, data_root: Path, output_dir: Path, device: str = "cpu",
    num_workers: int = 1, draws: int = 1000, commit: str | None = None,
) -> dict:
    """Runs a spec and writes ``result.json`` and private predictions."""
    controls, recipe = spec["controls"], spec["training"]
    if controls["split"]["strategy"] != "official_folds":
        raise ValueError("Only split.strategy official_folds is supported so far")
    if not spec["reproduction"].get("params", {}).get("freeze_backbone"):
        raise ValueError("Only a frozen encoder with a linear head is supported so far")
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = getattr(pyhealth.datasets, controls["dataset"]["name"])(
        root=str(data_root), cache_dir=str(output_dir / "cache"),
        metadata_cache_dir=str(output_dir / "metadata"),
        num_workers=num_workers, **controls["dataset"].get("params", {}),
    )
    task = getattr(pyhealth.tasks, controls["task"]["name"])(
        scp_statements_path=dataset.scp_statements_path, **controls["task"]["params"]
    )
    parts = dataset.set_task(task, split=official_folds(dataset, controls["split"]))
    seeds = controls["seeds"]

    model = getattr(pyhealth.models, spec["reproduction"]["model"].rsplit(".", 1)[1])(
        dataset=parts[0], **spec["reproduction"]["params"]
    ).to(device)
    features = [_features(model, part, recipe["batch_size"]) for part in parts]
    y_true = features[2][1].cpu().numpy()
    port = [linear_probe(model, features, recipe, seed) for seed in seeds]
    del model

    tuning = spec["baseline"]["training"]
    first = {
        lr: train_gru(parts, tuning, lr, seeds[0], device, output_dir / "gru")
        for lr in tuning["learning_rates"]
    }
    lr = max(first, key=lambda rate: first[rate][1])
    gru = [first[lr]] + [
        train_gru(parts, tuning, lr, seed, device, output_dir / "gru")
        for seed in seeds[1:]
    ]

    patients = np.empty(len(parts[2]), dtype=object)
    for patient, index in parts[2].patient_to_index.items():
        patients[list(index)] = str(patient)
    p_port = np.stack([p for p, _, _ in port])
    p_gru = np.stack([p for p, _ in gru])
    np.savez_compressed(
        output_dir / "predictions.npz", y_true=y_true, port=p_port, gru=p_gru,
        patients=patients.astype(str),
    )
    reported = spec["paper"]["metrics"][0]["reported_value"]
    port_scores = [macro_auroc(y_true, p) for p in p_port]
    gru_scores = [macro_auroc(y_true, p) for p in p_gru]
    classes = y_true.sum(0)
    result = {
        "paper": spec["paper"],
        "controls": controls,
        "training": recipe,
        "commit": commit,
        "samples": dict(zip(("train", "validation", "test"), map(len, parts))),
        "patients": {
            name: len(part.patient_to_index)
            for name, part in zip(("train", "validation", "test"), parts)
        },
        "classes": int(y_true.shape[1]),
        "classes_scored": int(((classes > 0) & (classes < len(y_true))).sum()),
        "metric": "roc_auc_macro",
        "reported": reported,
        "reproduction": {
            **_summary(port_scores),
            "validation": _summary([v for _, v, _ in port]),
            "best_epochs": [epoch for _, _, epoch in port],
        },
        "baseline": {
            **_summary(gru_scores),
            "model": "pyhealth.models.RNN (GRU)",
            "learning_rate": lr,
            "learning_rate_validation": {
                str(rate): round(value, 6) for rate, (_, value) in first.items()
            },
            "validation": _summary([v for _, v in gru]),
        },
        "gap_to_reported": round(float(np.mean(port_scores)) - reported, 6),
        "gap_to_baseline": round(float(np.mean(port_scores) - np.mean(gru_scores)), 6),
        "bootstrap_95": bootstrap(y_true, p_port, p_gru, patients.astype(str), reported, draws),
    }
    (output_dir / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--commit", help="source revision, if not a Git checkout")
    args = parser.parse_args()
    commit = args.commit or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    result = run(
        spec, args.data_root, args.output_dir / args.spec.stem, args.device,
        args.num_workers, commit=commit,
    )
    print(json.dumps({k: result[k] for k in (
        "reported", "reproduction", "baseline", "gap_to_reported",
        "gap_to_baseline", "bootstrap_95")}, indent=2))


if __name__ == "__main__":
    main()
