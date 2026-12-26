"""Run one RQ5 signal spec: the port, its GRU baseline and patient bootstraps.

    python leaderboard/research/rq5/signal/run.py SPEC.yaml \
        --data-root /data/ptb-xl/1.0.3 --output-dir ~/rq5-runs --device cuda

Both models see the same samples, the same splits and the same seeds. Model
selection uses the validation part only, and the test fold is scored once per
seed. ``result.json`` holds aggregates only. Per-ECG predictions stay in
``predictions.npz`` in the same private directory and must not be committed.

Supported ports: HeartLang (linear probe), ProtoECGNet, ECGResNet and TaskAug.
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
from pyhealth.datasets import (
    SubjectSplit,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.models.protoecgnet import PTBXL_BRANCH_KWARGS, PTBXL_BRANCH_LABELS
from pyhealth.models.taskaug import ResNet1D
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


def development_split(dataset, split: dict, seed: int) -> SubjectSplit:
    """Draws up to ``development_ecgs`` ECGs by patient, outside the test folds.

    The first 80% train and the rest validate. Patients stay whole, so both
    parts can hold slightly fewer ECGs.
    """
    column = f"records/{split['field']}"
    rows = dataset.global_event_df.select(["patient_id", column]).collect()
    counts, test = {}, set()
    for patient, fold in rows.iter_rows():
        if int(float(fold)) in split["test"]:
            test.add(patient)
        else:
            counts[patient] = counts.get(patient, 0) + 1
    patients = np.random.default_rng(seed).permutation(sorted(counts))
    seen = np.cumsum([counts[p] for p in patients])
    total = split["development_ecgs"]
    train = patients[seen <= 0.8 * total]
    validation = patients[(seen > 0.8 * total) & (seen <= total)]
    return SubjectSplit([train.tolist(), validation.tolist(), sorted(test)])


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


def _arrays(part) -> tuple[torch.Tensor, torch.Tensor]:
    """All signals ``(n, leads, time)`` and labels of a part, in order."""
    label = next(iter(part.output_processors))
    batches = [(b["signal"], b[label]) for b in get_dataloader(part, 256)]
    signals, labels = zip(*batches)
    return torch.cat(signals).float(), torch.cat(labels).float()


def _normalize(signals: list, mode: str | None) -> list:
    """Scales by training-part statistics, per lead or over all leads."""
    if mode is None:
        return signals
    dims = {"train_per_lead": (0, 2), "train": (0, 1, 2)}[mode]
    std, mean = torch.std_mean(signals[0].double(), dim=dims, keepdim=True)
    return [((x - mean) / std.clamp_min(1e-6)).float() for x in signals]


def _datasets(parts, arrays, key: str) -> list:
    """The same samples and labels as ``parts``, with new inputs, in memory."""
    label, processor = next(iter(parts[0].output_processors.items()))
    kind = parts[0].output_schema[label]
    names = sorted(processor.label_vocab, key=processor.label_vocab.get)
    out = []
    for part, (x, y) in zip(parts, arrays):
        patients = _patients(part)
        rows = y.reshape(len(y), -1)
        samples = [
            {
                "patient_id": patients[i],
                key: x[i].clone(),  # a view would pickle all of x with each sample
                label: int(rows[i, 0]) if kind == "binary"
                else [names[j] for j in rows[i].nonzero().flatten().tolist()],
            }
            for i in range(len(x))
        ]
        out.append(create_sample_dataset(
            samples, {key: "tensor"}, {label: kind},
            output_processors=parts[0].output_processors,
        ))
    return out


def _patients(part) -> np.ndarray:
    patients = np.empty(len(part), dtype=object)
    for patient, index in part.patient_to_index.items():
        patients[list(index)] = str(patient)
    return patients.astype(str)


def _steps(x: torch.Tensor, size: int) -> torch.Tensor:
    """Cuts ``(n, leads, time)`` into ``(n, steps, leads * size)`` for the GRU."""
    x = x[:, :, : x.shape[2] // size * size]
    return x.unflatten(2, (-1, size)).transpose(1, 2).flatten(2)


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


def fit_heartlang(spec: dict, parts_for, seeds, device: str, out: Path) -> list:
    """Linear probes on the frozen encoder, one per seed."""
    parts, _ = parts_for(seeds[0])
    params, recipe = spec["reproduction"]["params"], spec["training"]
    if not params.get("freeze_backbone"):
        raise ValueError("Only the frozen encoder with a linear head is supported")
    model = pyhealth.models.HeartLang(dataset=parts[0], **params).to(device)
    features = [_features(model, part, recipe["batch_size"]) for part in parts]
    return [linear_probe(model, features, recipe, seed) for seed in seeds]


def _score(trainer, part, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    """Labels and logits. Probabilities can tie at 0 or 1 in float32."""
    y, _, _, extra = trainer.inference(
        get_dataloader(part, batch_size), additional_outputs=["logit"]
    )
    return y.reshape(len(y), -1), extra["logit"].reshape(len(y), -1)


def _train_stage(model, train, validation, recipe: dict, epochs: int) -> float:
    """One ProtoECGNet stage. Ends at, and returns, the best validation AUROC."""
    (x, y), (x_val, y_val) = train, validation
    batch_size, label = recipe["batch_size"], model.label_key
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad],
        lr=recipe["learning_rate"], weight_decay=recipe["weight_decay"],
    )
    schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=recipe["lr_factor"], patience=recipe["lr_patience"]
    )
    best, waited, state = -math.inf, 0, None
    for _ in range(epochs):
        model.train()
        for index in torch.randperm(len(x), device=x.device).split(batch_size):
            if len(index) < 2:  # batch norm needs two ECGs
                continue
            loss = model(signal=x[index], **{label: y[index]})["loss"]
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            outputs = [
                model(signal=xs, **{label: ys})
                for xs, ys in zip(x_val.split(batch_size), y_val.split(batch_size))
            ]
        schedule.step(float(np.mean([o["loss"].item() for o in outputs])))
        logits = torch.cat([o["logit"] for o in outputs]).cpu().numpy()
        value = macro_auroc(y_val.cpu().numpy(), logits)
        if value > best:
            best, waited, state = value, 0, copy.deepcopy(model.state_dict())
        else:
            waited += 1
            if waited >= recipe["patience"]:
                break
    model.load_state_dict(state)
    return best


def fit_protoecgnet(spec: dict, parts_for, seeds, device: str, out: Path) -> list:
    """The paper's stages: backbone, prototype warm-up, joint, projection, classifier."""
    params, recipe = dict(spec["reproduction"]["params"]), spec["training"]
    branch = params.pop("branch")
    results = []
    for seed in seeds:
        parts, arrays = parts_for(seed)
        weights, cooccurrence = pyhealth.models.ProtoECGNet.compute_label_statistics(
            arrays[0][1]
        )
        set_seed(seed)
        model = pyhealth.models.ProtoECGNet(
            parts[0],
            label_groups={branch: PTBXL_BRANCH_LABELS[branch]},
            branch_kwargs={branch: PTBXL_BRANCH_KWARGS[branch]},
            class_weights=weights, label_cooccurrence=cooccurrence, **params,
        ).to(device)
        train, validation, (x_test, _) = (
            (x.to(device), y.to(device)) for x, y in arrays
        )
        for stage, epochs in recipe["stages"].items():
            if stage == "classifier":
                batches = zip(*(v.split(recipe["batch_size"]) for v in train))
                model.project_prototypes(
                    [{"signal": x, model.label_key: y} for x, y in batches]
                )
            model.set_stage(stage)
            value = _train_stage(model, train, validation, recipe, epochs)
            print(f"seed {seed} {stage}: validation {value:.4f}", flush=True)
        model.eval()
        with torch.no_grad():
            logits = [model(signal=x)["logit"] for x in x_test.split(256)]
        results.append((torch.cat(logits).cpu().numpy(), value, None))
    return results


@torch.no_grad()
def _crop_logits(model, signals, width: int, batch_size: int) -> np.ndarray:
    """Each class's highest logit over crops that overlap by half."""
    model.eval()
    crops = signals.unfold(2, width, width // 2).transpose(1, 2)
    return torch.cat([
        model.head(model.encode(chunk.flatten(0, 1)))
        .unflatten(0, chunk.shape[:2]).amax(1).cpu()
        for chunk in crops.split(batch_size)
    ]).numpy()


def fit_ecgresnet(spec: dict, parts_for, seeds, device: str, out: Path) -> list:
    """Random crops in training, the maximum over half-overlapping crops in tests."""
    recipe, params = spec["training"], spec["reproduction"]["params"]
    batch_size = recipe["batch_size"]
    results = []
    for seed in seeds:
        parts, arrays = parts_for(seed)
        (x, y), (x_val, y_val), (x_test, _) = arrays
        x, y, x_val, x_test = (v.to(device) for v in (x, y, x_val, x_test))
        width = round(recipe["crop_seconds"] * x.shape[2] / recipe["ecg_seconds"])
        set_seed(seed)
        model = pyhealth.models.ECGResNet(dataset=parts[0], **params).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=recipe["learning_rate"])

        offsets = torch.arange(width, device=device)
        best, best_epoch, state = -math.inf, -1, None
        for epoch in range(1, recipe["max_epochs"] + 1):
            model.train()
            for index in torch.randperm(len(x), device=device).split(batch_size):
                if len(index) < 2:  # batch norm needs two ECGs
                    continue
                start = torch.randint(
                    x.shape[2] - width + 1, (len(index), 1), device=device
                )
                time = (start + offsets)[:, None].expand(-1, x.shape[1], -1)
                logits = model.head(model.encode(x[index].gather(2, time)))
                loss = binary_cross_entropy_with_logits(logits, y[index])
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            if epoch % recipe["validate_every"]:
                continue
            value = macro_auroc(
                y_val.numpy(), _crop_logits(model, x_val, width, batch_size)
            )
            if value > best:
                best, best_epoch = value, epoch
                state = copy.deepcopy(model.state_dict())
            elif epoch - best_epoch >= recipe["patience"] * recipe["validate_every"]:
                break
        model.load_state_dict(state)
        p_test = _crop_logits(model, x_test, width, batch_size)
        results.append((p_test, best, best_epoch))
        print(f"seed {seed}: validation {best:.4f}, epoch {best_epoch}", flush=True)
    return results


def fit_taskaug(spec: dict, parts_for, seeds, device: str, out: Path) -> list:
    """TaskAug with a learned policy. ``params`` go to its ResNet backbone."""
    recipe, params = spec["training"], spec["reproduction"].get("params", {})
    batch_size = recipe["batch_size"]
    results = []
    for seed in seeds:
        parts, arrays = parts_for(seed)
        train, validation, test = _datasets(parts, arrays, "signal")
        set_seed(seed)
        backbone = ResNet1D(train, **params)
        model = pyhealth.models.TaskAug(train, backbone=backbone).to(device)
        history = pyhealth.models.train_taskaug(
            model,
            get_dataloader(train, batch_size, shuffle=True, seed=seed),
            get_dataloader(validation, batch_size, shuffle=True, seed=seed),
            epochs=recipe["epochs"], lr=recipe["learning_rate"],
            policy_lr=recipe["policy_learning_rate"],
            warmup_epochs=recipe["warmup_epochs"],
        )
        trainer = Trainer(model, metrics=[], device=device, enable_logging=False)
        value = macro_auroc(*_score(trainer, validation, batch_size))
        best_epoch = int(np.argmin(history["val_loss"])) + 1
        results.append((_score(trainer, test, batch_size)[1], value, best_epoch))
        print(f"seed {seed}: validation {value:.4f}, epoch {best_epoch}", flush=True)
    return results


PORTS = {
    "HeartLang": fit_heartlang,
    "ProtoECGNet": fit_protoecgnet,
    "ECGResNet": fit_ecgresnet,
    "TaskAug": fit_taskaug,
}


def train_gru(parts, recipe: dict, lr: float, seed: int, device: str, out: Path):
    """Trains PyHealth's GRU. Returns test scores and validation macro AUROC."""
    train, validation, test = parts
    set_seed(seed)
    model = pyhealth.models.RNN(dataset=train, rnn_type="GRU")
    trainer = Trainer(
        model=model, metrics=[recipe["monitor"]], device=device,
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
        monitor=recipe["monitor"],
        monitor_criterion="max",
        patience=recipe["patience"],
        load_best_model_at_last=True,
    )
    y_val, p_val, _ = trainer.inference(get_dataloader(validation, batch_size))
    _, p_test, _ = trainer.inference(get_dataloader(test, batch_size))
    y_val, p_val, p_test = (v.reshape(len(v), -1) for v in (y_val, p_val, p_test))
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


def _sizes(parts_by_seed: list, size) -> dict:
    """Part sizes, as one number or as a list when they differ by seed."""
    out = {}
    for i, name in enumerate(("train", "validation", "test")):
        values = [size(parts[i]) for parts in parts_by_seed]
        out[name] = values[0] if len(set(values)) == 1 else values
    return out


def run(
    spec: dict, data_root: Path, output_dir: Path, device: str = "cpu",
    num_workers: int = 1, draws: int = 1000, commit: str | None = None,
) -> dict:
    """Runs a spec and writes ``result.json`` and private predictions."""
    controls, recipe = spec["controls"], spec["training"]
    split, seeds = controls["split"], controls["seeds"]
    if split["strategy"] not in ("official_folds", "official_test_fold"):
        raise ValueError("split.strategy must be official_folds or official_test_fold")
    name = spec["reproduction"]["model"].rsplit(".", 1)[1]
    fit = PORTS[name]
    output_dir.mkdir(parents=True, exist_ok=True)
    dataset = getattr(pyhealth.datasets, controls["dataset"]["name"])(
        root=str(data_root), cache_dir=str(output_dir / "cache"),
        metadata_cache_dir=str(output_dir / "metadata"),
        num_workers=num_workers, **controls["dataset"].get("params", {}),
    )
    task = getattr(pyhealth.tasks, controls["task"]["name"])(
        scp_statements_path=dataset.scp_statements_path, **controls["task"]["params"]
    )
    tuning = spec["baseline"]["training"]

    def load(seed: int) -> tuple:
        """Parts of a seed and, for ports that read raw signals, their arrays."""
        if split["strategy"] == "official_folds":
            subjects = official_folds(dataset, split)
        else:
            subjects = development_split(dataset, split, seed)
        parts = dataset.set_task(task, split=subjects)
        if "signal" not in parts[0].input_processors:
            return parts, None
        signals, labels = zip(*(_arrays(part) for part in parts))
        signals = _normalize(list(signals), controls.get("normalize"))
        return parts, list(zip(signals, labels))

    if split["strategy"] == "official_folds":
        shared = load(seeds[0])
        loaded = {seed: shared for seed in seeds}
    else:
        loaded = {seed: load(seed) for seed in seeds}
    test = loaded[seeds[0]][0][2]
    label = next(iter(test.output_processors))
    y_true = torch.cat([b[label] for b in get_dataloader(test, 256)]).numpy()
    y_true = y_true.reshape(len(y_true), -1)
    patients = _patients(test)
    port = fit(spec, loaded.__getitem__, seeds, device, output_dir / "port")

    gru_parts = {}
    for seed, (parts, arrays) in loaded.items():
        if arrays is None:
            gru_parts[seed] = parts
        elif parts is loaded[seeds[0]][0] and seed != seeds[0]:
            gru_parts[seed] = gru_parts[seeds[0]]
        else:
            size = tuning["samples_per_step"]
            scaled = _normalize([x for x, _ in arrays], "train_per_lead")
            steps = [(_steps(x, size), y) for x, (_, y) in zip(scaled, arrays)]
            gru_parts[seed] = _datasets(parts, steps, "steps")
    first = {
        lr: train_gru(
            gru_parts[seeds[0]], tuning, lr, seeds[0], device, output_dir / "gru"
        )
        for lr in tuning["learning_rates"]
    }
    lr = max(first, key=lambda rate: first[rate][1])
    gru = [first[lr]] + [
        train_gru(gru_parts[seed], tuning, lr, seed, device, output_dir / "gru")
        for seed in seeds[1:]
    ]
    p_port = np.stack([p for p, _, _ in port])
    p_gru = np.stack([p for p, _ in gru])
    np.savez_compressed(
        output_dir / "predictions.npz", y_true=y_true, port=p_port, gru=p_gru,
        patients=patients,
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
        "samples": _sizes([parts for parts, _ in loaded.values()], len),
        "patients": _sizes(
            [parts for parts, _ in loaded.values()], lambda p: len(p.patient_to_index)
        ),
        "classes": int(y_true.shape[1]),
        "classes_scored": int(((classes > 0) & (classes < len(y_true))).sum()),
        "metric": spec["paper"]["metrics"][0]["name"],
        "reported": reported,
        "reproduction": {
            **_summary(port_scores),
            "validation": _summary([v for _, v, _ in port]),
            "best_epochs": [epoch for _, _, epoch in port if epoch is not None],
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
        "bootstrap_95": bootstrap(y_true, p_port, p_gru, patients, reported, draws),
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
