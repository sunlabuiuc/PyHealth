"""Run one RQ5 sleep-staging spec with subject-wise cross-validation.

    python leaderboard/research/rq5/signal/run_sleep.py SPEC.yaml \
        --data-root /data/sleep-edfx/1.0.0 --output-dir ~/rq5-runs --device cuda

Each fold tests on one group of subjects, validates on the next group and
trains on the rest. The port and its GRU baseline see the same windows, folds
and seeds. Model selection uses the validation subjects only. The test epochs
of all folds are pooled, and the bootstrap resamples subjects.

Every finished fold is saved, and a rerun skips it. ``--folds 0 1 2`` runs only
those folds, so several processes or jobs can share the work. The first process
builds the data cache, so run ``--folds`` without numbers before starting
several at once. The run that finds all folds done writes ``result.json``,
which holds aggregates only. The fold files are private and must not be
committed.

Supported ports: SalientSleepNet and SleepKD.
"""

import argparse
import copy
import json
import math
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml
from run import _patients, _summary
from torch.nn.functional import cross_entropy

import pyhealth.datasets
import pyhealth.models
import pyhealth.tasks
from pyhealth.datasets import get_dataloader
from pyhealth.models import RNNLayer
from pyhealth.utils import set_seed


def subject_folds(subjects, split: dict, fold: int) -> list[np.ndarray]:
    """Window indices of the train, validation and test parts of one fold.

    Subjects are sorted and cut into ``folds`` groups. Group ``fold`` is the
    test part and the next group the validation part. ``split["subjects"]``
    keeps only the first subjects: Sleep-EDF-20 is the first 20 of the cassette
    study.
    """
    order = sorted(set(subjects.tolist()), key=lambda s: (len(s), s))
    wanted = split.get("subjects", len(order))
    if len(order) < wanted:
        raise ValueError(f"Found {len(order)} subjects, the spec needs {wanted}")
    groups = np.array_split(np.array(order[:wanted]), split["folds"])
    test, validation = fold, (fold + 1) % split["folds"]
    train = [g for i, g in enumerate(groups) if i not in (test, validation)]
    parts = [np.concatenate(train), groups[validation], groups[test]]
    return [np.flatnonzero(np.isin(subjects, part)) for part in parts]


def confusion(y_true, y_pred, classes: int) -> np.ndarray:
    """Counts with the true class in rows and the predicted class in columns."""
    index = np.asarray(y_true).ravel() * classes + np.asarray(y_pred).ravel()
    return np.bincount(index, minlength=classes**2).reshape(classes, classes)


def class_f1(counts: np.ndarray) -> np.ndarray:
    """F1 per class, NaN for a class that is neither present nor predicted."""
    total = counts.sum(-1) + counts.sum(-2)
    hits = np.diagonal(counts, axis1=-2, axis2=-1)
    return np.divide(2.0 * hits, total, out=np.full(total.shape, np.nan), where=total > 0)


METRICS = {
    "accuracy": lambda c: np.trace(c, axis1=-2, axis2=-1) / c.sum((-2, -1)),
    "f1_macro": lambda c: np.nanmean(class_f1(c), axis=-1),
}


@torch.no_grad()
def predict(model, x: torch.Tensor, batch_size: int = 32) -> np.ndarray:
    """The predicted stage of every epoch, ``(windows, seq_len)``."""
    model.eval()
    logits = [_logits(model, chunk) for chunk in x.split(batch_size)]
    return torch.cat(logits).argmax(-1).cpu().numpy()


def _logits(model, x: torch.Tensor) -> torch.Tensor:
    if isinstance(model, SequenceGRU):
        return model(x)
    if isinstance(model, pyhealth.models.SleepKD):
        model = model.student
    return model.encode(x)["logit"]


def train(model, x, y, parts, recipe: dict, lr: float, seed: int) -> tuple:
    """Trains until ``patience`` runs out, or for all epochs if there is none.

    Returns:
        The best validation macro-F1 and its epoch. The model ends at that state.
    """
    epochs = recipe.get("max_epochs", recipe.get("epochs"))
    batch_size, patience = recipe["batch_size"], recipe.get("patience", math.inf)
    train_rows, validation = (torch.as_tensor(p, device=x.device) for p in parts[:2])
    y_val = y[validation].cpu().numpy()
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr)
    set_seed(seed)
    best, best_epoch, state = -math.inf, 0, None
    for epoch in range(1, epochs + 1):
        model.train()
        order = train_rows[torch.randperm(len(train_rows), device=x.device)]
        for index in order.split(batch_size):
            if len(index) < 2:  # batch norm needs two windows
                continue
            if isinstance(model, SequenceGRU):
                loss = cross_entropy(model(x[index]).flatten(0, 1), y[index].flatten())
            else:
                loss = model(**{model.feature_key: x[index], model.label_key: y[index]})["loss"]
            optimizer.zero_grad()
            loss.backward()
            if "max_grad_norm" in recipe:
                torch.nn.utils.clip_grad_norm_(model.parameters(), recipe["max_grad_norm"])
            optimizer.step()
        counts = confusion(y_val, predict(model, x[validation]), 5)
        value = float(METRICS["f1_macro"](counts))
        if value > best:
            best, best_epoch, state = value, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= patience:
            break
    model.load_state_dict(state)
    return best, best_epoch


def fit_salientsleepnet(spec: dict, samples, x, y, parts, seed: int) -> dict:
    """The model of the spec, trained from scratch."""
    set_seed(seed)
    model = pyhealth.models.SalientSleepNet(samples, **spec["reproduction"]["params"])
    model.to(x.device)
    recipe = spec["training"]
    value, epoch = train(model, x, y, parts, recipe, recipe["learning_rate"], seed)
    return {"port": (model, value, epoch)}


def fit_sleepkd(spec: dict, samples, x, y, parts, seed: int) -> dict:
    """Teacher, assistant from the teacher, then student from the assistant.

    The teacher and a student trained without distillation are references.
    """
    recipe, params = spec["training"], spec["reproduction"]["params"]
    build = getattr(pyhealth.models, params["network"])
    fitted = {}

    def fit(name: str, size: str, teacher=None):
        set_seed(seed)
        model = build(samples, **params["shared"], **params["sizes"][size])
        if teacher is not None:
            # The constructor runs both models on one sample, on the CPU.
            model = pyhealth.models.SleepKD(
                samples, teacher.cpu(), model, **params["loss"]
            )
        model.to(x.device)
        score = train(model, x, y, parts, recipe, recipe["learning_rate"], seed)
        fitted[name] = (model if teacher is None else model.student, *score)
        return fitted[name][0]

    teacher = fit("teacher", "teacher")
    fit("student_alone", "student")
    fit("port", "student", fit("assistant", "assistant", teacher))
    return fitted


PORTS = {"SalientSleepNet": fit_salientsleepnet, "SleepKD": fit_sleepkd}


class SequenceGRU(torch.nn.Module):
    """A bidirectional GRU over a whole window, averaged within each epoch."""

    def __init__(self, input_dim: int, seq_len: int, classes: int = 5, hidden: int = 128):
        super().__init__()
        self.seq_len = seq_len
        self.rnn = RNNLayer(input_dim, hidden, rnn_type="GRU", bidirectional=True)
        self.head = torch.nn.Linear(hidden, classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        steps, _ = self.rnn(x)
        return self.head(steps.unflatten(1, (self.seq_len, -1)).mean(2))


def gru_inputs(x: torch.Tensor, kind: str, sfreq: int, train_rows) -> torch.Tensor:
    """Turns ``(windows, epochs, channels, time)`` into scaled GRU steps.

    ``"raw"`` cuts the signal into steps of 0.5 s. ``"spectrum"`` gives the log
    power from 0.5 to 30 Hz of every 2 s. Both are scaled with the training part.
    """
    size = sfreq // 2 if kind == "raw" else 2 * sfreq
    steps = x.unflatten(3, (-1, size)).transpose(2, 3)  # epochs, steps, channels
    if kind == "spectrum":
        taper = torch.hann_window(size, device=x.device)
        steps = torch.fft.rfft(steps * taper).abs()[..., 1:61].square().add(1e-3).log()
    elif kind != "raw":
        raise ValueError(f"Unknown GRU input {kind!r}")
    fit = steps[torch.as_tensor(train_rows, device=x.device)]
    dims = (0, 1, 2, 4) if kind == "raw" else (0, 1, 2)
    std, mean = torch.std_mean(fit, dim=dims, keepdim=True)
    return ((steps - mean) / std.clamp_min(1e-6)).flatten(3).flatten(1, 2)


def fit_gru(tuning: dict, x, y, parts, sfreq: int, seed: int) -> tuple:
    """The GRU input and rate with the best validation macro-F1 of this fold.

    Returns:
        The model, its input, validation score, epoch and chosen setting.
    """
    best = None
    for kind in tuning["inputs"]:
        steps = gru_inputs(x, kind, sfreq, parts[0])
        for lr in tuning["learning_rates"]:
            set_seed(seed)
            model = SequenceGRU(steps.shape[2], x.shape[1]).to(x.device)
            value, epoch = train(model, steps, y, parts, tuning, lr, seed)
            if best is None or value > best[2]:
                best = model, steps[parts[2]], value, epoch, f"{kind}, {lr}"
    return best


def run_fold(spec: dict, samples, x, y, subjects, seed: int, fold: int) -> dict:
    """Trains every model on one fold and returns its test predictions."""
    controls = spec["controls"]
    parts = subject_folds(subjects, controls["split"], fold)
    name = spec["reproduction"]["model"].rsplit(".", 1)[1]
    fitted = PORTS[name](spec, samples, x, y, parts, seed)
    out = {
        "y_true": y[parts[2]].cpu().numpy().astype(np.int8),
        "subjects": subjects[parts[2]],
        "sizes": np.array([len(part) for part in parts]),
    }
    for role, (model, value, epoch) in fitted.items():
        out[role] = predict(model, x[parts[2]]).astype(np.int8)
        out[f"{role}_validation"], out[f"{role}_epoch"] = value, epoch
    sfreq = x.shape[3] // 30
    model, steps, value, epoch, chosen = fit_gru(
        spec["baseline"]["training"], x, y, parts, sfreq, seed
    )
    out["gru"] = predict(model, steps).astype(np.int8)
    out["gru_validation"], out["gru_epoch"], out["gru_setting"] = value, epoch, chosen
    return out


def aggregate(spec: dict, folds: dict, commit: str | None, draws: int) -> dict:
    """Pools the folds of each seed and resamples subjects, paired across models.

    ``folds`` maps ``(seed, fold)`` to the output of ``run_fold``. A draw takes
    whole subjects, with every model and seed scored on the same ones.
    """
    controls = spec["controls"]
    seeds = controls["seeds"]
    n_folds = controls["split"]["folds"]
    roles = [k for k in next(iter(folds.values())) if f"{k}_validation" in next(iter(folds.values()))]
    names = sorted({s for part in folds.values() for s in part["subjects"].tolist()})
    counts = {role: np.zeros((len(seeds), len(names), 5, 5), int) for role in roles}
    for (seed, _), part in folds.items():
        for subject in np.unique(part["subjects"]):
            rows = part["subjects"] == subject
            where = seeds.index(seed), names.index(subject)
            for role in roles:
                counts[role][where] += confusion(part["y_true"][rows], part[role][rows], 5)

    rng = np.random.default_rng(0)
    chosen = rng.integers(len(names), size=(draws, len(names)))
    metrics = {}
    for metric in spec["paper"]["metrics"]:
        score, reported = METRICS[metric["name"]], metric["reported_value"]
        point = {role: score(c.sum(1)) for role, c in counts.items()}
        drawn = {role: score(c[:, chosen].sum(2)).mean(0) for role, c in counts.items()}
        interval = lambda v: [round(float(q), 6) for q in np.quantile(v, [0.025, 0.975])]
        gaps = {
            "gap_to_reported": (point["port"].mean() - reported, drawn["port"] - reported)
        }
        for role in roles:
            if role != "port":
                gaps[f"gap_to_{role}"] = (
                    point["port"].mean() - point[role].mean(), drawn["port"] - drawn[role]
                )
        metrics[metric["name"]] = {
            "reported": reported,
            **{
                role: {**_summary(point[role]), "ci_95": interval(drawn[role])}
                for role in roles
            },
            **{
                key: {"value": round(float(value), 6), "ci_95": interval(draw)}
                for key, (value, draw) in gaps.items()
            },
        }
    first = [folds[seeds[0], fold] for fold in range(n_folds)]
    return {
        "paper": spec["paper"],
        "controls": controls,
        "reproduction": spec["reproduction"],
        "baseline": spec["baseline"],
        "training": spec["training"],
        "commit": commit,
        "subjects": len(names),
        "test_epochs": int(sum(part["y_true"].size for part in first)),
        "stage_epochs": counts["port"][0].sum((0, 2)).tolist(),
        "metrics": metrics,
        "stage_f1": {
            role: np.round(class_f1(c.sum(1)).mean(0), 6).tolist()
            for role, c in counts.items()
        },
        "bootstrap": {"draws": draws, "unit": "subject"},
        "mean_validation_f1": {
            role: round(float(np.mean([p[f"{role}_validation"] for p in folds.values()])), 6)
            for role in roles
        },
        "mean_best_epoch": {
            role: round(float(np.mean([p[f"{role}_epoch"] for p in folds.values()])), 1)
            for role in roles
        },
        "gru_settings": dict(
            Counter(str(p["gru_setting"]) for p in folds.values()).most_common()
        ),
    }


def _load_fold(path: Path, key: str) -> dict:
    with np.load(path) as data:
        part = {name: data[name] for name in data.files}
    if str(part.pop("key")) != key:
        raise ValueError(f"{path} comes from another spec or commit. Use a new --output-dir")
    return part


def run(
    spec: dict, data_root: Path, output_dir: Path, device: str = "cpu",
    folds: list[int] | None = None, draws: int = 1000, commit: str | None = None,
) -> dict | None:
    """Runs the missing folds. Returns the result once every fold is there."""
    controls = spec["controls"]
    split, seeds = controls["split"], controls["seeds"]
    if split["strategy"] != "subject_folds":
        raise ValueError("split.strategy must be subject_folds")
    dataset = getattr(pyhealth.datasets, controls["dataset"]["name"])(
        root=str(data_root), **controls["dataset"].get("params", {})
    )
    samples = dataset.set_task(
        getattr(pyhealth.tasks, controls["task"]["name"])(**controls["task"]["params"])
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    key = json.dumps([spec, commit], sort_keys=True)
    path = lambda seed, fold: output_dir / f"seed{seed}_fold{fold}.npz"
    wanted = range(split["folds"]) if folds is None else folds
    todo = [(s, f) for s in seeds for f in wanted if not path(s, f).exists()]
    if todo:
        batches = [(b["signal"], b["label"]) for b in get_dataloader(samples, 64)]
        x, y = (torch.cat(v).to(device) for v in zip(*batches))
        x, subjects = x.float(), _patients(samples)
    for seed, fold in todo:
        part = run_fold(spec, samples, x, y, subjects, seed, fold)
        partial = path(seed, fold).with_suffix(f".{fold}.tmp")
        with partial.open("wb") as file:
            np.savez_compressed(file, key=key, **part)
        partial.replace(path(seed, fold))
        scores = {
            role: round(float(np.mean(part[role] == part["y_true"])), 4)
            for role in part if f"{role}_validation" in part
        }
        print(f"seed {seed} fold {fold}: accuracy {scores}", flush=True)

    every = [(s, f) for s in seeds for f in range(split["folds"])]
    missing = sum(not path(s, f).exists() for s, f in every)
    if missing:
        print(f"{missing} of {len(every)} folds left")
        return None
    result = aggregate(spec, {k: _load_fold(path(*k), key) for k in every}, commit, draws)
    text = json.dumps(result, indent=2, allow_nan=False)
    (output_dir / "result.json").write_text(text)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("spec", type=Path)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--folds", type=int, nargs="*", help="default: all folds")
    parser.add_argument("--commit", help="source revision, if not a Git checkout")
    args = parser.parse_args()
    commit = args.commit or subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=Path(__file__).parent, text=True
    ).strip()
    spec = yaml.safe_load(args.spec.read_text(encoding="utf-8"))
    result = run(
        spec, args.data_root, args.output_dir / args.spec.stem, args.device,
        args.folds, commit=commit,
    )
    if result:
        print(json.dumps(result["metrics"], indent=2))


if __name__ == "__main__":
    main()
