"""wav2sleep on MESA: full pipeline and three ablations.

Authors: Tejaswi Tripathi (tejaswi7), Jason Fu (jfu35) and Harshil
    Koyyalamudy (hk57), University of Illinois Urbana-Champaign

Reproduces part of wav2sleep (Carter and Tarassenko, ML4H 2024,
https://proceedings.mlr.press/v259/carter25a.html) with PyHealth:
:class:`~pyhealth.datasets.NSRRSleepDataset` loads the NSRR MESA Sleep nights,
:class:`~pyhealth.tasks.MultiSignalSleepStaging` turns each night into ECG,
PPG, ABD and THX inputs and four-class labels (wake, light, deep, REM), and
:class:`~pyhealth.models.Wav2Sleep` is trained with PyHealth's
:class:`~pyhealth.trainer.Trainer` and scored with Cohen's kappa and
accuracy on each signal subset.

Experiments (``--experiment``), none of which are in the paper:

``masking``
    How to choose the signals masked in training. ``fixed`` uses the paper's
    hand-picked probabilities (ABD/THX 0.7, ECG 0.5, PPG 0.1); ``subset``
    keeps a uniformly random non-empty subset; ``increasing`` ramps the
    paper's probabilities up from 0 over the first half of the ``--epochs``
    budget (early stopping can end training before the ramp finishes);
    ``none`` turns masking off. Each model is scored on every input set, to
    see whether the paper's ECG-only vs PPG-only trade-off comes from its
    choice of probabilities.
``corruption``
    Robustness of the ``fixed`` model to test-time corruption of the ECG:
    Gaussian noise (0.5 and 1.0 standard deviations; signals are z-scored),
    flat-line segments and late-night dropout. Both act on the padded
    ``--max-epochs`` window (1200 epochs, 10 hours, on real data), not on
    each night's recorded length. Flat-line zeroes a uniformly random 25% of
    the window's 5-minute blocks, so on average 25% of each night's recorded
    epochs (blocks that fall in the padding change nothing). Dropout zeroes
    the ECG from the middle of the window, i.e. after the first 5 hours,
    which for a typical 8-hour night is its last 3 hours. Scored on ECG
    alone and on all signals, to see whether the other signals make up for a
    bad ECG.
``fraction``
    Data efficiency: models trained on 10%, 25%, 50% and 100% of the
    training nights, jointly on all signals (``fixed`` masking) and on ECG
    alone, both scored on ECG alone, to see whether joint training helps
    more when data is scarce. The ECG-only model is trained and validated
    only on nights that recorded ECG. Each model keeps its best validation
    kappa on its own inputs (all signals for the joint model, ECG for the
    ECG-only model), which favours the ECG-only model on ECG.

Data: MESA Sleep from the National Sleep Research Resource
(https://sleepdata.org/datasets/mesa), which needs an approved NSRR data
use agreement. ``--root`` is the ``mesa`` folder holding
``polysomnography/edfs/`` and
``polysomnography/annotations-events-profusion/``.
Keep ``--root``, ``--cache-dir`` and ``--out`` on local, access-controlled
storage; the results file holds only aggregate scores. Without ``--root``,
the script writes small synthetic nights (signals whose frequencies depend
on the sleep stage) to a temporary folder and runs the same pipeline on them
in a few minutes (about 2 with a GPU, about 5 on a CPU).

Setup: 70/10/20 split by participant (``--seed``), AdamW (learning rate
1e-3, weight decay 1e-2), gradient clipping at 1.0, batch size 2 (the
most that fits a 16 GB GPU; the paper uses 16), best validation kappa kept
with early stopping. The paper trains on seven NSRR cohorts (about 10,000
nights) for about 30 epochs; here a few hundred MESA nights on one GPU
(``--max-nights``) keep each run under an hour.

Run::

    # Synthetic data, all experiments:
    python examples/mesa_sleep_staging_wav2sleep.py --experiment all

    # Real MESA, 500 nights:
    python examples/mesa_sleep_staging_wav2sleep.py --root /data/nsrr/mesa \\
        --cache-dir /data/pyhealth-cache --out /data/w2s-results \\
        --max-nights 500 --experiment all --device cuda

Results on MESA (``--max-nights 500 --seed 0``). They were produced with an
earlier version of this script that read the NSRR-harmonized
(``*-nsrr.xml``) stage annotations instead of the profusion files that
``NSRRSleepDataset`` indexes; the task's preprocessing and the model are
unchanged. 350/49/101 training,
validation and test nights, one RTX 5070 Ti, 2 h 19 min for every
experiment. Cohen's kappa over the 117,893 scored test epochs (accuracy in
brackets); all 101 test nights have all four signals. Each number is one
training run; the ``fixed`` setting was trained twice (masking and
fraction experiments) and its ECG-only kappa differed by 0.013, so gaps of
that size are noise.

Masking schedule, scored on each input set::

    masking     all           ECG           PPG           ECG+THX       ABD+THX
    fixed       0.662 (.786)  0.280 (.577)  0.643 (.774)  0.448 (.668)  0.469 (.680)
    subset      0.657 (.782)  0.273 (.570)  0.593 (.743)  0.604 (.750)  0.627 (.764)
    increasing  0.698 (.808)  0.279 (.576)  0.646 (.774)  0.544 (.725)  0.628 (.770)
    none        0.739 (.835)  0.031 (.406)  0.503 (.692)  0.624 (.763)  0.710 (.817)

- With the paper's ``fixed`` masking, PPG alone reaches kappa 0.643, below
  the paper's 0.742 on MESA, which trained on about 10,000 nights from
  seven cohorts with batch size 16 (here: 350 nights, batch size 2).
- Masking matters for single cardiac signals, as the paper reports: with
  ``none``, ECG alone collapses (0.031) and PPG alone drops to 0.503.
  Without masking the model is best when all signals are present (0.739),
  and, unexpectedly, on the respiratory pair (0.710).
- The choice of probabilities trades one input set for another. Uniform
  ``subset`` masking raises the respiratory sets (ECG+THX 0.448 to 0.604,
  ABD+THX 0.469 to 0.627) but lowers PPG alone (0.643 to 0.593).
  ``increasing`` masking matches ``fixed`` on the cardiac signals and is
  better on every other set, including all signals (0.698).

Test-time corruption of the ECG (``fixed`` model)::

    corruption              ECG alone      all signals
    clean                   0.280 (0.577)  0.662 (0.786)
    noise, 0.5 SD           0.281 (0.577)  0.662 (0.786)
    noise, 1.0 SD           0.277 (0.575)  0.662 (0.786)
    flat-line, 25% window   0.259 (0.565)  0.662 (0.786)
    ECG lost after 5 h      0.144 (0.497)  0.662 (0.786)

- Losing the ECG after the first 5 hours halves ECG-only kappa. With all
  signals, kappa and accuracy are unchanged to three decimals under every
  corruption, so the fused model barely relies on the ECG when PPG is
  present.
- Additive noise barely changes ECG-only kappa, perhaps because the
  encoder relies on slow, heart-rate-like features that noise leaves
  intact; we did not test this.

Training-data fraction, both models scored on ECG alone::

    nights   joint model (fixed masking)   ECG-only model
     35      0.121 (0.490)                 0.392 (0.643)
     88      0.000 (0.382)                 0.395 (0.644)
    175      0.273 (0.577)                 0.536 (0.711)
    350      0.293 (0.587)                 0.642 (0.776)

- On MESA alone, joint training does not help the ECG at any data size:
  a model trained only on ECG beats the joint model's ECG-only score at
  every fraction, and its 0.642 at 350 nights is more than twice the
  joint model's. With the paper's probabilities the ECG is the only signal
  left in under 4% of training samples (ECG kept 0.5, PPG masked 0.1, ABD
  and THX masked 0.7 each, plus half of the all-masked fallbacks), and
  almost every MESA night has PPG (all 101 test nights do), so the joint
  model learns to lean on PPG. The paper's ECG gains likely come from
  cohorts such as SHHS, where ECG is the only cardiac signal; this ablation
  suggests that pooling cohorts with different signals, not masking by
  itself, drives them.
- At 88 nights the joint model's ECG-only predictions fall to a single
  class (kappa 0.0, no better than chance).
"""

import argparse
import json
import logging
import math
import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score

from pyhealth.datasets import NSRRSleepDataset, PatientSplit, get_dataloader
from pyhealth.models import Wav2Sleep
from pyhealth.tasks import MultiSignalSleepStaging
from pyhealth.trainer import Trainer

logger = logging.getLogger(__name__)

SIGNALS = ("ecg", "ppg", "abd", "thx")
EVAL_SETS = {
    "all": SIGNALS,
    "ecg": ("ecg",),
    "ppg": ("ppg",),
    "ecg+thx": ("ecg", "thx"),
    "abd+thx": ("abd", "thx"),
}


_HEART = {0: 1.30, 1: 1.15, 2: 1.05, 3: 0.95, 4: 1.20}
_BREATH = {0: 0.30, 1: 0.27, 2: 0.25, 3: 0.22, 4: 0.33}
_PROFUSION = {0: 0, 1: 1, 2: 2, 3: 3, 4: 5}
_RATES = {"EKG": 256, "Pleth": 256, "Thor": 32, "Abdo": 32}


def _write_edf(path: Path, signals: dict[str, np.ndarray]) -> None:
    """Writes a minimal EDF (1 s records, physical = digital / 1000)."""
    names = list(signals)
    n_records = len(signals[names[0]]) // _RATES[names[0]]
    ns = len(names)

    def fields(values, width):
        return "".join(str(v)[:width].ljust(width) for v in values)

    header = (
        "0".ljust(8)
        + "synthetic".ljust(160)
        + "01.01.85"
        + "22.00.00"
        + str(256 * (ns + 1)).ljust(8)
        + "".ljust(44)
        + str(n_records).ljust(8)
        + "1".ljust(8)
        + str(ns).ljust(4)
        + fields(names, 16)
        + fields([""] * ns, 80)
        + fields(["mV"] * ns, 8)
        + fields([-32.768] * ns, 8)
        + fields([32.767] * ns, 8)
        + fields([-32768] * ns, 8)
        + fields([32767] * ns, 8)
        + fields([""] * ns, 80)
        + fields([_RATES[n] for n in names], 8)
        + fields([""] * ns, 32)
    )
    channels = [
        np.clip(np.round(signals[n] * 1000), -32768, 32767)
        .astype("<i2")
        .reshape(n_records, _RATES[n])
        for n in names
    ]
    records = np.concatenate(channels, axis=1)
    with open(path, "wb") as f:
        f.write(header.encode("latin-1"))
        f.write(records.tobytes())


def write_synthetic_mesa(root: Path, n_nights: int, n_epochs: int, seed: int) -> None:
    """Writes ``n_nights`` synthetic nights in the NSRR MESA folder layout.

    Stages follow a random walk; within each epoch the ECG and PPG oscillate
    at the stage's heart rate and THX and ABD at its breathing rate, with
    noise. Some nights lack PPG, as in NSRR cohorts such as SHHS.
    """
    rng = np.random.default_rng(seed)
    edf_dir = root / "polysomnography" / "edfs"
    xml_dir = root / "polysomnography" / "annotations-events-profusion"
    edf_dir.mkdir(parents=True, exist_ok=True)
    xml_dir.mkdir(parents=True, exist_ok=True)
    for night in range(1, n_nights + 1):
        stages = [0]
        for _ in range(n_epochs - 1):
            step = rng.choice([-1, 0, 0, 0, 1])
            stages.append(int(np.clip(stages[-1] + step, 0, 4)))
        signals = {}
        for channel, rate in _RATES.items():
            freqs = _BREATH if channel in ("Thor", "Abdo") else _HEART
            f = np.repeat([freqs[s] for s in stages], 30 * rate)
            phase = 2 * np.pi * np.cumsum(f) / rate + rng.uniform(0, 2 * np.pi)
            noise = rng.standard_normal(len(f))
            signals[channel] = np.sin(phase) + 0.5 * noise
        if night % 4 == 0:
            del signals["Pleth"]
        name = f"mesa-sleep-{night:04d}"
        _write_edf(edf_dir / f"{name}.edf", signals)
        codes = "".join(f"<SleepStage>{_PROFUSION[s]}</SleepStage>" for s in stages)
        (xml_dir / f"{name}-profusion.xml").write_text(
            '<?xml version="1.0" encoding="UTF-8"?><CMPStudyConfig>'
            f"<EpochLength>30</EpochLength><SleepStages>{codes}</SleepStages>"
            "</CMPStudyConfig>"
        )


def build_index(root: Path, index_dir: Path, max_nights: int | None, seed: int) -> Path:
    """Writes a MESA metadata CSV for at most ``max_nights`` nights.

    ``NSRRSleepDataset`` reads ``nsrr-mesa-pyhealth.csv`` from its root and the
    files it names by absolute path, so a folder holding a CSV with fewer rows
    loads a subset of the nights without copying any data.
    """
    root = root.resolve()
    csv = root / "nsrr-mesa-pyhealth.csv"
    if not csv.exists():
        NSRRSleepDataset.prepare_metadata(str(root), "mesa")
    df = pd.read_csv(csv, dtype=str)
    if max_nights is not None and max_nights < len(df):
        df = df.sample(n=max_nights, random_state=seed).sort_values("signal_file")
    index_dir.mkdir(parents=True, exist_ok=True)
    index_csv = index_dir / "nsrr-mesa-pyhealth.csv"
    if not index_csv.exists() or not pd.read_csv(index_csv, dtype=str).equals(
        df.reset_index(drop=True)
    ):
        df.to_csv(index_csv, index=False)
    return index_dir


def load_samples(args, root: Path):
    """Runs the dataset and task, returning train, validation and test sets."""
    index = build_index(root, args.out / "index", args.max_nights, args.seed)
    dataset = NSRRSleepDataset(
        root=str(index),
        cohort="mesa",
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
    )
    task = MultiSignalSleepStaging(
        signals=SIGNALS,
        samples_per_epoch=args.samples_per_epoch,
        max_epochs=args.max_epochs,
    )
    return dataset.set_task(
        task,
        num_workers=args.num_workers,
        split=PatientSplit(ratios=(0.7, 0.1, 0.2), seed=args.seed),
    )


class IncreasingMaskWav2Sleep(Wav2Sleep):
    """Wav2Sleep whose masking probabilities ramp up from 0.

    The probabilities grow linearly to the paper's values over
    ``ramp_steps`` training steps, so the model first learns from all
    available signals, then increasingly from subsets.
    """

    def __init__(self, *args, ramp_steps: int = 1000, **kwargs):
        super().__init__(*args, **kwargs)
        self.target_probs = dict(self.mask_probs)
        self.ramp_steps = ramp_steps
        self.step = 0

    def forward(self, **kwargs):
        if self.training:
            scale = min(1.0, self.step / self.ramp_steps)
            self.mask_probs = {k: p * scale for k, p in self.target_probs.items()}
            self.step += 1
        return super().forward(**kwargs)


class SingleSignalWav2Sleep(Wav2Sleep):
    """Wav2Sleep that only ever sees ``signal``: a single-signal baseline.

    Every night it is trained or validated on must have ``signal``; use
    :func:`with_signal` to keep only those nights.
    """

    def __init__(self, *args, signal: str = "ecg", **kwargs):
        super().__init__(*args, masking="none", **kwargs)
        self.signal = signal

    def forward(self, **kwargs):
        kwargs.setdefault("use_signals", [self.signal])
        return super().forward(**kwargs)


def with_signal(dataset, signal: str):
    """Returns the nights of ``dataset`` in which ``signal`` was recorded."""
    keep = [i for i in range(len(dataset)) if torch.isfinite(dataset[i][signal]).any()]
    if len(keep) < len(dataset):
        logger.info("%d of %d nights have %s", len(keep), len(dataset), signal)
    return dataset.subset(keep)


def train(args, train_ds, val_ds, model_cls=Wav2Sleep, **model_kwargs):
    """Trains one model with PyHealth's Trainer and returns it."""
    torch.manual_seed(args.seed)
    model = model_cls(dataset=train_ds, **model_kwargs)
    trainer = Trainer(
        model=model,
        metrics=["accuracy", "cohen_kappa"],
        device=args.device,
        enable_logging=False,
    )
    trainer.train(
        train_dataloader=get_dataloader(
            train_ds, batch_size=args.batch_size, shuffle=True, seed=args.seed
        ),
        val_dataloader=get_dataloader(val_ds, batch_size=args.batch_size),
        epochs=args.epochs,
        optimizer_class=torch.optim.AdamW,
        optimizer_params={"lr": args.lr},
        weight_decay=1e-2,
        max_grad_norm=1.0,
        monitor="cohen_kappa",
        patience=args.patience,
    )
    return trainer.model


def corrupt(batch: dict, kind: str | None, signal: str, rng: torch.Generator):
    """Returns a copy of ``batch`` with ``signal`` corrupted at test time.

    ``flatline`` and ``dropout_after_window_middle`` act on the padded epoch
    axis, not on each night's recorded length (see the module docstring).
    """
    if kind is None:
        return batch
    batch = dict(batch)
    original = batch[signal]
    x = original.clone()
    n_epochs = x.shape[1]
    if kind.startswith("noise"):
        sigma = float(kind.split("_")[1])
        x = x + sigma * torch.randn(x.shape, generator=rng)
    elif kind == "flatline":
        block = 10
        n_blocks = math.ceil(n_epochs / block)
        for b in range(len(x)):
            chosen = torch.randperm(n_blocks, generator=rng)[: n_blocks // 4]
            for c in chosen.tolist():
                x[b, c * block : (c + 1) * block] = 0.0
    elif kind == "dropout_after_window_middle":
        x[:, n_epochs // 2 :] = 0.0
    else:
        raise ValueError(f"Unknown corruption {kind!r}.")
    recorded = torch.isfinite(original).flatten(1).any(1)
    batch[signal] = torch.where(recorded[:, None, None], x, original)
    return batch


@torch.no_grad()
def evaluate(model, dataset, args, use_signals, corruption=None, signal="ecg"):
    """Scores the model on ``dataset`` using only ``use_signals``.

    Nights that have none of ``use_signals`` are skipped, as in the paper's
    per-input-set evaluation.
    """
    model.eval()
    rng = torch.Generator().manual_seed(args.seed)
    y_true, y_pred = [], []
    for batch in get_dataloader(dataset, batch_size=args.batch_size):
        present = torch.stack(
            [torch.isfinite(batch[s]).flatten(1).any(1) for s in use_signals], 1
        ).any(1)
        if not present.any():
            continue
        batch = {
            k: v[present] if isinstance(v, torch.Tensor) else v
            for k, v in batch.items()
        }
        batch = corrupt(batch, corruption, signal, rng)
        out = model(**batch, use_signals=list(use_signals))
        y_true.append(out["y_true"].cpu().numpy())
        y_pred.append(out["y_prob"].argmax(1).cpu().numpy())
    if not y_true:
        return {"kappa": None, "accuracy": None, "n_epochs": 0}
    y_true, y_pred = np.concatenate(y_true), np.concatenate(y_pred)
    return {
        "kappa": round(float(cohen_kappa_score(y_true, y_pred)), 3),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 3),
        "n_epochs": len(y_true),
    }


def score_all_sets(model, test_ds, args):
    return {name: evaluate(model, test_ds, args, s) for name, s in EVAL_SETS.items()}


def masking_experiment(args, train_ds, val_ds, test_ds, results):
    steps = args.epochs * math.ceil(len(train_ds) / args.batch_size)
    for name in ("fixed", "subset", "increasing", "none"):
        logger.info("masking: %s", name)
        if name == "increasing":
            model = train(
                args, train_ds, val_ds, IncreasingMaskWav2Sleep, ramp_steps=steps // 2
            )
        else:
            model = train(args, train_ds, val_ds, masking=name)
        results["masking"][name] = score_all_sets(model, test_ds, args)
        if name == "fixed":
            torch.save(
                {"config": _run_config(args), "state_dict": model.state_dict()},
                args.out / "wav2sleep_fixed.pt",
            )
        _save(args, results)


def _run_config(args) -> dict:
    """The settings a saved model depends on, to check before reusing it."""
    return {
        "root": str(args.root),
        "max_nights": args.max_nights,
        "seed": args.seed,
        "samples_per_epoch": args.samples_per_epoch,
        "max_epochs": args.max_epochs,
        "epochs": args.epochs,
        "patience": args.patience,
        "batch_size": args.batch_size,
        "lr": args.lr,
    }


def corruption_experiment(args, train_ds, val_ds, test_ds, results):
    model = Wav2Sleep(dataset=train_ds)
    checkpoint = args.out / "wav2sleep_fixed.pt"
    saved = torch.load(checkpoint, map_location="cpu") if checkpoint.exists() else None
    if saved is not None and saved.get("config") == _run_config(args):
        logger.info("corruption: reusing the model saved in %s", checkpoint)
        model.load_state_dict(saved["state_dict"])
        model.to(args.device)
    else:
        if saved is not None:
            logger.warning(
                "%s was trained with other settings; training a new model.",
                checkpoint,
            )
        model = train(args, train_ds, val_ds)
    for kind in (
        None,
        "noise_0.5",
        "noise_1.0",
        "flatline",
        "dropout_after_window_middle",
    ):
        logger.info("corruption: %s", kind)
        results["corruption"][kind or "clean"] = {
            name: evaluate(model, test_ds, args, EVAL_SETS[name], kind)
            for name in ("ecg", "all")
        }
        _save(args, results)


def fraction_experiment(args, train_ds, val_ds, test_ds, results):
    rng = np.random.default_rng(args.seed)
    order = rng.permutation(len(train_ds))
    for fraction in (0.1, 0.25, 0.5, 1.0):
        n = max(2, round(fraction * len(train_ds)))
        subset = train_ds.subset(sorted(order[:n].tolist()))
        logger.info("fraction %.2f: %d nights", fraction, n)
        joint = train(args, subset, val_ds)
        single = train(
            args,
            with_signal(subset, "ecg"),
            with_signal(val_ds, "ecg"),
            SingleSignalWav2Sleep,
            signal="ecg",
        )
        results["fraction"][str(fraction)] = {
            "n_train_nights": n,
            "joint_on_ecg": evaluate(joint, test_ds, args, ("ecg",)),
            "ecg_only_on_ecg": evaluate(single, test_ds, args, ("ecg",)),
        }
        _save(args, results)


def _save(args, results):
    (args.out / "results.json").write_text(json.dumps(results, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", type=Path, default=None, help="NSRR mesa folder")
    parser.add_argument("--out", type=Path, default=Path("wav2sleep_mesa_results"))
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument(
        "--experiment",
        choices=("masking", "corruption", "fraction", "all"),
        default="all",
    )
    parser.add_argument("--max-nights", type=int, default=None)
    parser.add_argument(
        "--prepare-only",
        action="store_true",
        help="only run the dataset and task, filling the cache",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    args.out.mkdir(parents=True, exist_ok=True)
    tmp = None
    if args.root is None:
        tmp = Path(tempfile.mkdtemp(prefix="synthetic_mesa_"))
        write_synthetic_mesa(tmp, n_nights=40, n_epochs=32, seed=args.seed)
        root = tmp
        args.samples_per_epoch = {"ecg": 128, "ppg": 128, "abd": 32, "thx": 32}
        args.max_epochs = 32
        args.epochs = min(args.epochs, 8)
        args.cache_dir = args.cache_dir or tmp / "cache"
    else:
        root = args.root
        args.samples_per_epoch = None
        args.max_epochs = 1200

    start = time.time()
    train_ds, val_ds, test_ds = load_samples(args, root)
    logger.info(
        "nights: %d train, %d val, %d test", len(train_ds), len(val_ds), len(test_ds)
    )
    if args.prepare_only:
        return
    results = {
        "data": "synthetic" if tmp else "MESA",
        "nights": {"train": len(train_ds), "val": len(val_ds), "test": len(test_ds)},
        "masking": {},
        "corruption": {},
        "fraction": {},
    }
    if args.experiment in ("masking", "all"):
        masking_experiment(args, train_ds, val_ds, test_ds, results)
    if args.experiment in ("corruption", "all"):
        corruption_experiment(args, train_ds, val_ds, test_ds, results)
    if args.experiment in ("fraction", "all"):
        fraction_experiment(args, train_ds, val_ds, test_ds, results)
    results["minutes"] = round((time.time() - start) / 60, 1)
    _save(args, results)
    print(json.dumps(results, indent=2))
    if tmp is not None:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
