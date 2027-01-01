"""TarDiff on ICU vital signs: train on synthetic, test on real.

Reproduces the evaluation of TarDiff (Deng et al., "TarDiff: Target-Oriented
Diffusion Guidance for Synthetic Electronic Health Record Time Series
Generation", arXiv:2504.17613, 2025) on the paper's two ICU datasets, with
the tasks :class:`~pyhealth.tasks.TarDiffMortalityMIMIC3` and
:class:`~pyhealth.tasks.TarDiffICUStayMIMIC3` (MIMIC-III: 7 vitals, 24 hourly
steps) or :class:`~pyhealth.tasks.TarDiffMortalityEICU` and
:class:`~pyhealth.tasks.TarDiffICUStayEICU` (eICU: 3 vitals, 288 steps of 5
minutes). Each has two targets: in-hospital mortality and an ICU stay longer
than three days.

Steps, for each seed:

1. Split the patients 80/10/10 into training, validation and test sets (the
   paper's ratios; whole patients, so one patient's stays stay together) and
   standardize each channel with the training mean and standard deviation.
2. Train a classifier on the real training set and test it ("real": train
   real, test real).
3. Train TarDiff on the real training set, with the noise schedule of TarDiff's
   official code. The diffusion model is trained once and saved to
   ``--diffusion-checkpoint``, by default a file named after the data and the
   training settings; later seeds and runs with the same settings reuse it.
4. Compute the guidance gradient ``G`` of the step-2 classifier over the
   validation set, the paper's guidance set.
5. Generate as many synthetic series as there are real training series, with
   the real class balance: unguided, and TarDiff-guided at each
   ``--guidance-scales``.
6. TSTR: train a fresh classifier on each synthetic set alone. TSRTR: train on
   the real set plus synthetic series at each ``--ratios`` of its size (the
   paper's 0.2 to 1.0). Every classifier picks its best epoch on the real
   validation set and is scored on the real test set (AUROC, AUPRC).
7. With several guidance scales, ``tardiff_selected`` reports, for each
   setting and seed, the scale whose classifier did best on the validation
   set, so the scale isn't picked on the test set.

The paper's downstream model is TimesNet, which PyHealth doesn't have; this
uses SparcNet. The guidance scales are those of the PTB-XL example, not tuned
for these datasets. Results go to ``<output>/results.json`` and a mean (std)
table is printed.

Usage:
    # MIMIC-III 1.4 (credentialed) or its open demo, from PhysioNet
    python examples/icu/tardiff_icu_tstr.py --dataset mimic3 \\
        --root /data/mimiciii/1.4 --task mortality

    # eICU-CRD 2.0 (credentialed) or its open demo, from PhysioNet
    python examples/icu/tardiff_icu_tstr.py --dataset eicu \\
        --root /data/eicu/2.0 --task icu_stay

    # A few-minute check on generated toy series, no download:
    python examples/icu/tardiff_icu_tstr.py --synthetic --tiny

The demos (about 100 patients for MIMIC-III, 2,500 stays for eICU) are enough
to run the script end to end, not to reproduce the paper's numbers.
"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from pyhealth.datasets import (
    MIMIC3Dataset,
    create_sample_dataset,
    eICUDataset,
    get_dataloader,
)
from pyhealth.models import SparcNet, TarDiff
from pyhealth.tasks import (
    TarDiffICUStayEICU,
    TarDiffICUStayMIMIC3,
    TarDiffMortalityEICU,
    TarDiffMortalityMIMIC3,
)
from pyhealth.trainer import Trainer

SCHEMA = {"input_schema": {"signal": "tensor"}, "output_schema": {"label": "binary"}}

# (dataset class, tables to load, {task name: task class}, channels, length)
DATASETS = {
    "mimic3": (
        MIMIC3Dataset,
        ["chartevents"],
        {"mortality": TarDiffMortalityMIMIC3, "icu_stay": TarDiffICUStayMIMIC3},
        7,
        24,
    ),
    "eicu": (
        eICUDataset,
        ["vitalperiodic"],
        {"mortality": TarDiffMortalityEICU, "icu_stay": TarDiffICUStayEICU},
        3,
        288,
    ),
}

# U-Nets. The series are short (24 or 288 steps), so unlike the PTB-XL
# example there is no deep "paper" net: the length must be divisible by
# 2 ** (levels - 1), and 24 allows three halvings.
UNETS = {
    "small": {
        "base_channels": 32,
        "mults": (1, 2, 2, 2),
        "num_res_blocks": 2,
        "attention_levels": (2,),
        "heads": 4,
    },
    "tiny": {
        "base_channels": 16,
        "mults": (1, 2, 2, 2),
        "num_res_blocks": 1,
        "attention_levels": (2,),
        "heads": 2,
    },
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--dataset", choices=sorted(DATASETS), default="mimic3")
    p.add_argument("--task", choices=["mortality", "icu_stay"], default="mortality")
    p.add_argument("--root", help="MIMIC-III or eICU folder.")
    p.add_argument("--synthetic", action="store_true", help="Use toy series.")
    p.add_argument("--unet", choices=sorted(UNETS), default="small")
    p.add_argument("--tiny", action="store_true", help="Tiny U-Net and short runs.")
    p.add_argument("--output", default="output/tardiff_icu")
    p.add_argument(
        "--cache-dir", default=str(Path.home() / ".cache/pyhealth/tardiff_icu")
    )
    p.add_argument(
        "--diffusion-checkpoint",
        help="Default: a file in <output> named after the data and settings.",
    )
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--iterations", type=int, default=20000, help="Paper: 20,000.")
    p.add_argument("--diffusion-batch-size", type=int, default=256, help="Paper: 256.")
    p.add_argument("--steps", type=int, default=50, help="DDIM sampling steps.")
    p.add_argument("--n-steps", type=int, default=200, help="Official code: 200.")
    p.add_argument("--beta-start", type=float, default=5e-4, help="Official: 5e-4.")
    p.add_argument("--beta-end", type=float, default=0.1, help="Official: 0.1.")
    p.add_argument(
        "--guidance-scales",
        type=float,
        nargs="+",
        default=[300.0, 1000.0, 3000.0],
        help="Official-style guidance scales (tuned on PTB-XL, not here).",
    )
    p.add_argument(
        "--ratios",
        type=float,
        nargs="+",
        default=[0.2, 0.4, 0.6, 0.8, 1.0],
        help="Synthetic-to-real mixing ratios of TSRTR (the paper's).",
    )
    p.add_argument("--epochs", type=int, default=10, help="Classifier epochs.")
    p.add_argument("--batch-size", type=int, default=256, help="Classifier batch.")
    p.add_argument(
        "--device",
        default="cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu",
    )
    args = p.parse_args()
    if not args.synthetic and not args.root:
        p.error("pass --root or --synthetic")
    if args.tiny:
        args.unet = "tiny"
        args.iterations = min(args.iterations, 300)
        args.steps = min(args.steps, 10)
        args.epochs = min(args.epochs, 3)
        args.ratios = args.ratios[-1:]
        args.guidance_scales = args.guidance_scales[:1]
        args.seeds = args.seeds[:1]
    return args


def toy_series(channels, length, n_patients=200, stays=2):
    """Toy ICU series: noisy channels that drift up for the positive class."""
    rng = np.random.default_rng(0)
    t = np.linspace(0.0, 1.0, length)
    samples = []
    for patient in range(n_patients):
        label = patient % 2
        for stay in range(stays):
            offset = rng.uniform(-1, 1, (channels, 1))
            drift = (1.0 if label else -1.0) * 0.5 * t
            x = 80 + 10 * (
                offset + drift + 0.3 * rng.standard_normal((channels, length))
            )
            samples.append(
                {
                    "patient_id": f"p{patient}",
                    "signal": x.astype(np.float32),
                    "label": label,
                }
            )
    return samples


def real_series(args):
    """The task's samples, as raw dicts (physical units)."""
    cls, tables, tasks, _, _ = DATASETS[args.dataset]
    dataset = cls(root=args.root, tables=tables, cache_dir=args.cache_dir)
    processed = dataset.set_task(tasks[args.task]())
    return [
        {
            "patient_id": str(s["patient_id"]),
            "signal": s["signal"].numpy(),
            "label": round(float(s["label"].reshape(-1)[0])),
        }
        for s in processed
    ]


def split_by_patient(samples, seed=0, ratios=(0.8, 0.1, 0.1)):
    """Splits raw samples into train, validation and test, by patient."""
    patients = sorted({s["patient_id"] for s in samples})
    random.Random(seed).shuffle(patients)
    cut1 = int(ratios[0] * len(patients))
    cut2 = cut1 + int(ratios[1] * len(patients))
    part = {p: 0 for p in patients[:cut1]}
    part |= {p: 1 for p in patients[cut1:cut2]}
    part |= {p: 2 for p in patients[cut2:]}
    return tuple([s for s in samples if part[s["patient_id"]] == k] for k in range(3))


def standardize(parts):
    """Standardizes every channel with the training mean and std."""
    train = np.stack([s["signal"] for s in parts[0]])
    mean = train.mean(axis=(0, 2), keepdims=True)[0]
    std = np.maximum(train.std(axis=(0, 2), keepdims=True)[0], 1e-6)
    return tuple(
        [{**s, "signal": ((s["signal"] - mean) / std).astype(np.float32)} for s in part]
        for part in parts
    )


def as_dataset(samples, like=None):
    kwargs = {}
    if like is not None:
        kwargs = {
            "input_processors": like.input_processors,
            "output_processors": like.output_processors,
        }
    return create_sample_dataset(samples=samples, **SCHEMA, **kwargs)


def raw_samples(dataset, prefix):
    """Processed samples back to raw dicts, to mix with synthetic ones."""
    return [
        {
            "patient_id": f"{prefix}-{s['patient_id']}",
            "signal": s["signal"].numpy(),
            "label": round(float(s["label"].reshape(-1)[0])),
        }
        for s in dataset
    ]


def fit_and_test(train, val_loader, test_loader, args, seed):
    """Trains SparcNet on ``train``; scores it on the real val and test sets."""
    torch.manual_seed(seed)
    model = SparcNet(train)
    trainer = Trainer(
        model, metrics=["roc_auc", "pr_auc"], device=args.device, enable_logging=False
    )
    trainer.train(
        get_dataloader(train, args.batch_size, shuffle=True, seed=seed),
        val_dataloader=val_loader,
        epochs=args.epochs,
        monitor="roc_auc",
    )
    scores = trainer.evaluate(test_loader)
    return model, {
        "roc_auc": scores["roc_auc"],
        "pr_auc": scores["pr_auc"],
        "val_roc_auc": trainer.evaluate(val_loader)["roc_auc"],
    }


def checkpoint_name(args):
    """Names the diffusion checkpoint after everything that changes it."""
    data = "toy" if args.synthetic else f"{args.dataset}-{args.task}"
    return (
        f"tardiff-{data}-{args.unet}-T{args.n_steps}"
        f"-{args.beta_start:g}-{args.beta_end:g}"
        f"-it{args.iterations}-bs{args.diffusion_batch_size}.pt"
    )


def diffusion_model(train, args):
    model = TarDiff(
        train,
        **UNETS[args.unet],
        n_steps=args.n_steps,
        beta_start=args.beta_start,
        beta_end=args.beta_end,
        beta_schedule="scaled_linear",
        prediction="v",
    ).to(args.device)
    path = Path(args.diffusion_checkpoint or Path(args.output) / checkpoint_name(args))
    if path.exists():
        model.load_model(str(path))
        print(f"Loaded the diffusion model from {path}")
        return model
    torch.manual_seed(0)
    loader = get_dataloader(train, args.diffusion_batch_size, shuffle=True, seed=0)
    losses = model.train_model(loader, iterations=args.iterations, progress=True)
    model.save_model(str(path))
    print(
        f"Trained the diffusion model (final loss {np.mean(losses[-100:]):.4f}); "
        f"saved to {path}"
    )
    return model


def generate(diffusion, labels, args, seed, name, kwargs, batch_size=256):
    """``diffusion.generate`` one batch at a time, with a progress bar."""
    gen = torch.Generator(device=args.device).manual_seed(seed)
    chunks = [
        diffusion.generate(
            labels[i : i + batch_size],
            steps=args.steps,
            batch_size=batch_size,
            generator=gen,
            **kwargs,
        )
        for i in tqdm(range(0, len(labels), batch_size), desc=f"Generating {name}")
    ]
    return {key: torch.cat([c[key] for c in chunks]) for key in ("signal", "label")}


def add_selected(scores, scales):
    """Adds ``tardiff_selected/*``: each setting at its best-validation scale."""
    settings = {k.split("/", 1)[1] for k in scores if k.startswith("tardiff_w")}
    for setting in settings:
        best = max(
            scales, key=lambda w: scores[f"tardiff_w{w:g}/{setting}"]["val_roc_auc"]
        )
        scores[f"tardiff_selected/{setting}"] = {
            **scores[f"tardiff_w{best:g}/{setting}"],
            "guidance_scale": best,
        }


def summarize(results):
    keys = sorted({k for run in results for k in run["scores"]})
    print(f"\n{'setting':28s} {'AUROC':>16s} {'AUPRC':>16s}")
    for key in keys:
        cells = []
        for metric in ("roc_auc", "pr_auc"):
            v = np.array([run["scores"][key][metric] for run in results])
            cells.append(f"{v.mean():.4f} ({v.std():.4f})")
        print(f"{key:28s} {cells[0]:>16s} {cells[1]:>16s}")


def main():
    args = parse_args()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    _, _, _, channels, length = DATASETS[args.dataset]
    samples = toy_series(channels, length) if args.synthetic else real_series(args)
    parts = standardize(split_by_patient(samples))
    train = as_dataset(parts[0])
    val = as_dataset(parts[1], train)
    test = as_dataset(parts[2], train)
    print(f"Series: {len(train)} train, {len(val)} val, {len(test)} test")
    val_loader = get_dataloader(val, args.batch_size)
    test_loader = get_dataloader(test, args.batch_size)
    real = raw_samples(train, "real")
    real_labels = [s["label"] for s in real]
    diffusion = diffusion_model(train, args)

    results = []
    for seed in args.seeds:
        random.seed(seed)
        np.random.seed(seed)
        guide, real_scores = fit_and_test(train, val_loader, test_loader, args, seed)
        scores = {"real": real_scores}
        G = TarDiff.guidance_gradient(guide, val_loader)
        labels = diffusion.class_indices(random.sample(real_labels, len(real_labels)))
        methods = {"unguided": {}}
        for w in args.guidance_scales:
            methods[f"tardiff_w{w:g}"] = {
                "guide": guide,
                "guidance": G,
                "guidance_scale": w,
                "guide_on_x0": True,
                "cosine": True,
            }
        for name, kwargs in methods.items():
            generated = generate(diffusion, labels, args, seed, name, kwargs)
            synthetic = diffusion.to_samples(generated, prefix=f"{name}-{seed}")
            _, scores[f"{name}/tstr"] = fit_and_test(
                as_dataset(synthetic, train), val_loader, test_loader, args, seed
            )
            for r in args.ratios:
                mixed = real + synthetic[: int(r * len(real))]
                _, scores[f"{name}/tsrtr_{r:g}"] = fit_and_test(
                    as_dataset(mixed, train), val_loader, test_loader, args, seed
                )
        add_selected(scores, args.guidance_scales)
        results.append({"seed": seed, "scores": scores})
        (out / "results.json").write_text(
            json.dumps({"args": vars(args), "results": results}, indent=2)
        )
        print(f"seed {seed}: {json.dumps(scores)}")
    summarize(results)


if __name__ == "__main__":
    main()
