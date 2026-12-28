"""Train a separate RNN_V2 on each of the five eICU-CRD YAIB tasks.

Run from the repository root with PyHealth and its dependencies installed::

    .venv/Scripts/python.exe -B examples/yaib_eicu_rnn_v2.py
    .venv/Scripts/python.exe -B examples/yaib_eicu_rnn_v2.py --check

The default root is D:/dataset/physionet.org/files/eicu-crd/2.0, the local
eICU-CRD installation. Override it with --root on other machines.
The root must contain the eICU-CRD CSV files (e.g. vitalPeriodic.csv.gz).
Development mode uses fewer patients; some task cohorts or splits may be too
small.
This is a training example using PyHealth's YAIB task definitions, not a
reproduction of the original benchmark's tuning and cross-validation protocol.
"""

import argparse
import gc
import json
import math
import os
from datetime import datetime
from pathlib import Path

# Bound native thread pools before importing numerical libraries. Windows
# preprocessing workers inherit these limits instead of each using 32 threads.
for variable in ("POLARS_MAX_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(variable, "4")

import torch

from pyhealth.datasets import PatientSplit, eICUDataset, get_dataloader
from pyhealth.models import RNN_V2
from pyhealth.tasks import (
    YAIBAKIEICU,
    YAIBKidneyFunctionEICU,
    YAIBLengthOfStayEICU,
    YAIBMortalityEICU,
    YAIBSepsisEICU,
)
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed
from pyhealth.views import JaggedView

TASKS = {
    "mortality": YAIBMortalityEICU,
    "kidney_function": YAIBKidneyFunctionEICU,
    "length_of_stay": YAIBLengthOfStayEICU,
    "aki": YAIBAKIEICU,
    "sepsis": YAIBSepsisEICU,
}
REPO_ROOT = Path(__file__).resolve().parents[1]
# Union of tables required by the five tasks, with their files; the patient
# table is added automatically by eICUDataset.
FILES = {
    "lab": "lab",
    "vitalperiodic": "vitalPeriodic",
    "vitalaperiodic": "vitalAperiodic",
    "intakeoutput": "intakeOutput",
    "respiratorycharting": "respiratoryCharting",
    "nursecharting": "nurseCharting",
    "infusiondrug": "infusionDrug",
    "medication": "medication",
    "respiratorycare": "respiratoryCare",
}
TABLES = list(FILES)


def preflight(args, parser):
    """Check source files and exercise the chosen device before preprocessing."""
    args.root = str(Path(args.root).expanduser().resolve())
    missing = [
        str(Path(args.root) / f"{name}.csv.gz")
        for name in ["patient", *FILES.values()]
        if not any(
            (Path(args.root) / f"{name}{suffix}").is_file()
            for suffix in (".csv.gz", ".csv")
        )
    ]
    if missing:
        parser.error("Missing eICU-CRD files:\n" + "\n".join(missing))
    args.device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    # PyTorch uses the cuda device API for AMD ROCm too. Check an actual RNN
    # forward/backward pass, rather than relying only on device discovery.
    try:
        device = torch.device(args.device)
        rnn_class = getattr(torch.nn, args.rnn_type)
        probe = rnn_class(args.embedding_dim, args.hidden_dim, batch_first=True).to(device)
        values = torch.zeros(2, 25, args.embedding_dim, device=device)
        probe(values)[0].square().mean().backward()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            print(f"GPU: {torch.cuda.get_device_name(device)} (HIP {torch.version.hip})")
        del probe, values
    except (RuntimeError, ValueError, AssertionError) as error:
        parser.error(f"Device preflight failed for {args.device}: {error}")
    print(f"Data: {args.root}\nCache: {args.cache_dir}\nOutput: {args.output_dir}")
    print(
        f"Device: {args.device}; preprocessing workers: {args.num_workers}; "
        f"PyTorch CPU threads: {args.cpu_threads}; batch size: {args.batch_size}",
        flush=True,
    )


def run_task(base_dataset, name, args, output_dir):
    """Fit preprocessing on training patients, train, and evaluate once."""
    set_seed(args.seed)
    task = TASKS[name]()
    # Split before fitting imputation/normalization statistics. Cohorts differ
    # between tasks, so the same seed need not assign shared patients identically.
    train_data, val_data, test_data = base_dataset.set_task(
        task,
        view=JaggedView(),
        split=PatientSplit(ratios=(0.8, 0.1, 0.1), seed=args.seed),
        num_workers=args.num_workers,
    )
    sizes = {"train": len(train_data), "validation": len(val_data), "test": len(test_data)}
    print(f"\n{name}: {sizes}", flush=True)
    if not all(sizes.values()):
        raise ValueError(
            f"{name} has an empty split: {sizes}. Use more patients (omit --dev)."
        )
    train_loader = get_dataloader(
        train_data, batch_size=args.batch_size, shuffle=True, seed=args.seed
    )
    val_loader = get_dataloader(val_data, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(test_data, batch_size=args.batch_size, shuffle=False)

    # All tasks share hourly numeric dynamics, encoded by an RNN, and static
    # demographics (a single level, one record per stay), passed on as their
    # embedding to every hour's prediction. The model infers the label mode,
    # including packed hourly labels for LOS, AKI, and sepsis. Unidirectional
    # states prevent future-hour leakage.
    model = RNN_V2(
        dataset=train_data,
        embedding_dim={
            "dynamic": [{"values": args.embedding_dim}],
            "static": [{"values": args.embedding_dim, "tokens": [4]}],
        },
        hidden_dim=args.hidden_dim,
        rnn_type=args.rnn_type,
        dropout=0.3,
        bidirectional=False,
        mask="concat",
    )
    metrics = (
        ["roc_auc", "pr_auc", "accuracy", "f1"]
        if model.mode in ("binary", "timeseries_binary")
        else ["mae", "mse"]
    )
    trainer = Trainer(
        model=model,
        metrics=metrics,
        device=args.device,
        output_path=str(output_dir),
        exp_name=name,
    )
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="loss",
        monitor_criterion="min",
        load_best_model_at_last=True,
        max_grad_norm=5.0,
    )
    # Time-series metrics pool valid hourly labels across stays. Kidney MAE
    # is in mg/dL; remaining-length-of-stay MAE is in hours.
    scores = {key: float(value) for key, value in trainer.evaluate(test_loader).items()}
    print(f"{name} test metrics: {scores}", flush=True)
    return {"mode": model.mode, "samples": sizes, "test_metrics": scores}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default="D:/dataset/physionet.org/files/eicu-crd/2.0",
        help="eICU-CRD directory (default: D:/dataset/physionet.org/files/eicu-crd/2.0)",
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--rnn-type", choices=["GRU", "LSTM", "RNN"], default="GRU")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=4, help="Dataset preprocessing workers")
    parser.add_argument("--cpu-threads", type=int, default=4, help="PyTorch CPU threads")
    parser.add_argument("--device", default=None, help="E.g. cpu or cuda:0; defaults to automatic")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument(
        "--cache-dir", type=Path,
        default=Path("D:/dataset/physionet.org/pyhealth-cache/eicu-crd-2.0"),
        help="Persistent preprocessing cache, reused across runs",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=REPO_ROOT / "output" / "yaib_eicu_rnn_v2",
    )
    parser.add_argument("--check", action="store_true", help="Check data files and RNN device support, then exit")
    args = parser.parse_args()
    for field in ("epochs", "batch_size", "embedding_dim", "hidden_dim", "num_workers", "cpu_threads"):
        if getattr(args, field) <= 0:
            parser.error(f"--{field.replace('_', '-')} must be positive")
    if not math.isfinite(args.lr) or args.lr <= 0:
        parser.error("--lr must be positive")
    args.cache_dir = args.cache_dir.expanduser().resolve()
    args.output_dir = args.output_dir.expanduser().resolve()
    preflight(args, parser)
    if args.check:
        print("Preflight passed; no dataset preprocessing or training started.")
        return

    output_dir = args.output_dir / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output_dir.mkdir(parents=True, exist_ok=False)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    (output_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    set_seed(args.seed)
    base_dataset = eICUDataset(
        root=args.root,
        tables=TABLES,
        dev=args.dev,
        num_workers=args.num_workers,
        cache_dir=args.cache_dir,
    )
    results = {}
    for name in args.tasks:
        results[name] = run_task(base_dataset, name, args, output_dir)
        # Preserve completed results even if a later task fails.
        (output_dir / "results.json").write_text(
            json.dumps(results, indent=2), encoding="utf-8"
        )
        # Release the previous task's objects and GPU allocator cache before
        # preparing the next cohort.
        gc.collect()
        if torch.device(args.device).type == "cuda":
            torch.cuda.empty_cache()
    print(f"\nCheckpoints, logs, configuration, and test metrics: {output_dir}")


if __name__ == "__main__":
    main()
