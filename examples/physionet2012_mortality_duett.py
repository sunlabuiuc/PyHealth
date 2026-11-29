r"""Run DuETT masked pretraining and mortality fine-tuning in PyHealth.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

From an editable checkout, run the complete offline synthetic smoke workflow::

    python examples/physionet2012_mortality_duett.py --synthetic --tiny \
        --device cpu --output-dir .artifacts/duett/model-smoke

Or use the saved real-data preprocessing artifacts::

    python examples/physionet2012_mortality_duett.py \
        --preprocessed-dir .artifacts/duett/real32 --device cuda \
        --ssl-epochs 20 --finetune-epochs 10 --batch-size 32 \
        --ssl-warmup-steps 126 --finetune-warmup-steps 63 \
        --output-dir .artifacts/duett/runA

--root can instead load/prepare raw records with the existing preprocessing
example. Default training is one epoch per stage for an engineering smoke run.
Validation selects SSL by four-head loss and fine-tuning by average precision;
the held-out test is evaluated only after checkpoint selection. Checkpoints
include model/configuration, preprocessing, optimizer/scheduler and RNG state.
--resume recovers complete epochs, including optimizer/scheduler, RNG and data
order. Fine-tuning averages the five best validation checkpoints by default.
See the DuETT API page for the deliberately reduced training budget.

Ablation study
--------------
Each run of this script trains one configuration. The bin count comes from
``--preprocessed-dir`` (``real32`` or ``real16``), or from ``--bins`` when
preparing data from ``--synthetic`` or ``--root``. ``--count-mode`` selects
the observation input. All configurations share the split, the 2,000
training patients, seed 2020, batch 32 and 20 SSL / 10 fine-tuning epochs:

    Run  Bins  --count-mode  Question
    A    32    counts        DuETT reference input
    B    16    counts        Does coarser temporal aggregation lose accuracy?
    C    32    presence      Does frequency add to observed/missing?
    D    32    none          Does an explicit observation indicator help?

Two further comparisons use the same records:

- Feature variation with an existing PyHealth model: ``XGBoostModel`` on
  flattened values plus either counts or binary presence, plus statics.
- Missingness robustness: trained A, C and D are evaluated after removing
  10/30/50% of valid raw observations before binning (corruption seeds
  0/1/2, identical masks across models). Statics, labels and training-fitted
  normalization stay fixed, and nothing is retrained.

Commands used for the reported results (see ``examples/duett/README.md``)::

    # A, B and C
    python examples/duett_reproduction.py --device cuda
    # D: this script with no explicit observation indicator
    python examples/physionet2012_mortality_duett.py \
        --preprocessed-dir .artifacts/duett/real32 --count-mode none \
        --ssl-epochs 20 --finetune-epochs 10 --batch-size 32 \
        --seed 2020 --top-k 5 --device cuda \
        --output-dir .artifacts/duett/indicator-ablation/D
    # Clean A/B/C, both XGBoost baselines, A/C missingness
    python examples/duett_evaluate.py --device cuda
    # D on the same corrupted inputs, compared with A/C
    python examples/duett_indicator_ablation.py --device cuda --plot \
        --evaluation-dir .artifacts/duett/evaluation \
        --output-dir .artifacts/duett/indicator-ablation/report

Measured held-out test results (1,799 patients, one training seed)::

    Run                Test AP   Test ROC-AUC
    A  32 / counts     0.3745    0.7669
    B  16 / counts     0.4143    0.7954
    C  32 / presence   0.3710    0.7688
    D  32 / none       0.4065    0.7860
    XGBoost counts     0.4998    0.8512
    XGBoost presence   0.4876    0.8483

Findings: under this reduced budget both XGBoost baselines beat every DuETT
configuration. Counts and presence differ little: 0.0035 AP between A and C,
0.0122 between the two XGBoost variants. B scores highest among the neural
runs, but fewer bins also changes token width and model capacity. Removing
observations lowers ROC-AUC slightly and monotonically for A, C and D, with
D losing the most (-0.0062 at 50%); AP changes are small and not monotonic.
Validation AP was still rising, so these runs are not converged; the paper
reports AP/ROC-AUC 0.564/0.872 with its full training schedule.
Per-condition tables, changes from clean and figures are in
``examples/duett/README.md`` and ``examples/duett/results/``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from duett_training import _evaluate, _json, _train
from physionet2012_duett_preprocessing import _run, _synthetic_root

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DuETT
from pyhealth.tasks import DuETTPreprocessor, PhysioNet2012DuETTMortality


def _prepare(args: argparse.Namespace) -> Path:
    if args.preprocessed_dir:
        return args.preprocessed_dir
    options = argparse.Namespace(
        output_dir=args.output_dir / "preprocessed",
        cache_dir=args.cache_dir,
        bins=args.bins,
        split_seed=0,
        train_limit=2000,
        clip=5.0,
        splits=None,
        preprocessing=None,
        missingness_rate=0.0,
        corruption_seed=0,
        download=args.download,
        sets=list("abc"),
    )
    if args.synthetic:
        with tempfile.TemporaryDirectory() as folder:
            _synthetic_root(Path(folder))
            _run(options, Path(folder), synthetic=True)
    else:
        _run(options, args.root, synthetic=False)
    return options.output_dir


def _datasets(folder: Path) -> tuple[dict, dict, float]:
    preprocessing = DuETTPreprocessor.from_dict(
        json.loads((folder / "preprocessing.json").read_text())
    ).to_dict()
    parts = {}
    fraction = None
    seen_ids = set()
    for name in ("train", "val", "test"):
        with np.load(folder / f"{name}.npz", allow_pickle=False) as archive:
            # NpzFile access decompresses the whole field each time. Materialize
            # each array once before indexing individual patients.
            arrays = {key: archive[key] for key in archive.files}
            ids = arrays["patient_ids"].tolist()
            labels = arrays["mortality"]
            if len(set(ids)) != len(ids) or seen_ids.intersection(ids):
                raise ValueError(
                    "Patient IDs must be unique within and across partitions"
                )
            seen_ids.update(ids)
            if name == "train":
                if sorted(ids) != preprocessing["training_patient_ids"]:
                    raise ValueError("Training IDs do not match fitted preprocessing")
                fraction = float(labels.mean())
            if set(labels.tolist()) != {0, 1}:
                raise ValueError(f"{name} must contain both binary mortality classes")
            samples = [
                {
                    "patient_id": pid,
                    "mortality": int(labels[i]),
                    **{
                        key: arrays[key][i].copy()
                        for key in PhysioNet2012DuETTMortality.input_schema
                    },
                }
                for i, pid in enumerate(ids)
            ]
        fitted = (
            {}
            if name == "train"
            else {
                "input_processors": parts["train"].input_processors,
                "output_processors": parts["train"].output_processors,
            }
        )
        parts[name] = create_sample_dataset(
            samples,
            PhysioNet2012DuETTMortality.input_schema,
            PhysioNet2012DuETTMortality.output_schema,
            **fitted,
        )
    return parts, preprocessing, fraction


def main() -> None:
    """Run preprocessing, both learning stages, and one held-out evaluation."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--synthetic", action="store_true")
    source.add_argument("--root", type=Path)
    source.add_argument("--preprocessed-dir", type=Path)
    parser.add_argument("--download", action="store_true")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".artifacts/duett/model-smoke")
    )
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".artifacts/duett/cache")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--bins", type=int, choices=(16, 32), default=32)
    parser.add_argument(
        "--count-mode", choices=("counts", "presence", "none"), default="counts"
    )
    parser.add_argument("--ssl-epochs", type=int, default=1)
    parser.add_argument("--finetune-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Average this many best validation fine-tuning checkpoints",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume matching stage checkpoints at epoch boundaries",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=None,
        help="Common warmup override; 0 disables scheduling in both stages",
    )
    parser.add_argument(
        "--ssl-warmup-steps",
        type=int,
        default=None,
        help="SSL warmup updates; default is 10%% of this stage's update budget",
    )
    parser.add_argument(
        "--finetune-warmup-steps",
        type=int,
        default=None,
        help="Fine-tuning warmup updates; overrides the common warmup setting",
    )
    parser.add_argument("--seed", type=int, default=2020)
    parser.add_argument(
        "--tiny",
        action="store_true",
        help="Use D=4, one layer and FFN=32 for smoke checks",
    )
    args = parser.parse_args()
    if min(
        args.ssl_epochs, args.finetune_epochs, args.batch_size, args.top_k
    ) < 1 or any(
        value is not None and value < 0
        for value in (
            args.warmup_steps,
            args.ssl_warmup_steps,
            args.finetune_warmup_steps,
        )
    ):
        parser.error(
            "Epochs and batch size must be positive; warmup must be nonnegative"
        )
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    folder = _prepare(args)
    args.data_fingerprints = {
        name: hashlib.sha256((folder / name).read_bytes()).hexdigest()
        for name in ("train.npz", "val.npz", "test.npz", "preprocessing.json")
    }
    checkout = Path(__file__).resolve().parents[1]
    args.source_fingerprints = {
        name: hashlib.sha256((checkout / name).read_bytes()).hexdigest()
        for name in (
            "pyhealth/models/duett.py",
            "examples/duett_training.py",
            "examples/physionet2012_mortality_duett.py",
        )
    }
    parts, preprocessing, fraction = _datasets(folder)
    cohort_path = folder / "cohort.json"
    cohort = json.loads(cohort_path.read_text()) if cohort_path.is_file() else {}
    synthetic = cohort.get("synthetic", True if args.synthetic else None)
    loaders = {
        name: get_dataloader(
            part, batch_size=args.batch_size, shuffle=(name == "train"), seed=args.seed
        )
        for name, part in parts.items()
    }
    model_options = (
        {"embedding_dim": 4, "num_layers": 1, "feedforward_dim": 32}
        if args.tiny
        else {}
    )
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    started = time.perf_counter()
    ssl = DuETT(
        parts["train"], pretrain=True, count_mode=args.count_mode, **model_options
    ).to(args.device)
    ssl_result, ssl_path = _train(
        ssl, loaders, args.ssl_epochs, args, preprocessing, "ssl"
    )
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    model = DuETT(
        parts["train"],
        positive_fraction=fraction,
        dropout=0.5,
        supervised_time_dropout=0.5,
        count_mode=args.count_mode,
        **model_options,
    ).to(args.device)
    model.encoder.load_state_dict(ssl.encoder.state_dict(), strict=True)
    del ssl
    fine_result, fine_path = _train(
        model, loaders, args.finetune_epochs, args, preprocessing, "finetune"
    )
    if args.device == "cuda":
        torch.cuda.synchronize()
    workflow_seconds = time.perf_counter() - started
    predictions_path = args.output_dir / "test_predictions.npz"
    test = _evaluate(model, loaders["test"], args.seed + 17, predictions_path)
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "status", "--porcelain"],
                capture_output=True,
                text=True,
                check=True,
            ).stdout.strip()
        )
    except (OSError, subprocess.CalledProcessError):
        revision = None
        dirty = None
    result = {
        "synthetic": synthetic,
        "tiny_model": args.tiny,
        "bins": preprocessing["n_bins"],
        "count_mode": args.count_mode,
        "seed": args.seed,
        "device": args.device,
        "training_records": len(parts["train"]),
        "validation_records": len(parts["val"]),
        "test_records": len(parts["test"]),
        "ssl_epochs": args.ssl_epochs,
        "finetune_epochs": args.finetune_epochs,
        "ssl": ssl_result,
        "finetune": fine_result,
        "test": test,
        "metric_estimator": "sklearn.average_precision_score",
        "training_seconds": ssl_result["training_seconds"]
        + fine_result["training_seconds"],
        "validation_seconds": ssl_result["validation_seconds"]
        + fine_result["validation_seconds"],
        "stage_processing_seconds": ssl_result["elapsed_seconds"]
        + fine_result["elapsed_seconds"],
        "workflow_seconds": workflow_seconds,
        "peak_gpu_memory_mb": torch.cuda.max_memory_allocated() / 1024**2
        if args.device == "cuda"
        else None,
        "ssl_checkpoint": str(ssl_path),
        "finetune_checkpoint": str(fine_path),
        "test_predictions": str(predictions_path),
        "loop_version": 2,
        "top_k": args.top_k,
        "data_fingerprints": args.data_fingerprints,
        "source_fingerprints": args.source_fingerprints,
        "source_commit": revision,
        "source_dirty": dirty,
        "model_config": model.config,
        "architecture_version": model.architecture_version,
        "torch": str(torch.__version__),
        "preprocessing_dir": str(folder),
        "batch_size": args.batch_size,
        "warmup_steps": {
            "ssl": ssl_result["training_config"]["warmup_steps"],
            "finetune": fine_result["training_config"]["warmup_steps"],
        },
        "optimizer_updates": {
            "ssl": ssl_result["completed_optimizer_updates"],
            "finetune": fine_result["completed_optimizer_updates"],
        },
        "notes": (
            "Reduced-budget reproduction; validation-selected SSL "
            "and top-k fine-tuning weight average"
        ),
    }
    _json(args.output_dir / "results.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
