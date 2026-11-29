r"""Train a sleep apnea model on NCH or CHAT and score it on the test patients.

Contributors:
    Kyle Tanis (kjtanis2@illinois.edu)
    Emma Kong (ekong5@illinois.edu)
    Irfan Hussain (irfanh2@illinois.edu)

Paper:
    Fayyaz, H., Strang, A. and Beheshti, R. "Bringing At-home Pediatric Sleep
    Apnea Testing Closer to Reality: A Multi-modal Transformer Approach."
    Proceedings of the Machine Learning for Healthcare Conference, PMLR
    219:167-185, 2023. https://proceedings.mlr.press/v219/fayyaz23a.html

Writes to ``--out``: ``run.json`` (settings to rebuild the split and model),
``best.ckpt`` (weights with the best validation AUROC) and ``test_metrics.json``
(scores on the clean test set). ``run_ablations.py --run <out>`` then
evaluates the same model on corrupted test windows.

The default model is :class:`~pyhealth.models.ApneaTransformer`, which
standardizes each channel and reads the channel count from the data, so any
``--modalities`` subset works. Any model that takes ``dataset`` and a
``signal`` tensor can be given as ``--model module:ClassName``, for example
``pyhealth.models:SparcNet`` (which does not normalize its input).

On real NSRR data, pass ``--cache-dir`` inside storage covered by the data
use agreement: PyHealth caches every task window there (about 50 MB per
study), and otherwise under the user's home folder.

Examples, from the repo root, after making the mock data (see README.md):

    # all modalities, mock CHAT
    python examples/sleep_apnea/train_eval.py --out examples/sleep_apnea/runs/chat_all

    # the wearable subset, trained with random dropouts of 20% of each window
    python examples/sleep_apnea/train_eval.py --modalities spo2 ecg \
        --train-ablation mask:spo2+ecg:0.2 \
        --out examples/sleep_apnea/runs/chat_wearable

    # real NCH data, studies with AHI >= 3 as in the original code
    python examples/sleep_apnea/train_eval.py --dataset nch \
        --root /data/nchsdb --cache-dir /data/pyhealth_cache --min-ahi 3 \
        --epochs 20 --out /data/runs/nch_all
"""

import argparse
import json
import logging
import shutil
from pathlib import Path

import torch
from apnea_common import (
    ABLATION_SPEC_HELP,
    FILL_HELP,
    FILL_MODES,
    MOCK_ROOT,
    AblatedLoader,
    RunConfig,
    ablation_fill,
    build_model,
    evaluate,
    format_table,
    load_splits,
    make_loader,
    parse_ablations,
)

from pyhealth.tasks.sleep_apnea_detection import APNEA_MODALITIES
from pyhealth.trainer import Trainer

logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Read the command-line options.

    Returns:
        The parsed options.
    """
    defaults = RunConfig()
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--out", type=Path, required=True, help="Output folder.")
    p.add_argument("--dataset", choices=["chat", "nch"], default=defaults.dataset)
    p.add_argument("--root", default=None, help="Dataset root (default: mock data).")
    p.add_argument(
        "--cache-dir",
        default=None,
        help="Folder for PyHealth's processed copies of the data (default: "
        "PyHealth's cache in the user's home folder).",
    )
    p.add_argument(
        "--modalities", nargs="+", choices=APNEA_MODALITIES, default=defaults.modalities
    )
    p.add_argument("--sampling-rate", type=float, default=defaults.sampling_rate)
    p.add_argument("--window-seconds", type=int, default=defaults.window_seconds)
    p.add_argument("--min-ahi", type=float, default=None)
    p.add_argument(
        "--fill-missing",
        action="store_true",
        help="Zero-fill missing modalities instead of skipping studies.",
    )
    p.add_argument(
        "--split",
        type=float,
        nargs=3,
        default=defaults.split,
        metavar=("TRAIN", "VAL", "TEST"),
    )
    p.add_argument("--seed", type=int, default=defaults.seed)
    p.add_argument("--model", default=defaults.model, help="module:ClassName.")
    p.add_argument(
        "--model-kwargs",
        type=json.loads,
        default={},
        help="JSON, e.g. '{\"num_layers\": 2}'.",
    )
    p.add_argument("--batch-size", type=int, default=defaults.batch_size)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=0.0)
    p.add_argument(
        "--patience",
        type=int,
        default=None,
        help="Stop after this many epochs without a better val AUROC.",
    )
    p.add_argument(
        "--train-ablation",
        action="append",
        default=[],
        metavar="SPEC",
        help="Corrupt training batches; repeatable. "
        + ABLATION_SPEC_HELP.replace("%", "%%"),
    )
    p.add_argument(
        "--ablation-fill",
        choices=FILL_MODES,
        default="mean",
        help=FILL_HELP.replace("%", "%%"),
    )
    p.add_argument("--device", default=None)
    return p.parse_args()


def main() -> None:
    """Train the model, score it on the test patients and save the run."""
    args = parse_args()
    root = args.root or str(MOCK_ROOT / {"chat": "chat", "nch": "nchsdb"}[args.dataset])
    config = RunConfig(
        dataset=args.dataset,
        root=root,
        cache_dir=args.cache_dir,
        modalities=list(args.modalities),
        sampling_rate=args.sampling_rate,
        window_seconds=args.window_seconds,
        min_ahi=args.min_ahi,
        fill_missing=args.fill_missing,
        split=list(args.split),
        seed=args.seed,
        model=args.model,
        model_kwargs=args.model_kwargs,
        batch_size=args.batch_size,
        train_ablation=list(args.train_ablation),
        ablation_fill=args.ablation_fill,
    )
    args.out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(config.seed)

    task, train, val, test = load_splits(config)
    parse_ablations(config.train_ablation, task)  # fail on a bad spec early
    print(
        f"windows: train {len(train)}, val {len(val)}, test {len(test)}; "
        f"channels {task.channel_names}"
    )

    model = build_model(config, train)
    train_ablation = None
    if config.train_ablation:
        fill = ablation_fill(config.ablation_fill, model, train, config)
        train_ablation = parse_ablations(config.train_ablation, task, fill)
    trainer = Trainer(
        model=model,
        metrics=["roc_auc", "pr_auc", "f1"],
        device=args.device,
        output_path=str(args.out),
        exp_name="trainer",
    )
    train_loader = AblatedLoader(
        make_loader(train, config, shuffle=True), train_ablation, seed=config.seed
    )
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=make_loader(val, config),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        weight_decay=args.weight_decay,
        monitor="roc_auc",
        patience=args.patience,
    )

    best = Path(trainer.exp_path) / "best.ckpt"
    if not best.is_file():  # no validation AUROC, e.g. one class in val
        best = Path(trainer.exp_path) / "last.ckpt"
        logger.warning("No best checkpoint; keeping the last epoch's weights.")
    shutil.copy(best, args.out / "best.ckpt")
    config.save(args.out / "run.json")

    scores = evaluate(trainer, make_loader(test, config))
    (args.out / "test_metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    print()
    print(format_table([{"split": "test", **scores}], ["split", *scores]))
    print(f"\nSaved run to {args.out}")


if __name__ == "__main__":  # needed on Windows: PyHealth starts worker processes
    main()
