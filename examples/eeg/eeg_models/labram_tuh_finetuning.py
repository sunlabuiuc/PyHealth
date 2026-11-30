"""Fine-tune LaBraM-Base on TUAB (abnormal EEG) or TUEV (EEG events).

Author: Axel Coiffard-Donaty
Paper: W.-B. Jiang, L.-M. Zhao, B.-L. Lu. "Large Brain Model for Learning
    Generic Representations with Tremendous EEG Data in BCI". ICLR 2024.
    https://openreview.net/forum?id=QzTpTRVtrP
Description: Loads the pre-trained LaBraM-Base weights and fine-tunes them on
    the 23 referential channels of TUAB (10 s windows, 2 classes) or TUEV
    (5 s windows, 6 classes). The official ``train`` folder is split by
    patient into training and validation parts; the official ``eval`` folder
    is the test set, as in the paper. Label processors are fitted on the
    training part only.

    The optimizer follows the official recipe (``run_class_finetuning.py``
    and its README): AdamW, learning rate 5e-4, weight decay 0.05, layer-wise
    learning-rate decay 0.65, stochastic depth 0.1. Known differences with
    the official run, which may change the scores: no learning-rate warm-up
    and cosine schedule (the PyHealth ``Trainer`` keeps the rate constant),
    no label smoothing, a two-logit softmax head on TUAB instead of one
    sigmoid logit, and a validation part drawn with this script's seed.

Data: TUAB v3.0.x and TUEV v2.0.x from the Temple University EEG Corpus
    (https://isip.piconepress.com/projects/nedc/html/tuh_eeg/). Access is
    free but requires registration. ``--root`` is the ``edf/`` folder that
    holds ``train/`` and ``eval/``.

Weights: ``labram-base.pth`` from
    https://github.com/935963004/LaBraM/tree/main/checkpoints (MIT License).

Usage:
    python examples/eeg/eeg_models/labram_tuh_finetuning.py --dataset tuev \\
        --root /path/to/tuh_eeg_events/v2.0.0/edf \\
        --checkpoint /path/to/labram-base.pth
"""

import argparse

import numpy as np
import torch

from pyhealth.datasets import PatientSplit, TUABDataset, TUEVDataset, get_dataloader
from pyhealth.models import LaBraM
from pyhealth.tasks import EEGAbnormalTUABReferential, EEGEventsTUEVReferential
from pyhealth.tasks.tuh_referential_tasks import TUH_REFERENTIAL_CHANNELS
from pyhealth.trainer import Trainer

SEED = 0
# Share of the patients of the official train folder kept for validation.
VALIDATION_RATIO = 0.2
# Official fine-tuning recipe (README of the LaBraM repository).
LEARNING_RATE = 5e-4
WEIGHT_DECAY = 0.05
LAYER_DECAY = 0.65
DROP_PATH_RATE = 0.1
EPOCHS = 50
BATCH_SIZE = 64
ADAM_EPS = 1e-8
# Embeddings the official code exempts from weight decay (``no_weight_decay``).
NO_DECAY_NAMES = ("encoder.pos_embed", "encoder.cls_token", "encoder.time_embed")
DATASETS = {
    "tuab": (TUABDataset, EEGAbnormalTUABReferential),
    "tuev": (TUEVDataset, EEGEventsTUEVReferential),
}
# Metrics the paper reports for each dataset, among those PyHealth computes
# for a multiclass output. The first one selects the best epoch.
METRICS = {
    "tuab": ["balanced_accuracy", "roc_auc_macro_ovr", "accuracy"],
    "tuev": ["balanced_accuracy", "cohen_kappa", "f1_weighted"],
}


def parse_args() -> argparse.Namespace:
    """Parse the command-line arguments.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", choices=sorted(DATASETS), required=True)
    parser.add_argument("--root", required=True, help="The edf/ folder.")
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="labram-base.pth. Without it the model trains from scratch.",
    )
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--layer-decay", type=float, default=LAYER_DECAY)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default=None, help="Default: cuda if available.")
    parser.add_argument(
        "--dev", action="store_true", help="Load a small subset of the patients."
    )
    return parser.parse_args()


def layer_id(name: str, depth: int) -> int:
    """Depth of a LaBraM parameter, for the layer-wise learning-rate decay.

    Same rule as ``get_num_layer_for_vit`` in the official ``optim_factory``:
    the patch encoder and the class and spatial embeddings are layer 0, block
    ``i`` is layer ``i + 1``, and everything else (temporal embedding, final
    norm, classification head) is the last layer, ``depth + 1``.

    Args:
        name: Parameter name in :class:`~pyhealth.models.LaBraM`.
        depth: Number of transformer blocks.

    Returns:
        The layer index, from 0 to ``depth + 1``.
    """
    if name in ("encoder.cls_token", "encoder.pos_embed"):
        return 0
    if name.startswith("encoder.patch_embed."):
        return 0
    if name.startswith("encoder.blocks."):
        return int(name.split(".")[2]) + 1
    return depth + 1


def layer_decay_param_groups(
    model: LaBraM, lr: float, layer_decay: float, weight_decay: float
) -> list[dict]:
    """Build AdamW parameter groups with a layer-wise learning-rate decay.

    Layer ``i`` trains at ``lr * layer_decay ** (depth + 1 - i)``, so the
    head trains at ``lr`` and the pre-trained layers closest to the input
    move the least. Biases, 1-D parameters (norms, layer scale) and the
    embeddings are not weight-decayed, as in the official code.

    Args:
        model: The model to optimize.
        lr: Learning rate of the last layer.
        layer_decay: Factor between the rates of two consecutive layers.
        weight_decay: Weight decay of the decayed parameters.

    Returns:
        Parameter groups for a ``torch.optim`` optimizer.
    """
    depth = len(model.encoder.blocks)
    groups: dict[tuple[int, bool], dict] = {}
    for name, param in model.named_parameters():
        # BaseModel registers an empty placeholder parameter.
        if not param.requires_grad or param.numel() == 0:
            continue
        layer = layer_id(name, depth)
        decayed = not (
            param.ndim <= 1 or name.endswith(".bias") or name in NO_DECAY_NAMES
        )
        group = groups.setdefault(
            (layer, decayed),
            {
                "params": [],
                "lr": lr * layer_decay ** (depth + 1 - layer),
                "weight_decay": weight_decay if decayed else 0.0,
            },
        )
        group["params"].append(param)
    return [groups[key] for key in sorted(groups)]


def main() -> None:
    """Fine-tune and evaluate LaBraM on the chosen dataset."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    dataset_class, task_class = DATASETS[args.dataset]
    metrics = METRICS[args.dataset]

    # Train and validation: the official train folder, split by patient.
    train_base = dataset_class(root=args.root, subset="train", dev=args.dev)
    train_dataset, val_dataset = train_base.set_task(
        task_class(),
        split=PatientSplit(
            ratios=(1 - VALIDATION_RATIO, VALIDATION_RATIO), seed=args.seed
        ),
    )
    # Test: the official eval folder, encoded with the training processors.
    test_base = dataset_class(root=args.root, subset="eval", dev=args.dev)
    test_dataset = test_base.set_task(
        task_class(),
        input_processors=train_dataset.input_processors,
        output_processors=train_dataset.output_processors,
    )
    print(
        f"samples: train {len(train_dataset)}, validation {len(val_dataset)}, "
        f"test {len(test_dataset)}; signal {tuple(train_dataset[0]['signal'].shape)}"
    )

    train_loader = get_dataloader(
        train_dataset, batch_size=args.batch_size, shuffle=True
    )
    val_loader = get_dataloader(val_dataset, batch_size=args.batch_size, shuffle=False)
    test_loader = get_dataloader(
        test_dataset, batch_size=args.batch_size, shuffle=False
    )

    model = LaBraM(
        dataset=train_dataset,
        ch_names=TUH_REFERENTIAL_CHANNELS,
        drop_path_rate=DROP_PATH_RATE,
    )
    if args.checkpoint:
        model.load_pretrained_weights(args.checkpoint)
        print(f"loaded pre-trained weights from {args.checkpoint}")
    else:
        print("no checkpoint given: training from scratch")

    def optimizer_class(_trainer_groups: list, **params: float) -> torch.optim.AdamW:
        # The Trainer builds its own two parameter groups; they are replaced
        # by the layer-wise groups, which carry their own rates and decays.
        groups = layer_decay_param_groups(
            model, params["lr"], args.layer_decay, WEIGHT_DECAY
        )
        return torch.optim.AdamW(groups, eps=params["eps"])

    trainer = Trainer(model=model, metrics=metrics, device=args.device)
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=args.epochs,
        optimizer_class=optimizer_class,
        optimizer_params={"lr": args.lr, "eps": ADAM_EPS},
        monitor=metrics[0],
        monitor_criterion="max",
    )
    print("validation:", trainer.evaluate(val_loader))
    print("test:", trainer.evaluate(test_loader))


# set_task spawns worker processes, so the script needs a main guard.
if __name__ == "__main__":
    main()
