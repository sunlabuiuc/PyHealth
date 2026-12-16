"""Two-stream SalientSleepNet on Sleep-EDF-39, 20-fold cross-validation.

Reproduces the Sleep-EDF-39 result of SalientSleepNet (Jia et al., IJCAI
2021, Table 1): the two-stream model reads 20-epoch sequences of the
Fpz-Cz EEG and the horizontal (ROC-LOC) EOG at 100 Hz and predicts the
AASM stage of every epoch.

The 20 subjects are cut into ``--folds`` groups in sorted order. Each
``--fold k`` trains on all groups but two, keeps group k + 1 for validation
(the checkpoint kept is the one with the best validation macro-F1, with
early stopping after ``--patience`` epochs without improvement) and tests on
group k. It writes ``fold<k>.json`` (test scores) and ``fold<k>.npz`` (test
labels and predictions) to ``--out``. ``--summarize`` then pools the
predictions of every fold in ``--out``, as the paper reports them, and
prints the overall accuracy, macro-F1, Cohen's kappa and the F1 of each
stage.

Settings follow the paper: Adam with learning rate 1e-3, batch size 8, at
most 60 epochs, and the class weights 1, 1.8, 1, 1.2 and 1.25 (W, N1, N2,
N3, REM) in the cross-entropy. ``--single-stream`` trains the EEG-only model
instead, for comparison.

Results (two-stream, seed 0, the 20 folds' 41,400 test epochs pooled, on
Apple MPS) against the paper's Table 1:

    ============  ========  ========  =====  ====  ====  ====  ====  ====
                  accuracy  macro-F1  kappa  W     N1    N2    N3    REM
    ============  ========  ========  =====  ====  ====  ====  ====  ====
    this example  82.1      76.7      75.6   84.5  46.4  86.7  81.8  84.1
    paper         87.5      83.0      -      92.3  56.2  89.9  87.2  89.2
    ============  ========  ========  =====  ====  ====  ====  ====  ====

The scores fall short of the paper's. Every fold stopped early, after 8 to
21 epochs. The paper gives the patience but not what it monitors, and the
authors' code has no training script, so validation macro-F1 is a guess;
measured on one subject, it is noisy.

Data: Sleep-EDF Database Expanded v1.0.0, open access
(https://physionet.org/content/sleep-edfx/1.0.0/). ``--root`` is the folder
with ``SC-subjects.xls`` and ``sleep-cassette/``; Sleep-EDF-39 is its 39
nights of subjects 0-19 (SC40xx-SC41xx), and only those should be present.

Run::

    for k in $(seq 0 19); do
        python examples/eeg/sleep_staging/salientsleepnet_sleepedf.py \\
            --root /path/to/sleep-edfx --fold $k --device mps
    done
    python examples/eeg/sleep_staging/salientsleepnet_sleepedf.py \\
        --root /path/to/sleep-edfx --summarize
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, cohen_kappa_score, f1_score

from pyhealth.datasets import SleepEDFDataset, get_dataloader, split_by_subject
from pyhealth.models import SalientSleepNet
from pyhealth.tasks import SleepStagingSequenceSleepEDF
from pyhealth.trainer import Trainer

CHANNELS = ["EEG Fpz-Cz", "EOG horizontal"]
CLASS_WEIGHTS = (1.0, 1.8, 1.0, 1.2, 1.25)  # SalientSleepNet paper, Table A.3
STAGES = ["W", "N1", "N2", "N3", "REM"]
METRICS = ["accuracy", "f1_macro", "cohen_kappa"]


def subject_fold(samples, fold, folds):
    """Train, validation and test parts of fold ``fold`` of ``folds``."""
    subjects = sorted(samples.patient_to_index, key=lambda s: (len(s), s))
    groups = np.array_split(np.array(subjects, dtype=object), folds)
    test, val = fold, (fold + 1) % folds
    train = [s for i, g in enumerate(groups) if i not in (test, val) for s in g]
    return split_by_subject(samples, [train, list(groups[val]), list(groups[test])])


def summarize(out):
    """Pools the test predictions of every fold in ``out`` and prints the scores."""
    files = sorted(out.glob("fold*.npz"))
    if not files:
        raise SystemExit(f"No fold*.npz in {out}.")
    y_true = np.concatenate([np.load(f)["y_true"] for f in files])
    y_pred = np.concatenate([np.load(f)["y_pred"] for f in files])
    print(f"{len(files)} folds, {len(y_true)} epochs")
    print(f"accuracy {100 * accuracy_score(y_true, y_pred):.1f}")
    print(f"macro-F1 {100 * f1_score(y_true, y_pred, average='macro'):.1f}")
    print(f"kappa    {100 * cohen_kappa_score(y_true, y_pred):.1f}")
    per_class = f1_score(y_true, y_pred, average=None, labels=range(len(STAGES)))
    print("F1 " + "  ".join(f"{s} {100 * f:.1f}" for s, f in zip(STAGES, per_class)))


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--fold", type=int, help="fold to run, 0 to --folds - 1")
    parser.add_argument("--folds", type=int, default=20)
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--single-stream", action="store_true")
    parser.add_argument("--out", default="salientsleepnet_runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    out = Path(args.out)
    if args.summarize:
        summarize(out)
        return
    if args.fold is None:
        parser.error("give --fold, or --summarize")
    out.mkdir(parents=True, exist_ok=True)

    channel = CHANNELS[0] if args.single_stream else CHANNELS
    dataset = SleepEDFDataset(root=args.root, subset="cassette")
    samples = dataset.set_task(
        SleepStagingSequenceSleepEDF(seq_len=20, channel=channel)
    )
    if len(samples.patient_to_index) != 20:
        raise SystemExit(
            f"{len(samples.patient_to_index)} subjects under --root; "
            "Sleep-EDF-39 has 20 (SC40xx-SC41xx)."
        )
    train, val, test = subject_fold(samples, args.fold, args.folds)
    print(f"windows: train {len(train)}, val {len(val)}, test {len(test)}")

    torch.manual_seed(args.seed)
    model = SalientSleepNet(
        dataset=samples,
        class_weights=CLASS_WEIGHTS,
        two_stream=not args.single_stream,
    )
    trainer = Trainer(
        model=model,
        metrics=METRICS,
        device=args.device,
        output_path=str(out / "logs"),
        exp_name=f"fold{args.fold}",
    )
    batch_size = args.batch_size
    # BatchNorm cannot train on a batch of one, which a leftover last batch
    # can be.
    train_loader = get_dataloader(
        train,
        batch_size=batch_size,
        shuffle=True,
        drop_last=len(train) % batch_size == 1,
    )
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=get_dataloader(val, batch_size=batch_size, shuffle=False),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="f1_macro",
        patience=args.patience,
    )
    test_loader = get_dataloader(test, batch_size=batch_size, shuffle=False)
    scores = trainer.evaluate(test_loader)
    print(f"fold {args.fold} test: {scores}")

    y_true, y_prob, _ = trainer.inference(test_loader)
    np.savez(out / f"fold{args.fold}.npz", y_true=y_true, y_pred=y_prob.argmax(1))
    result = {
        "fold": args.fold,
        "folds": args.folds,
        "two_stream": not args.single_stream,
        "seed": args.seed,
        **scores,
    }
    (out / f"fold{args.fold}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
