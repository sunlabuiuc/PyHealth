"""SleepKD on Sleep-EDF-20 and ISRUC-III with SalientSleepNet teachers and students.

Reproduces the SalientSleepNet experiments of SleepKD (Liang et al., IJCAI
2023, Table 2): a SalientSleepNet teacher (5 U-units and 5 MSE modules) is
distilled into a student (2 and 2) through a teacher assistant (3 and 3).

Each ``--run`` trains one model and writes ``<run>.pt`` (its weights) and
``<run>.json`` (test scores) to ``--out``. Runs that distill load the models
they need from there, so train them in this order::

    teacher                       SalientSleepNet, 5 units, cross-entropy
    student                       SalientSleepNet, 2 units, from scratch
    kd         teacher -> student      KD: soft + hard labels
    fitnets    teacher -> student      FitNets: epoch-feature hint + KD
    sleepkd_noTA teacher -> student    SleepKD loss, no assistant
    takd_ta    teacher -> TA           TAKD, first step (KD)
    takd       takd_ta -> student      TAKD, second step (KD)
    sleepkd_ta teacher -> TA           SleepKD, first step
    sleepkd    sleepkd_ta -> student   SleepKD, second step

The teacher assistant and the student keep the first 3 and 2 levels of the
teacher; see :class:`~pyhealth.models.SalientSleepNet` for how its sizes
compare with the paper's.

Settings follow the paper: 20-epoch sequences of one EEG channel at 100 Hz
(Fpz-Cz on Sleep-EDF-20, F3-A2 resampled from 200 Hz on ISRUC-III), AASM
stages, Adam with learning rate 1e-3, batch size 8, 60 epochs, and loss
weights alpha=0.3, beta=0.2, gamma=0.4, delta=0.1. KD and FitNets use the
same weights with the feature terms they leave out set to zero. The 8:1:1
split is by subject (the paper does not say), with ``--seed``. ``--fold k``
takes fold k of a subject-wise cross-validation instead: the sorted subjects
are cut into ``--folds`` groups, group k is the test set and the next group
the validation set. Give each split its own ``--out``, since the
distillation runs load the models trained on the same split. The checkpoint
kept is the one with the best validation macro-F1. ``--class-weights``
weights the cross-entropy of the teacher and the student trained alone as
the SalientSleepNet paper does; SleepKD's hard-label term is unweighted.

Data: Sleep-EDF Database Expanded v1.0.0, open access
(https://physionet.org/content/sleep-edfx/1.0.0/). ``--root`` is the folder
with ``SC-subjects.xls`` and ``sleep-cassette/``; Sleep-EDF-20 is its 39
nights of subjects 0-19 (SC40xx-SC41xx), and only those should be present.
ISRUC-Sleep subgroup III, open access (https://sleeptight.isr.uc.pt/), with
``--dataset isruc``: ``--root`` is the extracted ``ISRUC-Sleep-III`` folder
of its 10 subjects, see :class:`~pyhealth.datasets.ISRUCDataset`. Only
Sleep-EDF-20 has been run with SalientSleepNet; the results below are for it.

Run: ``python examples/eeg/sleep_staging/sleepkd_salientsleepnet.py
--root /path/to/sleep-edfx --run teacher``. On an Apple M4 Pro (``--device
mps``), each run takes 18 to 27 minutes.

Results on Sleep-EDF-20, with ``--seed`` 0 and 1 (two subject splits, each
with a test set of 2 subjects): accuracy and macro-F1 per seed, their means
with Cohen's kappa, and the paper's Table 2 (accuracy and macro-F1)::

                   seed 0       seed 1       mean               paper
    teacher        87.8  81.8   85.9  77.7   86.9  79.8  81.0
    student        87.9  82.0   85.6  76.7   86.7  79.3  80.7
    kd             88.0  82.4   87.8  78.8   87.9  80.6  82.5   83.62  78.93
    fitnets        87.8  82.0   86.4  77.9   87.1  79.9  81.3   85.33  80.21
    sleepkd_noTA   86.8  80.0   87.4  79.3   87.1  79.7  81.2
    takd_ta        88.1  83.5   87.9  80.0   88.0  81.8  82.7
    takd           86.8  81.0   86.7  79.4   86.8  80.2  80.8   85.57  80.74
    sleepkd_ta     88.5  82.6   88.0  78.9   88.2  80.8  82.8
    sleepkd        87.2  80.7   87.7  79.1   87.5  79.9  81.8   87.05  81.40

The SleepKD student reaches the paper's accuracy (87.5 against 87.05) with
a lower macro-F1 (79.9 against 81.40), and every baseline is above the
paper's accuracy. Distillation helps on seed 1, where every distilled
student beats the student trained alone by 0.8 to 2.2 points of accuracy,
but not on seed 0, where the student alone already matches the teacher. On
the means all students lie within 1.2 points of accuracy of each other and
plain KD does as well as SleepKD; two splits of 2 test subjects cannot rank
the methods.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import (
    ISRUCDataset,
    SleepEDFDataset,
    get_dataloader,
    split_by_patient,
    split_by_subject,
)
from pyhealth.models import SalientSleepNet, SleepKD
from pyhealth.tasks import SleepStagingSequenceISRUC, SleepStagingSequenceSleepEDF
from pyhealth.trainer import Trainer

SIZES = {"teacher": 5, "assistant": 3, "student": 2}
CLASS_WEIGHTS = (1.0, 1.8, 1.0, 1.2, 1.25)  # SalientSleepNet paper, Table 3
KD = {"alpha": 0.0, "beta": 0.0, "gamma": 0.4, "delta": 0.1}
FITNETS = {"alpha": 0.3, "beta": 0.0, "gamma": 0.4, "delta": 0.1}
SLEEPKD = {"alpha": 0.3, "beta": 0.2, "gamma": 0.4, "delta": 0.1}
# run: (size, run of the model to distill from or None, loss weights)
RUNS = {
    "teacher": ("teacher", None, None),
    "student": ("student", None, None),
    "kd": ("student", "teacher", KD),
    "fitnets": ("student", "teacher", FITNETS),
    "sleepkd_noTA": ("student", "teacher", SLEEPKD),
    "takd_ta": ("assistant", "teacher", KD),
    "takd": ("student", "takd_ta", KD),
    "sleepkd_ta": ("assistant", "teacher", SLEEPKD),
    "sleepkd": ("student", "sleepkd_ta", SLEEPKD),
}
METRICS = ["accuracy", "f1_macro", "cohen_kappa"]


def subject_fold(samples, fold, folds):
    """Train, validation and test parts of fold ``fold`` of ``folds``."""
    subjects = sorted(samples.patient_to_index, key=lambda s: (len(s), s))
    groups = np.array_split(np.array(subjects, dtype=object), folds)
    test, val = fold, (fold + 1) % folds
    train = [s for i, g in enumerate(groups) if i not in (test, val) for s in g]
    return split_by_subject(samples, [train, list(groups[val]), list(groups[test])])


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True)
    parser.add_argument("--run", required=True, choices=RUNS)
    parser.add_argument("--dataset", default="sleepedf", choices=["sleepedf", "isruc"])
    parser.add_argument("--out", default="sleepkd_salient_runs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--class-weights", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--fold", type=int, help="subject-wise fold, 0 to --folds - 1")
    parser.add_argument("--folds", type=int, default=10)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    if args.dataset == "isruc":
        dataset = ISRUCDataset(root=args.root)
        samples = dataset.set_task(SleepStagingSequenceISRUC(seq_len=20))
    else:
        dataset = SleepEDFDataset(root=args.root, subset="cassette")
        samples = dataset.set_task(SleepStagingSequenceSleepEDF(seq_len=20))
    if args.fold is None:
        train, val, test = split_by_patient(samples, [0.8, 0.1, 0.1], seed=args.seed)
    else:
        train, val, test = subject_fold(samples, args.fold, args.folds)
    print(f"windows: train {len(train)}, val {len(val)}, test {len(test)}")

    torch.manual_seed(args.seed)
    size, source, weights = RUNS[args.run]
    class_weights = CLASS_WEIGHTS if args.class_weights and source is None else None
    model = SalientSleepNet(
        dataset=samples, n_units=SIZES[size], class_weights=class_weights
    )
    trained = model
    if source is not None:
        teacher = SalientSleepNet(dataset=samples, n_units=SIZES[RUNS[source][0]])
        state = torch.load(out / f"{source}.pt", map_location="cpu", weights_only=True)
        # class weights are a buffer of the saved model, not needed to distill
        state.pop("class_weights", None)
        teacher.load_state_dict(state)
        trained = SleepKD(dataset=samples, teacher=teacher, student=model, **weights)

    trainer = Trainer(
        model=trained,
        metrics=METRICS,
        device=args.device,
        output_path=str(out / "logs"),
        exp_name=args.run,
    )
    batch_size = args.batch_size
    trainer.train(
        train_dataloader=get_dataloader(train, batch_size=batch_size, shuffle=True),
        val_dataloader=get_dataloader(val, batch_size=batch_size, shuffle=False),
        epochs=args.epochs,
        optimizer_params={"lr": args.lr},
        monitor="f1_macro",
    )
    scores = trainer.evaluate(get_dataloader(test, batch_size=batch_size, shuffle=False))
    print(f"{args.run} test: {scores}")

    torch.save(model.state_dict(), out / f"{args.run}.pt")
    result = {
        "run": args.run,
        "dataset": args.dataset,
        "seed": args.seed,
        "fold": args.fold,
        "epochs": args.epochs,
        "class_weights": class_weights is not None,
        **scores,
    }
    (out / f"{args.run}.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
