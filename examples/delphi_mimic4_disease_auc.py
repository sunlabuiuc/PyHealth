"""Train Delphi-2M on MIMIC-IV and report an AUC for every disease.

Model size, batch size, learning rate schedule and number of steps are those of
the paper (Shmatko et al., Nature 2025,
https://doi.org/10.1038/s41586-025-09529-3). Weight decay, beta2, the time floor
and the context length are not in its text and come from
``config/train_delphi.py`` in https://github.com/gerstung-lab/Delphi.

The checkpoints and ``disease_auc.csv`` go to ``--output-dir``.

The AUC follows the paper too. A model score is taken at the last visit before a
new diagnosis. For each disease, people who get it next are compared with people
of the same sex and five-year age group who never get it, and the AUC is averaged
over those groups.

What differs from the paper:

- MIMIC-IV only sees people when they are in hospital, so the paper's random "no
  event" tokens are left out: a gap between admissions does not mean that the
  person was healthy.
- MIMIC-IV has no BMI, smoking or alcohol answers at a fixed assessment date.
- A history longer than ``--max-seq-len`` keeps its last tokens. The reference
  code keeps the first ones.
- Diagnoses are dated at admission but coded at discharge, so ``DEATH`` after the
  last admission is easier to predict than it would be in practice.

Data: MIMIC-IV 2.2 or later needs credentialed access
(https://physionet.org/content/mimiciv/). The open demo has 100 patients, enough
to check that everything runs but far too few for meaningful AUCs:

    wget -r -N -c -np https://physionet.org/files/mimic-iv-demo/2.2/

Run from the repository root:

    python examples/delphi_mimic4_disease_auc.py --root /path/to/mimiciv/2.2

    # Demo: small run, one age group, more patients in the test split
    python examples/delphi_mimic4_disease_auc.py \\
        --root physionet.org/files/mimic-iv-demo/2.2 \\
        --steps 100 --eval-every 50 --split 0.5 0.1 0.4 --ages 18 120
"""

import argparse
import math
from itertools import pairwise
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import MIMIC4EHRDataset, get_dataloader, split_by_patient
from pyhealth.models import Delphi
from pyhealth.tasks import DelphiTrajectoryMIMIC4
from pyhealth.trainer import Trainer

SEXES = ("Female", "Male")


class WarmupCosineAdamW(torch.optim.AdamW):
    """AdamW whose learning rate warms up, then falls along a cosine.

    ``Trainer`` takes an optimizer class and no scheduler, so the schedule of the
    reference ``train.py`` lives in the optimizer.
    """

    def __init__(self, params, lr, min_lr, warmup_steps, total_steps, **kwargs):
        super().__init__(params, lr=lr, **kwargs)
        self.max_lr, self.min_lr = lr, min_lr
        self.warmup_steps, self.total_steps = warmup_steps, total_steps
        self.steps_done = 0

    def learning_rate(self, step):
        if step < self.warmup_steps:
            return self.max_lr * step / self.warmup_steps
        span = max(1, self.total_steps - self.warmup_steps)
        progress = min(1.0, (step - self.warmup_steps) / span)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.min_lr + cosine * (self.max_lr - self.min_lr)

    def step(self, closure=None):
        for group in self.param_groups:
            group["lr"] = self.learning_rate(self.steps_done)
        self.steps_done += 1
        return super().step(closure)


def full_histories(samples):
    """Keep each patient's longest sample.

    ``causal_sequence_loss`` already trains on every step of a sample, so one per
    patient is enough, as in the paper.
    """
    return samples.subset([max(rows) for rows in samples.patient_to_index.values()])


def prediction_points(samples, offset=0.1):
    """Find the samples to score and what happens next at each of them.

    Codes of one visit follow each other with no wait. The last sample before a
    visit is the one to score, and all codes of that visit are its outcomes. Codes
    within ``offset`` days of each other count as one visit, as in the reference.

    Returns:
        The sample indices, and one row per index and next code.
    """
    names = {v: k for k, v in samples.input_processors["codes"].code_vocab.items()}
    labels = samples.output_processors["next_code"].label_vocab
    labels = {index: label for label, index in labels.items()}
    sexes, indices, rows = {}, [], []
    for index, sample in enumerate(samples):
        patient = sample["patient_id"]
        if patient not in sexes:
            sexes[patient] = names[int(sample["codes"][0])]
        if float(sample["time_to_next"]) > offset:
            indices.append(index)
        elif not indices or rows[-1]["patient"] != patient:
            continue
        else:
            rows.append({**rows[-1], "code": labels[int(sample["next_code"])]})
            continue
        rows.append(
            {
                "point": len(indices) - 1,
                "patient": patient,
                "sex": sexes[patient],
                "age": float(sample["ages"][-1]) / 365.25,
                "code": labels[int(sample["next_code"])],
            }
        )
    return indices, pl.DataFrame(rows)


@torch.no_grad()
def score(model, loader):
    """Return the log rate of every label at each point, one row per sample."""
    model.eval()
    return torch.cat(
        [model(**batch)["logit"].float().cpu() for batch in loader]
    ).numpy()


def disease_auc(points, scores, label_vocab, ages, min_cases=2, seed=0):
    """Compute one AUC per disease, averaged over sex and age groups.

    Args:
        points: Rows from :func:`prediction_points`.
        scores: Log rates, one row per point and one column per label.
        label_vocab: Column of each code in ``scores``.
        ages: Edges of the age groups, in years.
        min_cases: Fewest cases and fewest controls for a group to count.
        seed: Seed for picking one point per person and group.

    Returns:
        A frame with ``code``, ``auc``, ``groups``, ``cases`` and ``controls``,
        most cases first.
    """
    rng = np.random.default_rng(seed)
    groups = []
    for sex in SEXES:
        for low, high in pairwise(ages):
            group = points.filter(
                pl.col("sex") == sex, pl.col("age") >= low, pl.col("age") < high
            )
            if group.height:
                # In random order, so that "first" below is a random point.
                visits = group.select("point", "patient").unique(maintain_order=True)
                groups.append((group, visits[rng.permutation(visits.height)]))
    rows = []
    for code, column in label_vocab.items():
        ever = points.filter(pl.col("code") == code)["patient"].unique()
        aucs, n_cases, n_controls = [], 0, 0
        for group, visits in groups:
            cases = group.filter(pl.col("code") == code).unique("patient")["point"]
            if len(cases) < min_cases:
                continue
            controls = visits.filter(~pl.col("patient").is_in(ever.implode())).unique(
                "patient", keep="first"
            )["point"]
            if len(controls) < min_cases:
                continue
            values = scores[np.concatenate([cases, controls]), column]
            truth = np.repeat([1, 0], [len(cases), len(controls)])
            aucs.append(roc_auc_score(truth, values))
            n_cases += len(cases)
            n_controls += len(controls)
        if aucs:
            rows.append((code, float(np.mean(aucs)), len(aucs), n_cases, n_controls))
    columns = ["code", "auc", "groups", "cases", "controls"]
    table = pl.DataFrame(rows, schema=columns, orient="row")
    return table.sort(["cases", "code"], descending=[True, False])


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Delphi-2M on MIMIC-IV")
    parser.add_argument("--root", required=True, help="folder that holds hosp/")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--output-dir", default="output/delphi_mimic4")
    parser.add_argument("--steps", type=int, default=200_000)
    parser.add_argument("--warmup-steps", type=int, default=1_000)
    parser.add_argument("--eval-every", type=int, default=1_000)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=96)
    parser.add_argument("--split", type=float, nargs=3, default=[0.8, 0.1, 0.1])
    parser.add_argument("--ages", type=float, nargs="+", default=[*range(40, 85, 5)])
    parser.add_argument("--min-cases", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)
    if args.steps % args.eval_every:
        parser.error("--steps must be a multiple of --eval-every")
    return args


def main(argv=None):
    args = parse_args(argv)
    torch.manual_seed(args.seed)
    dataset = MIMIC4EHRDataset(
        root=args.root, tables=["diagnoses_icd"], cache_dir=args.cache_dir
    )
    samples = dataset.set_task(
        DelphiTrajectoryMIMIC4(max_seq_len=args.max_seq_len, paper_tokens=True)
    )
    train, val, test = split_by_patient(samples, args.split, seed=args.seed)

    model = Delphi(samples, n_embd=120, n_layer=12, n_head=12, t_min=0.1)
    trainer = Trainer(
        model=model,
        metrics=["accuracy"],
        device=args.device,
        output_path=args.output_dir,
    )
    trainer.train(
        get_dataloader(full_histories(train), args.batch_size, shuffle=True),
        get_dataloader(full_histories(val), args.batch_size),
        epochs=args.steps // args.eval_every,
        steps_per_epoch=args.eval_every,
        optimizer_class=WarmupCosineAdamW,
        optimizer_params={
            "lr": 6e-4,
            "min_lr": 6e-5,
            "warmup_steps": min(args.warmup_steps, args.steps // 10),
            "total_steps": args.steps,
            "betas": (0.9, 0.99),
        },
        weight_decay=0.2,
        max_grad_norm=1.0,
        monitor="loss",
        monitor_criterion="min",
    )

    indices, points = prediction_points(test)
    scores = score(model, get_dataloader(test.subset(indices), args.batch_size))
    vocab = samples.output_processors["next_code"].label_vocab
    table = disease_auc(points, scores, vocab, args.ages, args.min_cases, args.seed)
    table.write_csv(Path(args.output_dir) / "disease_auc.csv")
    print(table)
    print(f"{table.height} diseases, mean AUC {table['auc'].mean() or math.nan:.3f}")
    return table


if __name__ == "__main__":
    main()
