"""Train CEHR-GPT on OMOP data, sample synthetic patients and score them.

The defaults are a quick run on PyHealth's small OMOP test files. For a real
run, use the open MIMIC-IV demo in OMOP (100 patients, no credentials):
https://physionet.org/content/mimic-iv-demo-omop/0.9/ ::

    python examples/cehrgpt_omop.py --root /path/to/1_omop_data_csv \\
        --n-layer 4 --lr 1e-3 --epochs 100 --num-samples 200

Pang et al. (arXiv:2402.04400) trained on 2.3M patients of Columbia's OMOP
data, which is not public, so their numbers cannot be reproduced here, and a
100-patient demo will not come close to them. This script runs their
pipeline end to end: train, sample from real demographic prompts at
``top_p`` 0.95, keep the timelines that decode, then compare them with the real
training patients on concept prevalence and the privacy metrics of
:mod:`pyhealth.metrics.generative`.

Usage:
    python examples/cehrgpt_omop.py
"""

import argparse
import tempfile
from pathlib import Path

import torch

from pyhealth.datasets import OMOPDataset, PatientSplit, get_dataloader
from pyhealth.metrics.generative import evaluate_synthetic_ehr
from pyhealth.metrics.generative.utility import compute_prevalence_metrics
from pyhealth.models import CEHRGPT
from pyhealth.tasks import (
    CEHRGPTTimelineOMOP,
    decode_cehrgpt_timeline,
    to_evaluation_dataframe,
)
from pyhealth.trainer import Trainer

TEST_OMOP = Path(__file__).resolve().parents[1] / "test-resources" / "omop"


def visit_records(people):
    """Turns decoded people into ``{"visits": [[code, ...]]}`` records.

    Visits without concepts are left out, and so are people left with none.
    """
    records = []
    for person in people:
        visits = [
            [str(concept) for _, concept in visit["events"]]
            for visit in person["visits"]
            if visit["events"]
        ]
        if visits:
            records.append({"visits": visits})
    return records


def decode_all(timelines):
    """Decodes timelines, dropping those that do not decode."""
    people = (decode_cehrgpt_timeline(tokens) for tokens in timelines)
    return [person for person in people if person is not None]


def real_records(dataset, task, part):
    """Records of the real patients in one part of the split."""
    timelines = [
        sample["concept_ids"]
        for patient_id in part.patient_to_index
        for sample in task(dataset.get_patient(patient_id))
    ]
    return visit_records(decode_all(timelines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=str(TEST_OMOP), help="OMOP CSV folder.")
    parser.add_argument("--n-layer", type=int, default=16)
    parser.add_argument("--n-head", type=int, default=8)
    parser.add_argument("--n-embd", type=int, default=128)
    parser.add_argument("--n-positions", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-samples", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    with tempfile.TemporaryDirectory() as tmp:
        dataset = OMOPDataset(
            root=args.root,
            tables=["condition_occurrence", "procedure_occurrence", "drug_exposure"],
            cache_dir=Path(tmp) / "cache",
            num_workers=1,
        )
        task = CEHRGPTTimelineOMOP()
        # The split fits the vocabulary on the training patients only.
        train, test = dataset.set_task(
            task, split=PatientSplit(ratios=(0.8, 0.2), seed=args.seed), num_workers=1
        )
        print("training and held-out patients:", len(train), len(test))

        model = CEHRGPT(
            train,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            n_positions=args.n_positions,
        )
        trainer = Trainer(model=model, enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(
                train, batch_size=args.batch_size, shuffle=True
            ),
            epochs=args.epochs,
            optimizer_params={"lr": args.lr},
        )
        held_out = trainer.evaluate(get_dataloader(test, batch_size=args.batch_size))
        print("next-token loss on held-out timelines:", round(held_out["loss"], 4))

        synthetic = model.generate(
            num_samples=args.num_samples, top_p=args.top_p, seed=args.seed
        )
        decoded = decode_all(synthetic)
        print(f"timelines that decode: {len(decoded)}/{len(synthetic)}")
        synthetic_records = visit_records(decoded)
        if not synthetic_records:
            print("No synthetic timeline has concepts to score; train longer.")
            return

        train_df = to_evaluation_dataframe(real_records(dataset, task, train))
        test_df = to_evaluation_dataframe(real_records(dataset, task, test))
        syn_df = to_evaluation_dataframe(synthetic_records)
        print(
            "visits per patient, real vs synthetic:",
            round(train_df.groupby("id")["time"].nunique().mean(), 2),
            round(syn_df.groupby("id")["time"].nunique().mean(), 2),
        )

        scores = compute_prevalence_metrics(train_df, syn_df)
        size = min(len(train), len(test), len(synthetic_records))
        scores.update(
            evaluate_synthetic_ehr(
                train_df, test_df, syn_df, metrics="privacy", sample_size=size
            )
        )
        for name, (mean, std) in scores.items():
            print(f"{name}: {mean:.4f} +/- {std:.4f}")


if __name__ == "__main__":
    main()
