"""Weight positive examples for a rare binary outcome.

With 10% positives, the plain loss lets a model score well by leaning towards
"negative". ``("binary", {"pos_weight": "balanced"})`` in the output schema
weights each positive by the negative/positive ratio of the samples the label
processor is fitted on, here the training split. The script trains both and
reports held-out scores side by side; how much weighting helps depends on the
data. It also pushes predicted probabilities up, so check calibration before
reading them as risks.

Runs in under a minute on CPU with synthetic data; no download.

Usage:
    python examples/imbalanced_outcome_pos_weight.py
"""

import random

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RNN
from pyhealth.trainer import Trainer


def make_samples(n=400, seed=0):
    rng = random.Random(seed)
    samples = []
    for i in range(n):
        label = int(rng.random() < 0.10)  # rare outcome
        codes = rng.sample(["A", "B", "C", "D", "E", "F"], 3)
        if label and rng.random() < 0.8:
            codes.append("RISK")  # a code that marks most positives
        samples.append({"patient_id": f"p{i}", "codes": codes, "label": label})
    return samples


def make_splits(samples, label_schema):
    """Fits processors on the training samples only and reuses them for test."""
    train = create_sample_dataset(
        samples=samples["train"],
        input_schema={"codes": "sequence"},
        output_schema={"label": label_schema},
        dataset_name="imbalanced_demo",
    )
    test = create_sample_dataset(
        samples=samples["test"],
        input_schema={"codes": "sequence"},
        output_schema={"label": label_schema},
        dataset_name="imbalanced_demo",
        input_processors=train.input_processors,
        output_processors=train.output_processors,
    )
    return train, test


def train_and_evaluate(train, test):
    torch.manual_seed(0)
    model = RNN(dataset=train)
    trainer = Trainer(
        model=model, metrics=["pr_auc", "recall", "f1"], enable_logging=False
    )
    trainer.train(get_dataloader(train, batch_size=32, shuffle=True), epochs=5)
    scores = trainer.evaluate(get_dataloader(test, batch_size=64))
    pos_weight = model.label_processor.weight
    weight = None if pos_weight is None else round(float(pos_weight), 2)
    return weight, {k: round(v, 3) for k, v in scores.items()}


def main():
    samples = make_samples()  # one sample per patient
    random.Random(0).shuffle(samples)
    cut = int(0.8 * len(samples))
    samples = {"train": samples[:cut], "test": samples[cut:]}
    for label_schema in ("binary", ("binary", {"pos_weight": "balanced"})):
        train, test = make_splits(samples, label_schema)
        weight, scores = train_and_evaluate(train, test)
        print(f"pos_weight={weight}: {scores}")


if __name__ == "__main__":
    main()
