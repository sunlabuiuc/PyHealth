"""Compare 30- and 60-second wrist EDA windows with PyHealth's CNN on WESAD.

On one 9/3/3 participant split (train/validation/test, seed 0), test accuracy
and balanced accuracy were 55.31% and 56.65% at 30 s, and 55.68% and 57.14%
at 60 s. Shorter windows yielded more training updates over the same ten epochs.

    python examples/wesad_stress_classification_cnn.py

Author: William D'Onofrio
Paper: Contrastive Learning of Electrodermal Activity Representations for
Stress Detection. https://proceedings.mlr.press/v209/matton23a.html
"""

import argparse
import pickle
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
import torch

from pyhealth.datasets import PatientSplit, WESADDataset, get_dataloader
from pyhealth.models import CNN
from pyhealth.tasks import WESADStressClassification
from pyhealth.trainer import Trainer

SEED = 0


class TimeMajorWESAD(WESADStressClassification):
    """Transpose EDA to (time, channel) for the CNN."""

    def __call__(self, patient):
        samples = super().__call__(patient)
        for sample in samples:
            sample["signal"] = sample["signal"].T.contiguous()
        return samples


def make_demo(root):
    """Write small synthetic recordings in the WESAD archive layout."""
    rng = np.random.default_rng(SEED)
    states = np.repeat(np.array([1, 2], dtype=np.uint8), 120)
    with ZipFile(root / "WESAD.zip", "w", compression=ZIP_DEFLATED) as archive:
        for subject in range(2, 12):
            eda = np.repeat(states, 4) + rng.normal(0, 0.2, len(states) * 4)
            recording = {
                "label": np.repeat(states, 700),
                "signal": {"wrist": {"EDA": eda.astype(np.float32)[:, None]}},
            }
            archive.writestr(
                f"WESAD/S{subject}/S{subject}.pkl", pickle.dumps(recording)
            )


def compare(root, cache):
    dataset = WESADDataset(root=str(root), cache_dir=cache)
    split = PatientSplit(ratios=(0.6, 0.2, 0.2), seed=SEED)
    participants = None
    for seconds in (30, 60):
        train, val, test = dataset.set_task(
            TimeMajorWESAD(window_seconds=seconds), split=split, num_workers=1
        )
        with train, val, test:
            groups = tuple(sorted(part.patient_to_index) for part in (train, val, test))
            if participants is None:
                participants = groups
                print("Held-out test participants:", ", ".join(groups[2]))
            elif groups != participants:
                raise ValueError(
                    "Window lengths produced different participant splits."
                )

            torch.manual_seed(SEED)
            model = CNN(train, embedding_dim=16, hidden_dim=16, num_layers=1)
            trainer = Trainer(
                model,
                device="cpu",
                metrics=["accuracy", "balanced_accuracy"],
                enable_logging=False,
            )
            trainer.train(
                get_dataloader(train, batch_size=32, shuffle=True, seed=SEED),
                val_dataloader=get_dataloader(val, batch_size=32),
                epochs=10,
                optimizer_params={"lr": 0.001},
                monitor="loss",
                monitor_criterion="min",
            )
            scores = trainer.evaluate(get_dataloader(test, batch_size=32))
            print(
                f"{seconds}s | windows (train/val/test): {len(train)}/{len(val)}/{len(test)}"
                f" | accuracy: {scores['accuracy']:.4f}"
                f" | balanced accuracy: {scores['balanced_accuracy']:.4f}"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "path", nargs="?", type=Path, help="WESAD.zip (default: synthetic demo)"
    )
    path = parser.parse_args().path
    if path is not None and (path.name != "WESAD.zip" or not path.is_file()):
        parser.error(f"expected a path to an existing WESAD.zip, got {path}")
    torch.set_num_threads(2)
    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        if path is None:
            make_demo(work)
        compare(work if path is None else path.parent, work / "cache")
