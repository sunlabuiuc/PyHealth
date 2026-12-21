"""Forecast AUROC at larger dataset sizes with APEx-GP on ChestX-ray14.

What it shows:
    The APExGP model (Harvey et al., ML4H 2023, arXiv:2311.18025) trains
    classifiers on 60-360 radiographs, fits a Gaussian process to their test
    AUROC, and forecasts the AUROC, with a 95% interval, for larger training
    sets. Features are frozen ViT-B/16 embeddings from ViTEmbeddingProcessor,
    and the finding is effusion.

    The 8:1:1 patient split, 3 seeds and C values follow the paper. The
    classifier differs from the authors' (APExGP standardizes features and uses
    no class weights), so do not expect the paper's numbers.

Dataset:
    NIH ChestX-ray14 (open, no credentials). ``--root`` is the folder holding
    ``Data_Entry_2017_v2020.csv`` and ``images/``.

How to run (from the repository root):
    python examples/chestxray14_vit_apex_gp.py --root /path/to/chestxray14

    To download and try the first image archive only (4,999 images):
    python examples/chestxray14_vit_apex_gp.py --root ./cxr14 \\
        --download --partial

    Later runs on the same folder need only --root. ViT-B/16 weights are
    downloaded on first use. Encoding is slow without a GPU.
"""

import argparse
from pathlib import Path

import numpy as np

from pyhealth.datasets import ChestXray14Dataset
from pyhealth.models.apex_gp import APExGP
from pyhealth.processors import ViTEmbeddingProcessor
from pyhealth.tasks import ChestXray14BinaryClassification

TARGET_SIZES = (804, 1796, 4010, 8955, 20000)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="ChestX-ray14 folder")
    parser.add_argument("--download", action="store_true", help="fetch the data")
    parser.add_argument(
        "--partial", action="store_true", help="with --download, one archive only"
    )
    args = parser.parse_args()
    if args.partial and not args.download:
        parser.error("--partial only applies together with --download")
    if args.download:
        Path(args.root).mkdir(parents=True, exist_ok=True)

    dataset = ChestXray14Dataset(
        root=args.root, download=args.download, partial=args.partial
    )
    # Passed explicitly, or the dataset would use a plain ImageProcessor.
    # color_tolerance=None takes the first channel, as the authors do.
    samples = dataset.set_task(
        ChestXray14BinaryClassification(disease="effusion"),
        input_processors={"image": ViTEmbeddingProcessor(color_tolerance=None)},
    )

    # Runs the pilot experiment (patient-level splits) and fits the GP.
    model = APExGP(
        samples,
        n_seeds=3,
        split_fractions=(0.8, 0.1, 0.1),
        c_grid=np.logspace(5, -5, 11),
    ).fit()

    print("Measured pilot AUROC (mean over seeds):")
    pilot = model.pilot_results_
    for n, auroc in zip(pilot.sizes, pilot.auroc_mean):
        print(f"  n={int(n):>5}  {auroc:.3f}")

    print("APEx-GP forecast with 95% interval:")
    for n, mean, lower, upper in zip(
        TARGET_SIZES, *model.predict_interval(TARGET_SIZES)
    ):
        print(f"  n={n:>5}  {mean:.3f} [{lower:.3f}, {upper:.3f}]")


if __name__ == "__main__":
    main()
