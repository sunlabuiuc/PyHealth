"""Barttender on ChestX-ray14: compare the three modes, then check gIoU.

Paper:
    Singla, Isaac, and Patel. "Barttender: An approachable & interpretable way
    to compare medical imaging and non-imaging data." ML4H 2025.
    https://proceedings.mlr.press/v259/singla25a.html

Authors:
    Joshua Widjanarko (jwidjanarko3), Ashir Imran (aimran41)

What this script does
---------------------
1. MODE COMPARISON (the idea of the paper's Tables 1 and 2). It trains one
   DenseNet-121 per mode and prints the test AUROC of each:

       image       X-ray + bars (Image Barttender)
       blank       white image + the same bars (Blank Barttender)
       image_only  the X-ray alone

   If blank does as well as image, the bars hold all the information. If image
   beats blank, the X-ray adds something the bars do not have.

2. gIoU (the paper's Section 2.3). For the "image" model it makes an attention
   map of every test picture and scores how much attention each region gets:
   the image, and each bar.

3. EXTENSION (not in the paper). gIoU needs two settings the paper does not
   fully give: how much to blur, and how many pixels to keep as "attended". It
   reruns gIoU with other settings to see whether the conclusion changes.

How we know gIoU works
----------------------
By default the data is FABRICATED so that the right answer is known:

    bars_only   The label is the patient's sex. The images are random noise.
                Expected: gIoU is highest on the "sex" bar, and image_only
                cannot learn (AUROC near 0.5).
    image_only  The label is a bright square in the image. Age and sex are
                random. Expected: gIoU is highest on the "image" region, and
                blank cannot learn.

The script prints CHECK PASS or CHECK FAIL for each. It trusts a check only if
the model learned (AUROC of at least 0.9), because the attention of a model
that learned nothing means nothing.

How to run
----------
    # Fabricated data, CPU, roughly 10-20 minutes:
    python examples/chestxray14_barttender_densenet121.py

    # Real ChestX-ray14 (a folder with Data_Entry_2017_v2020.csv and images/):
    python examples/chestxray14_barttender_densenet121.py \
        --root /data/chestxray14 --image-size 224 --device cuda:0

Add ``--bar-fractions 0.1 0.2 0.3`` to also compare bar widths. Add
``--model resnet18`` for a faster run (any model of ``TorchvisionModel``).

Differences from the paper
--------------------------
ChestX-ray14 has age and sex but no race, and the paper uses CheXpert and
MIMIC. Compare the PATTERN of the results with the paper, not the numbers.

"""

import argparse
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import ChestXray14Dataset, PatientSplit, get_dataloader
from pyhealth.interpret.methods.basic_gradient import BasicGradientSaliencyMaps
from pyhealth.models import TorchvisionModel
from pyhealth.tasks import BarttenderChestXray14Classification
from pyhealth.tasks.barttender_giou import giou, summarize
from pyhealth.trainer import Trainer

MODES = ("image", "blank", "image_only")

# For each fabricated scenario: which region gIoU should pick, and which modes
# should learn ("high" AUROC) or cannot learn ("chance" AUROC).
SCENARIOS = {
    "bars_only": {
        "expected_region": "sex",
        "high": ("image", "blank"),
        "chance": ("image_only",),
    },
    "image_only": {
        "expected_region": "image",
        "high": ("image", "image_only"),
        "chance": ("blank",),
    },
}

# The two gIoU settings the paper leaves open (used by the extension).
FRACTIONS = (0.05, 0.1, 0.2)
BLUR_SIGMAS = (0.0, 1.0, 2.0)


"""Fabricated data."""

# The header of the real metadata file, copied exactly.
CSV_HEADER = (
    "Image Index,Finding Labels,Follow-up #,Patient ID,Patient Age,Patient Sex,"
    "View Position,OriginalImage[Width,Height],OriginalImagePixelSpacing[x,y],"
)


def write_fabricated_dataset(
    root: Path, scenario: str, n_patients: int, image_size: int, seed: int
) -> None:
    """Write fake X-rays and a metadata file, laid out like the real download.

    Every patient has one image. The label ("Cardiomegaly") is planted in the
    bars or in the image, depending on the scenario (see the top of the file).
    """
    rng = np.random.default_rng(seed)
    (root / "images").mkdir(parents=True)
    lines = [CSV_HEADER]
    for patient in range(1, n_patients + 1):
        sex = "M" if rng.random() < 0.5 else "F"
        age = int(rng.integers(20, 90))
        sick = sex == "M" if scenario == "bars_only" else rng.random() < 0.5

        pixels = rng.integers(0, 100, (image_size, image_size))  # dark noise
        if scenario == "image_only" and sick:
            side = image_size // 3
            start = (image_size - side) // 2
            pixels[start : start + side, start : start + side] = 255  # bright square
        name = f"{patient:08d}_000.png"
        Image.fromarray(pixels.astype(np.uint8)).save(root / "images" / name)

        finding = "Cardiomegaly" if sick else "No Finding"
        lines.append(
            f"{name},{finding},0,{patient},{age},{sex},PA,"
            f"{image_size},{image_size},0.143,0.143,"
        )
    (root / "Data_Entry_2017_v2020.csv").write_text("\n".join(lines) + "\n")


"""Training and testing one model."""


def auroc(labels: np.ndarray, probabilities: np.ndarray) -> float:
    """Area under the ROC curve, or NaN if the labels have only one class."""
    if len(set(labels.tolist())) < 2:
        return float("nan")
    return float(roc_auc_score(labels, probabilities))


def predict(model, dataset, batch_size: int):
    """The predicted probability and the true label of every picture."""
    model.eval()
    probabilities, labels = [], []
    with torch.no_grad():
        for batch in get_dataloader(dataset, batch_size=batch_size):
            output = model(**batch)
            probabilities.append(output["y_prob"].cpu().numpy().ravel())
            labels.append(output["y_true"].cpu().numpy().ravel())
    return np.concatenate(probabilities), np.concatenate(labels)


def train_one(dataset, mode: str, bar_fraction: float, args):
    """Build the pictures for one mode, train a model, and test it.

    Returns:
        The model, the training set, the test set, and the test AUROC.
    """
    task = BarttenderChestXray14Classification(
        disease=args.disease,
        mode=mode,
        image_size=args.image_size,
        bar_fraction=bar_fraction,
    )
    # Splitting inside set_task fits the processor on training patients only.
    train_set, val_set, test_set = dataset.set_task(
        task, split=PatientSplit(ratios=(0.6, 0.2, 0.2), seed=args.seed)
    )

    torch.manual_seed(args.seed)
    weights = None if args.weights == "none" else args.weights
    model = TorchvisionModel(
        dataset=train_set,
        model_name=args.model,
        model_config={"weights": weights},
    )
    trainer = Trainer(
        model=model, metrics=["roc_auc"], device=args.device, enable_logging=False
    )
    trainer.train(
        train_dataloader=get_dataloader(
            train_set, batch_size=args.batch_size, shuffle=True
        ),
        val_dataloader=get_dataloader(val_set, batch_size=args.batch_size),
        epochs=args.epochs,
    )
    probabilities, labels = predict(model, test_set, args.batch_size)
    return model, train_set, test_set, auroc(labels, probabilities)


"""Attention maps."""


class ModelScore(torch.nn.Module):
    """Lets ``BasicGradientSaliencyMaps`` talk to our model.

    That tool calls ``model(image=..., disease=...)`` and explains ``y_prob``.
    Our model uses other names, so this wrapper translates them. It also hands
    over the model's raw score (the logit) instead of the probability: a very
    confident model has a probability stuck near 0 or 1, where gradients
    vanish and the maps turn to noise.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.image_key = model.feature_keys[0]
        self.label_key = model.label_keys[0]

    def forward(self, image, disease=None):
        output = self.model(**{self.image_key: image, self.label_key: disease})
        return {"y_prob": output["logit"]}


def attention_maps(model, test_set, batch_size: int):
    """An attention map for every test picture, and the picture's label.

    Each map is, for every pixel, how strongly the model's score reacts when
    that pixel changes (the largest absolute gradient over the color channels).
    """
    image_key, label_key = model.feature_keys[0], model.label_keys[0]
    saliency = BasicGradientSaliencyMaps(
        ModelScore(model), image_key=image_key, label_key=label_key
    )
    maps, labels = [], []
    for batch in get_dataloader(test_set, batch_size=batch_size):
        result = saliency.attribute(**batch)
        maps.append(result[image_key].detach().cpu().numpy())
        labels.append(batch[label_key].numpy().ravel())
    return np.concatenate(maps), np.concatenate(labels)


"""Reporting."""


def report_auroc(rows, scenario) -> None:
    """Print the AUROC of every mode, and whether it matches what we expect."""
    print("\nAUROC on the test patients:")
    print(f"  {'mode':<12}{'bar width':>10}{'AUROC':>8}   expected")
    for mode, bar_fraction, score in rows:
        note = ""
        if scenario is not None:
            info = SCENARIOS[scenario]
            if mode in info["high"]:
                note = "high: " + ("ok" if score >= 0.8 else "UNEXPECTED")
            else:
                note = "chance: " + ("ok" if score <= 0.7 else "UNEXPECTED")
        print(f"  {mode:<12}{bar_fraction:>10.2f}{score:>8.3f}   {note}")


def report_giou(run, scenario) -> None:
    """Print the gIoU table, and (for fabricated data) whether it is right."""
    table = summarize(giou(run["maps"], run["layout"]), run["labels"])
    print("\ngIoU of the image-mode model (average over the test pictures):")
    print(f"  {'region':<8}{'all':>8}{'cases':>8}{'controls':>10}{'cases-ctrl':>12}")
    for region, row in table.items():
        print(
            f"  {region:<8}{row['all']:>8.3f}{row['cases']:>8.3f}"
            f"{row['controls']:>10.3f}{row['cases_minus_controls']:>12.3f}"
        )
    if scenario is None:
        return
    expected = SCENARIOS[scenario]["expected_region"]
    winner = max(table, key=lambda region: table[region]["all"])
    if run["auroc"] < 0.9:
        print(
            f"  CHECK SKIPPED: the model did not learn (AUROC {run['auroc']:.2f}), "
            "so its attention means nothing. Try more --epochs."
        )
    elif winner == expected:
        print(f"  CHECK PASS: '{expected}' has the highest gIoU, as planted.")
    else:
        print(f"  CHECK FAIL: expected '{expected}' to be highest, got '{winner}'.")


def report_sensitivity(run, scenario) -> None:
    """Extension: does the winning region depend on the two open gIoU settings?"""
    expected = "-" if scenario is None else SCENARIOS[scenario]["expected_region"]
    print("\nExtension: does the answer change with the gIoU settings?")
    print(f"  {'keep':>6}{'blur':>6}   {'highest region':<16}{'its gIoU':>9}")
    for fraction in FRACTIONS:
        for sigma in BLUR_SIGMAS:
            scores = giou(run["maps"], run["layout"], fraction, sigma)
            table = summarize(scores, run["labels"])
            winner = max(table, key=lambda region: table[region]["all"])
            mark = "" if expected == "-" else (" ok" if winner == expected else " !")
            print(
                f"  {fraction:>6.2f}{sigma:>6.1f}   {winner + mark:<16}"
                f"{table[winner]['all']:>9.3f}"
            )


def run_experiment(dataset, args, scenario) -> None:
    """Train every mode, then check gIoU on the image-mode model."""
    rows, run = [], None
    for bar_fraction in args.bar_fractions:
        for mode in MODES:
            print(f"\n--- training: mode={mode}, bar width={bar_fraction} ---")
            model, train_set, test_set, score = train_one(
                dataset, mode, bar_fraction, args
            )
            rows.append((mode, bar_fraction, score))
            first_width = bar_fraction == args.bar_fractions[0]
            if mode == "image" and first_width:
                maps, labels = attention_maps(model, test_set, args.batch_size)
                image_key = model.feature_keys[0]
                run = {
                    "maps": maps,
                    "labels": labels,
                    "layout": train_set.input_processors[image_key].layout,
                    "auroc": score,
                }
    report_auroc(rows, scenario)
    report_giou(run, scenario)
    report_sensitivity(run, scenario)


"""Main."""


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="real ChestX-ray14 folder; default: fabricated")
    parser.add_argument(
        "--disease", default="cardiomegaly", help="fabricated data uses cardiomegaly"
    )
    parser.add_argument("--model", default="densenet121")
    parser.add_argument("--image-size", type=int, help="default 64 (fake) or 224")
    parser.add_argument("--weights", help="'none' or 'DEFAULT'; default none (fake)")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--n-patients", type=int, default=240, help="fabricated only")
    parser.add_argument("--bar-fractions", type=float, nargs="+", default=[0.2])
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.image_size is None:
        args.image_size = 224 if args.root else 64
    if args.weights is None:
        args.weights = "DEFAULT" if args.root else "none"
    if not args.root and args.disease != "cardiomegaly":
        parser.error("Fabricated data uses cardiomegaly. Use --root for another disease.")
    return args


def main() -> None:
    args = parse_args()
    # Windows may hold memory-mapped PyHealth cache chunks until process exit.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=os.name == "nt") as tmp:
        if args.root:
            print(f"Real data: {args.root}")
            dataset = ChestXray14Dataset(
                root=args.root, cache_dir=str(Path(tmp) / "cache")
            )
            run_experiment(dataset, args, scenario=None)
            return
        for scenario in SCENARIOS:
            print(f"\n{'=' * 70}\nFABRICATED DATA, scenario '{scenario}'\n{'=' * 70}")
            root = Path(tmp) / scenario / "data"
            write_fabricated_dataset(
                root, scenario, args.n_patients, args.image_size, args.seed
            )
            dataset = ChestXray14Dataset(
                root=str(root), cache_dir=str(Path(tmp) / scenario / "cache")
            )
            run_experiment(dataset, args, scenario)


# PyHealth uses multiprocessing, so keep the entry point behind a main guard.
if __name__ == "__main__":
    main()
