"""Fair vs. marginal conformal prediction on HAM10000 diagnosis.

Contributor: @nyilasmark10-lab

Compares standard (marginal) split conformal prediction with
``GroupConditionalConformal``, the method of Lu et al., "Fair Conformal Predictors
for Applications in Medical Imaging", AAAI 2022 (https://arxiv.org/abs/2109.04392,
code: https://github.com/clu5/AAAI-22), on the seven HAM10000 diagnoses. The paper
uses other datasets, so its numbers are not comparable.

A marginal predictor covers the true diagnosis for 1 - alpha of all images, but may
cover one patient group less often than another. Calibrating a threshold per group
gives every group that coverage, at the price of larger sets for harder groups.

The script trains one ResNet-18 on 60% of the lesions. It then splits the remaining
lesions into calibration and test halves at random, ``--repeats`` times, and prints
the test coverage and mean set size per sex and per age group as mean (std) over the
splits. A group's coverage in a single split is noisy, above all for small groups.

Without ``--root`` the script runs on a small synthetic dataset as a smoke test; its
numbers mean nothing. On the real data (open access, see ``HAM10000Dataset``; put the
Dataverse ``HAM10000_metadata.csv`` next to the ISIC 2018 folders):

    python examples/derm/fair_conformal_ham10000.py --root /path/to/isic2018_task3 \\
        --cache-dir /path/to/cache
"""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from medfair_ham10000 import write_synthetic_ham10000

from pyhealth.calib.predictionset import GroupConditionalConformal
from pyhealth.datasets import HAM10000Dataset, PatientSplit, get_dataloader
from pyhealth.metrics.prediction_set import miscoverage_overall_ps, size
from pyhealth.models import TorchvisionModel
from pyhealth.tasks import HAM10000Classification
from pyhealth.trainer import Trainer

ATTRIBUTES = ("sex", "age_group")


def predict(model, samples, batch_size: int) -> dict[str, np.ndarray]:
    """Returns y_prob, y_true, the lesion ids and the groups of every sample."""
    model.eval()
    columns = {k: [] for k in ("y_prob", "y_true", "patient_id", *ATTRIBUTES)}
    with torch.no_grad():
        for batch in get_dataloader(samples, batch_size):
            output = model(**batch)
            columns["y_prob"].extend(output["y_prob"].cpu().numpy())
            columns["y_true"].extend(output["y_true"].cpu().numpy())
            for key in ("patient_id", *ATTRIBUTES):
                columns[key].extend(batch[key])
    return {k: np.asarray(v) for k, v in columns.items()}


def split_by_lesion(lesions: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Returns a mask that puts a random half of the lesions in calibration."""
    unique = rng.permutation(np.unique(lesions))
    return np.isin(lesions, unique[: len(unique) // 2])


def prediction_sets(
    pred: dict[str, np.ndarray],
    is_cal: np.ndarray,
    groups: np.ndarray,
    alpha: float,
    score_type: str,
    seed: int,
) -> np.ndarray:
    """Calibrates one threshold per group and returns the sets of the test part."""
    conformal = GroupConditionalConformal(
        torch.nn.Identity(), alpha=alpha, score_type=score_type, random_state=seed
    )
    conformal.calibrate(
        scores=pred["y_prob"][is_cal],
        labels=pred["y_true"][is_cal],
        groups=groups[is_cal],
    )
    output = conformal(
        y_prob=torch.from_numpy(pred["y_prob"][~is_cal]), subgroup=groups[~is_cal]
    )
    return output["y_predset"].numpy()


def compare(
    pred: dict[str, np.ndarray],
    attribute: str,
    alpha: float = 0.1,
    score_type: str = "threshold",
    repeats: int = 100,
) -> pd.DataFrame:
    """Coverage and set size per group, one row per split, method and group."""
    groups = pred[attribute]
    # With everyone in one group the method is standard split conformal prediction.
    methods = {"marginal": np.full(len(groups), "all"), "fair": groups}
    rows = []
    for seed in range(repeats):
        is_cal = split_by_lesion(pred["patient_id"], np.random.default_rng(seed))
        y_true, test_groups = pred["y_true"][~is_cal], groups[~is_cal]
        for method, calibration_groups in methods.items():
            sets = prediction_sets(
                pred, is_cal, calibration_groups, alpha, score_type, seed
            )
            for group in ("all", *np.unique(groups)):
                mask = (test_groups == group) | (group == "all")
                if not mask.any():
                    continue
                miscoverage = miscoverage_overall_ps(sets[mask], y_true[mask])
                rows.append(
                    {
                        "method": method,
                        "group": group,
                        "images": int(mask.sum()),
                        "coverage": 1 - miscoverage,
                        "set size": size(sets[mask]),
                    }
                )
    return pd.DataFrame(rows)


def summarize(rows: pd.DataFrame, order: list[str]) -> pd.DataFrame:
    """Mean (std) over the splits, one row per group and one column per method."""
    grouped = rows.groupby(["group", "method"])
    mean, std = grouped.mean(), grouped.std(ddof=0)
    table = {"test images": rows.groupby("group")["images"].mean().round().astype(int)}
    for metric in ("coverage", "set size"):
        for method in ("marginal", "fair"):
            m = mean[metric].xs(method, level="method")
            s = std[metric].xs(method, level="method")
            table[f"{metric}, {method}"] = [f"{m[g]:.3f} ({s[g]:.3f})" for g in m.index]
    return pd.DataFrame(table).loc[[g for g in order if g in mean.index.levels[0]]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="ISIC 2018 Task 3 root; synthetic if unset")
    parser.add_argument("--cache-dir", help="PyHealth cache; temporary if unset")
    parser.add_argument("--alpha", type=float, default=0.1)
    parser.add_argument(
        "--score-type",
        default="threshold",
        choices=["threshold", "aps", "raps", "saps"],
    )
    parser.add_argument("--age-bins", type=int, nargs="+", default=[39, 59, 79])
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--no-pretrained", dest="pretrained", action="store_false")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        root = args.root
        if root is None:
            root = Path(tmp) / "isic2018"
            write_synthetic_ham10000(root, n_lesions=400, seed=0)
            args.image_size, args.epochs, args.pretrained = 32, 2, False
        elif not (Path(root) / "HAM10000_metadata.csv").exists():
            raise SystemExit(
                f"No HAM10000_metadata.csv in {root}; the task needs its age and "
                "sex columns (see HAM10000Dataset)."
            )
        dataset = HAM10000Dataset(
            root=str(root), cache_dir=args.cache_dir or str(Path(tmp) / "cache")
        )
        task = HAM10000Classification(
            image_size=args.image_size, demographics=True, age_bins=args.age_bins
        )
        train, heldout = dataset.set_task(
            task, split=PatientSplit((0.6, 0.4), seed=args.seed)
        )

        torch.manual_seed(args.seed)
        model = TorchvisionModel(
            dataset=train,
            model_name="resnet18",
            model_config={"weights": "DEFAULT" if args.pretrained else None},
        )
        # The number of epochs is fixed. Choosing it on the held-out lesions would
        # break the exchangeability of calibration and test images.
        Trainer(model=model, enable_logging=False).train(
            train_dataloader=get_dataloader(
                train, args.batch_size, shuffle=True, seed=args.seed
            ),
            epochs=args.epochs,
            optimizer_params={"lr": args.lr},
        )

        pred = predict(model, heldout, args.batch_size)
        accuracy = (pred["y_prob"].argmax(1) == pred["y_true"]).mean()
        print(
            f"{len(train)} training and {len(heldout)} held-out images, "
            f"held-out accuracy {accuracy:.3f}, target coverage {1 - args.alpha:g}"
        )
        orders = {"sex": ["F", "M"], "age_group": task.age_groups}
        for attribute in ATTRIBUTES:
            rows = compare(pred, attribute, args.alpha, args.score_type, args.repeats)
            print(f"\n{attribute}, mean (std) over {args.repeats} random splits")
            print(summarize(rows, ["all", *orders[attribute]]).to_string())
        for part in (train, heldout):
            part.close()


if __name__ == "__main__":
    main()
