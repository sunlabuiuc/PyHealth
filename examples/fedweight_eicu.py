"""Compare FedWeight with FedAvg for ICU mortality at a held-out eICU site.

Each source site trains locally and only model parameters are averaged. The
target site is split in half: its validation half picks the stopping round, and
the test half scores the model. FedWeight differs from FedAvg only in weighting
each source patient by how typical they are of the target site.

The target is halved by patient, and its density estimator and early stopping
see only the validation half. One thing does use the test patients: the drug
vocabulary and the lab means and standard deviations are fitted on every
site's samples, test half included, to give all sites one feature definition
(the paper gets that from its harmonised drug panel). Labels never are.

The paper (Zhu et al., npj Digital Medicine 2025) uses the ten largest eICU
hospitals as sites. On the open eICU demo (about 2,500 stays, no
credentials; https://physionet.org/content/eicu-crd-demo/2.0.1/) no single
hospital is big enough, so the default sites are US regions::

    python examples/fedweight_eicu.py --root /path/to/eicu-crd-demo/2.0.1

With the full eICU, use the paper's sites::

    python examples/fedweight_eicu.py --root /path/to/eicu-crd/2.0 \\
        --sites hospital --num-sites 10

The learning rates default to 1e-3, ten to twenty times the authors' eICU
settings (``train_fedweight``'s defaults), because the demo has about a
hundredth of their data: at 1e-4 the predictor barely moves from chance, and at
5e-5 the density estimators barely move the weights from 1. The numbers on the
demo check that the method runs end to end; they do not reproduce the paper.

Usage:
    python examples/fedweight_eicu.py --root /path/to/eicu
"""

import argparse
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

from pyhealth.datasets import eICUDataset, get_dataloader
from pyhealth.models import FedWeight
from pyhealth.models.fedweight import train_fedweight
from pyhealth.tasks import FedWeightMortalityEICU


def hospital_regions(root: str) -> dict[str, str]:
    """Maps hospital ids to their US region, from eICU's hospital table."""
    path = next(Path(root).glob("hospital.csv*"))
    table = pd.read_csv(path, dtype=str)
    return dict(zip(table["hospitalid"], table["region"].fillna("Unknown")))


def site_indices(samples, sites: str, num_sites: int, root: str) -> dict[str, list]:
    """Groups sample indices by site, keeping the largest ``num_sites``."""
    regions = hospital_regions(root) if sites == "region" else {}
    groups = defaultdict(list)
    for index in range(len(samples)):
        hospital = samples[index]["hospital_id"]
        groups[regions.get(hospital, "Unknown") if regions else hospital].append(index)
    groups.pop("Unknown", None)
    largest = sorted(groups, key=lambda name: len(groups[name]), reverse=True)
    return {name: groups[name] for name in largest[:num_sites]}


def split_target(samples, indices, labels, seed):
    """Halves the target by patient, keeping the death rate in both halves."""
    groups = [samples[i]["patient_id"] for i in indices]
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    first, second = next(folds.split(indices, labels, groups))
    return [indices[i] for i in first], [indices[i] for i in second]


@torch.no_grad()
def evaluate(model, dataset) -> tuple[float, float]:
    """Average precision and AUROC on a dataset."""
    model.eval()
    probs, labels = [], []
    for batch in get_dataloader(dataset, batch_size=256):
        output = model(**batch)
        probs.append(output["y_prob"].cpu())
        labels.append(output["y_true"].cpu())
    y_prob = torch.cat(probs).numpy().ravel()
    y_true = torch.cat(labels).numpy().ravel()
    return average_precision_score(y_true, y_prob), roc_auc_score(y_true, y_prob)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, help="eICU CSV folder.")
    parser.add_argument("--sites", choices=("region", "hospital"), default="region")
    parser.add_argument("--num-sites", type=int, default=4)
    parser.add_argument(
        "--target", default=None, help="Target site; default the largest."
    )
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--vae-lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        dataset = eICUDataset(
            root=args.root,
            tables=["medication", "lab"],
            cache_dir=Path(tmp) / "cache",
            num_workers=1,
        )
        samples = dataset.set_task(FedWeightMortalityEICU(), num_workers=1)
        sites = site_indices(samples, args.sites, args.num_sites, args.root)
        target = args.target or next(iter(sites))
        if target not in sites:
            raise SystemExit(f"Unknown target {target!r}; sites are {sorted(sites)}.")
        for name, indices in sites.items():
            deaths = sum(int(samples[i]["mortality"]) for i in indices)
            role = "target" if name == target else "source"
            print(f"{role:6} {name}: {len(indices)} stays, {deaths} deaths")

        target_indices = sites[target]
        labels = [int(samples[i]["mortality"]) for i in target_indices]
        if sum(labels) < 2 or len(sites) < 2:
            raise SystemExit(
                "Need a target with at least two deaths, one per half, and a "
                "source site; pick another --target or a bigger dataset."
            )
        sources = {
            name: samples.subset(indices)
            for name, indices in sites.items()
            if name != target
        }
        scores = defaultdict(list)
        for seed in range(args.seeds):
            val_indices, test_indices = split_target(
                samples, target_indices, labels, seed
            )
            for method, reweight in (("FedAvg", False), ("FedWeight", True)):
                torch.manual_seed(seed)
                model = FedWeight(samples)
                result = train_fedweight(
                    model,
                    sources,
                    target=samples.subset(val_indices),
                    val=samples.subset(val_indices),
                    rounds=args.rounds,
                    local_epochs=args.local_epochs,
                    lr=args.lr,
                    patience=args.patience,
                    reweight=reweight,
                    vae_fit_kwargs={"epochs": args.vae_epochs, "lr": args.vae_lr},
                    seed=seed,
                )
                auprc, auroc = evaluate(model, samples.subset(test_indices))
                scores[method].append((auprc, auroc))
                spread = ""
                if reweight:
                    all_weights = torch.cat(list(result["weights"].values()))
                    spread = (
                        f", weights {all_weights.min():.2f}-{all_weights.max():.2f}"
                    )
                print(
                    f"seed {seed} {method}: AUPRC {auprc:.3f} AUROC {auroc:.3f}, "
                    f"best round {result['best_round']}{spread}"
                )
        for method, values in scores.items():
            auprc, auroc = np.array(values).T
            print(
                f"{method}: AUPRC {auprc.mean():.3f} +/- {auprc.std():.3f}, "
                f"AUROC {auroc.mean():.3f} +/- {auroc.std():.3f}"
            )


if __name__ == "__main__":
    main()
