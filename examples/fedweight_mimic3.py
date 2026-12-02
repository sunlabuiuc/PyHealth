"""Train FedWeight on eICU hospitals and test it on MIMIC-III.

Contributor: Rohit C Subhash (GitHub: @mysteryyoi), external contributor, no NetID

This is the cross-dataset experiment of the FedWeight paper (Zhu et al., npj
Digital Medicine 2025): the eICU sites are the sources and MIMIC-III is the
target. FedAvg and FedWeight are both trained on the eICU sites; FedWeight
also weights each eICU patient by how typical they are of MIMIC-III.

:class:`~pyhealth.tasks.FedWeightMortalityMIMIC3` gives the MIMIC-III stays
the eICU task's features, with the drugs matched to eICU's HICL codes by name
(:func:`~pyhealth.tasks.fedweight_mimic3.eicu_drug_codes`). The MIMIC-III
samples go through the processors fitted on the eICU samples, so both share
the drug vocabulary and the lab standardization, and no MIMIC-III patient
shapes them. MIMIC-III is halved by patient: the validation half fits the
target's density estimator and picks the stopping round, the test half
scores the model.

With the open demos (no credentials):
https://physionet.org/content/eicu-crd-demo/2.0.1/ and
https://physionet.org/content/mimiciii-demo/1.4/ ::

    python examples/fedweight_mimic3.py \\
        --eicu-root /path/to/eicu-crd-demo/2.0.1 \\
        --mimic3-root /path/to/mimiciii-demo/1.4

The demos have no single hospital big enough, so the eICU sites are US
regions, as in ``examples/fedweight_eicu.py``; with the full eICU, add
``--sites hospital --num-sites 10``. The MIMIC-III demo has about 70 eligible
stays, so its numbers check that the pipeline runs end to end; they do not
reproduce the paper. The learning rates default to 1e-3 for the same reason
as in ``examples/fedweight_eicu.py``.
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

from pyhealth.datasets import MIMIC3Dataset, eICUDataset, get_dataloader
from pyhealth.models import FedWeight
from pyhealth.models.fedweight import train_fedweight
from pyhealth.tasks import FedWeightMortalityEICU, FedWeightMortalityMIMIC3
from pyhealth.tasks.fedweight_mimic3 import eicu_drug_codes


def eicu_sites(samples, sites: str, num_sites: int, root: str) -> dict[str, list]:
    """Groups the eICU sample indices by site, keeping the largest ones."""
    regions = {}
    if sites == "region":
        table = pd.read_csv(next(Path(root).glob("hospital.csv*")), dtype=str)
        regions = dict(zip(table["hospitalid"], table["region"].fillna("Unknown")))
    groups = defaultdict(list)
    for index in range(len(samples)):
        hospital = samples[index]["hospital_id"]
        groups[regions.get(hospital, "Unknown") if regions else hospital].append(index)
    groups.pop("Unknown", None)
    largest = sorted(groups, key=lambda name: len(groups[name]), reverse=True)
    return {name: groups[name] for name in largest[:num_sites]}


def split_target(samples, seed: int) -> tuple[list[int], list[int]]:
    """Halves the target by patient, keeping the death rate in both halves."""
    indices = list(range(len(samples)))
    labels = [int(samples[i]["mortality"]) for i in indices]
    groups = [samples[i]["patient_id"] for i in indices]
    folds = StratifiedGroupKFold(n_splits=2, shuffle=True, random_state=seed)
    first, second = next(folds.split(indices, labels, groups))
    return list(first), list(second)


def drugs_per_stay(samples) -> float:
    """Mean number of drug codes per sample."""
    vocab = samples.input_processors["codes"].label_vocab
    drug_columns = [i for token, i in vocab.items() if str(token).startswith("drug:")]
    counts = [
        float(samples[i]["codes"][drug_columns].sum()) for i in range(len(samples))
    ]
    return float(np.mean(counts))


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
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--eicu-root", required=True, help="eICU CSV folder.")
    parser.add_argument("--mimic3-root", required=True, help="MIMIC-III CSV folder.")
    parser.add_argument("--sites", choices=("region", "hospital"), default="region")
    parser.add_argument("--num-sites", type=int, default=4)
    parser.add_argument(
        "--no-chartevents",
        action="store_true",
        help="Skip MIMIC-III chartevents (large in the full data); no BMI then.",
    )
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--local-epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--vae-lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, default=5)
    args = parser.parse_args()

    # The sample caches stay open until the process exits; on Windows they
    # cannot be deleted before then, so a failed cleanup is not an error.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        eicu = eICUDataset(
            root=args.eicu_root,
            tables=["medication", "lab"],
            cache_dir=Path(tmp) / "eicu",
            num_workers=1,
        )
        samples = eicu.set_task(FedWeightMortalityEICU(), num_workers=1)
        sites = eicu_sites(samples, args.sites, args.num_sites, args.eicu_root)
        sources = {name: samples.subset(indices) for name, indices in sites.items()}

        tables = ["prescriptions", "labevents"]
        if not args.no_chartevents:
            tables.append("chartevents")
        mimic3 = MIMIC3Dataset(
            root=args.mimic3_root,
            tables=tables,
            cache_dir=Path(tmp) / "mimic3",
            num_workers=1,
        )
        task = FedWeightMortalityMIMIC3(
            drug_codes=eicu_drug_codes(args.eicu_root),
            codes=samples.input_processors["codes"].label_vocab,
        )
        target = mimic3.set_task(
            task,
            num_workers=1,
            input_processors=samples.input_processors,
            output_processors=samples.output_processors,
        )

        for name, indices in sites.items():
            deaths = sum(int(samples[i]["mortality"]) for i in indices)
            print(f"source {name}: {len(indices)} stays, {deaths} deaths")
        deaths = sum(int(target[i]["mortality"]) for i in range(len(target)))
        print(f"target MIMIC-III: {len(target)} stays, {deaths} deaths")
        print(
            f"drug codes per stay: eICU {drugs_per_stay(samples):.1f}, "
            f"MIMIC-III {drugs_per_stay(target):.1f}"
        )
        if deaths < 2:
            raise SystemExit("The target needs at least two deaths, one per half.")

        scores = defaultdict(list)
        for seed in range(args.seeds):
            val_indices, test_indices = split_target(target, seed)
            val, test = target.subset(val_indices), target.subset(test_indices)
            for method, reweight in (("FedAvg", False), ("FedWeight", True)):
                torch.manual_seed(seed)
                model = FedWeight(samples)
                result = train_fedweight(
                    model,
                    sources,
                    target=val,
                    val=val,
                    rounds=args.rounds,
                    local_epochs=args.local_epochs,
                    lr=args.lr,
                    patience=args.patience,
                    reweight=reweight,
                    vae_fit_kwargs={"epochs": args.vae_epochs, "lr": args.vae_lr},
                    seed=seed,
                )
                auprc, auroc = evaluate(model, test)
                scores[method].append((auprc, auroc))
                spread = ""
                if reweight:
                    weights = torch.cat(list(result["weights"].values()))
                    spread = f", weights {weights.min():.2f}-{weights.max():.2f}"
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
