"""Ablation: does the CausalGatedImputer stop false discoveries in proxy GWAS?

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

What this script does
---------------------
It runs the full PyHealth pipeline on simulated data:

    GWASProxySimDataset -> PhenotypeImputation task -> CausalGatedImputer
    -> Trainer -> impute the phenotype for the unlabeled people
    -> GWAS on the imputed phenotype -> TPR / FDR against the known truth

and compares three versions of the imputer in three causal worlds.

Worlds (``SimConfig.scenario``), 5 biomarkers each:

* ``mixed`` (``downstream_mixed``): genotype -> phenotype -> biomarkers, and
  biomarkers 1-2 are also moved by "bypass" variants that do not affect the
  phenotype. Biomarkers 3-5 are clean. This is the setting the model targets.
* ``clean`` (``downstream``): no bypass variants. Nothing to fix.
* ``all_faulty`` (``downstream_direct``): every biomarker has bypass variants.
  The paper's hardest case, where the model has no clean biomarker to use.

Versions:

* ``penalty off``: CausalGatedImputer with ``penalty_weight=0``, an ordinary
  gated linear imputer. This is the ablation baseline (Goal 2 removed).
* ``penalty on``: CausalGatedImputer with the bypass penalty (Goal 2). Its
  safeguard switches the penalty off when no biomarker looks clean.
* ``perfect filter``: least squares on the truly clean biomarkers only. It
  reads the answer key, so it is a reference point, not a usable method.

Scores (from :mod:`pyhealth.metrics.gwas_discovery`):

* TPR: share of the truly causal variants that the GWAS finds (higher is
  better).
* FDR: share of the GWAS discoveries that are not causal (lower is better).

How to run
----------
    python examples/gwas_proxy_sim_phenotype_imputation_causal_gated_imputer.py
    # fewer seeds / people for a quick check:
    python examples/gwas_proxy_sim_phenotype_imputation_causal_gated_imputer.py \\
        --seeds 1 --n-labeled 2000 --n-unlabeled 6000

Results
-------
Defaults: 5,000 labeled and 20,000 unlabeled people, 100 variants, 5
biomarkers, the rest of ``SimConfig`` at the authors' settings,
``penalty_weight=30``, 30 epochs, mean (sd) over 5 seeds:

    ==========  ==============  ===========  ===========
    World       Version         TPR          FDR
    ==========  ==============  ===========  ===========
    mixed       penalty off     0.75 (0.04)  0.21 (0.04)
    mixed       penalty on      0.72 (0.04)  0.00 (0.00)
    mixed       perfect filter  0.68 (0.04)  0.00 (0.00)
    clean       penalty off     0.74 (0.02)  0.00 (0.00)
    clean       penalty on      0.74 (0.02)  0.00 (0.00)
    clean       perfect filter  0.74 (0.02)  0.00 (0.00)
    all_faulty  penalty off     0.76 (0.03)  0.37 (0.06)
    all_faulty  penalty on      0.76 (0.03)  0.37 (0.06)
    all_faulty  perfect filter  n/a          n/a
    ==========  ==============  ===========  ===========

What the penalised model learned (dial x weight per biomarker, mean over
seeds): mixed [0.03, 0.03, 0.27, 0.26, 0.27] with 29 suspect variants on
average; clean [0.22, 0.23, 0.23, 0.22, 0.23]; all_faulty
[0.21, 0.22, 0.22, 0.20, 0.22] with 42 suspects and the safeguard on in
5 of 5 seeds.

Findings
--------
* Mixed world: the bypass penalty removes the false discoveries
  (FDR 0.21 -> 0.00) at almost the same TPR (0.75 -> 0.72). It turns the
  two contaminated biomarkers down to about a tenth of the clean ones,
  without being told which they are. It finds more true variants than the
  perfect filter (0.72 vs 0.68), because it keeps a little of the
  contaminated biomarkers' useful signal instead of dropping them.
* Clean world: no cost. All three versions give the same TPR and FDR. In
  one seed a single chance suspect made the safeguard switch the penalty
  off, which changed nothing.
* All-faulty world: no clean biomarker exists, so the model cannot help.
  The safeguard switched the penalty off in every seed, so the result
  equals the baseline. Without the safeguard the penalty made FDR worse in
  our earlier runs, because leaning on fewer biomarkers stops their bypass
  signals from averaging out. This is the model's main limitation: it
  needs at least some clean biomarkers.
* Suspect detection uses only data a real study has (genotypes and
  biomarkers for everyone, the phenotype for the labeled people); the
  answer key is used only for scoring and for the perfect-filter
  reference.
"""

import argparse
import contextlib
import io
import logging
import tempfile
import warnings

import numpy as np
import torch

from pyhealth.datasets import GWASProxySimDataset, get_dataloader
from pyhealth.datasets.gwas_simulator import SimConfig
from pyhealth.metrics.gwas_discovery import (
    discovery_metrics,
    marginal_association_pvalues,
)
from pyhealth.models import CausalGatedImputer
from pyhealth.tasks import PhenotypeImputation
from pyhealth.trainer import Trainer

# Short world name -> simulator scenario.
WORLDS = {
    "mixed": "downstream_mixed",
    "clean": "downstream",
    "all_faulty": "downstream_direct",
}
VERSIONS = ["penalty off", "penalty on", "perfect filter"]


def build_bypass_table(dataset: GWASProxySimDataset):
    """Builds the model's bypass table from everyone's genotypes.

    The unlabeled people have no phenotype (NaN), so they only count towards
    the biomarker test, as in a real study.

    Args:
        dataset: The simulated dataset.

    Returns:
        ``(load, cov, suspects, labeled, unlabeled)``: the bypass table and
        the two cohorts from ``load_cohort``.
    """
    labeled = dataset.load_cohort("labeled")
    unlabeled = dataset.load_cohort("unlabeled")
    load, cov, suspects = CausalGatedImputer.bypass_table(
        genotypes=np.vstack([labeled["genotypes"], unlabeled["genotypes"]]),
        biomarkers=np.vstack([labeled["biomarkers"], unlabeled["biomarkers"]]),
        phenotype=np.concatenate([labeled["phenotype"], unlabeled["phenotype"]]),
    )
    return load, cov, suspects, labeled, unlabeled


def train_and_impute(
    train_samples,
    target_samples,
    target_ids: np.ndarray,
    load: np.ndarray,
    cov: np.ndarray,
    penalty_weight: float,
    epochs: int,
    seed: int,
):
    """Trains one CausalGatedImputer and imputes the target people.

    Args:
        train_samples: Labeled samples (from ``set_task``).
        target_samples: Unlabeled samples to impute.
        target_ids: Person ids, in the order the predictions should follow.
        load: First table from ``CausalGatedImputer.bypass_table``.
        cov: Second table from ``CausalGatedImputer.bypass_table``.
        penalty_weight: 0 for the baseline, above 0 for the bypass penalty.
        epochs: Training epochs.
        seed: Torch seed, so runs are reproducible.

    Returns:
        ``(proxy, model)``: one imputed phenotype per target person, and the
        trained model.
    """
    torch.manual_seed(seed)
    # The safeguard may warn (and switch the penalty off) in all_faulty.
    model = CausalGatedImputer(
        train_samples, load=load, cov=cov, penalty_weight=penalty_weight
    )
    trainer = Trainer(model=model, enable_logging=False)
    # Silence the Trainer's per-epoch printing so the table stays readable.
    with contextlib.redirect_stdout(io.StringIO()):
        trainer.train(
            train_dataloader=get_dataloader(
                train_samples, batch_size=1024, shuffle=True
            ),
            epochs=epochs,
            optimizer_params={"lr": 0.05},
        )
        loader = get_dataloader(target_samples, batch_size=4096, shuffle=False)
        _, predictions, _, ids = trainer.inference(loader, return_patient_ids=True)
    by_id = {}
    for person_id, value in zip(ids, np.asarray(predictions).reshape(-1)):
        by_id[person_id] = value
    proxy = np.array([by_id[person_id] for person_id in target_ids])
    return proxy, model


def perfect_filter_proxy(labeled, unlabeled, clean_columns) -> np.ndarray:
    """Least squares on the truly clean biomarkers (uses the answer key).

    Args:
        labeled: Labeled cohort from ``load_cohort``.
        unlabeled: Unlabeled cohort from ``load_cohort``.
        clean_columns: Indices of the clean biomarkers.

    Returns:
        One imputed phenotype per unlabeled person.
    """
    design = np.column_stack(
        [np.ones(len(labeled["phenotype"])), labeled["biomarkers"][:, clean_columns]]
    )
    coefficients = np.linalg.lstsq(design, labeled["phenotype"], rcond=None)[0]
    return unlabeled["biomarkers"][:, clean_columns] @ coefficients[1:]


def run_one(world: str, seed: int, args, root: str) -> list:
    """Runs all versions for one world and one seed.

    Args:
        world: A key of ``WORLDS``.
        seed: Seed for the simulator and for torch.
        args: Parsed command-line arguments.
        root: Folder for this run's dataset files.

    Returns:
        One result row (a dict) per version.
    """
    config = SimConfig(
        scenario=WORLDS[world],
        n_labeled=args.n_labeled,
        n_unlabeled=args.n_unlabeled,
    )
    dataset = GWASProxySimDataset(root=root, config=config, seed=seed)
    train_samples = dataset.set_task(PhenotypeImputation(cohort="labeled"))
    target_samples = dataset.set_task(PhenotypeImputation(cohort="unlabeled"))
    load, cov, suspects, labeled, unlabeled = build_bypass_table(dataset)
    is_causal = dataset.get_truth()["causal_target"].to_numpy().astype(bool)

    proxies = {}
    notes = {}
    proxies["penalty off"], _ = train_and_impute(
        train_samples, target_samples, unlabeled["individual_id"],
        load, cov, 0.0, args.epochs, seed,
    )
    proxies["penalty on"], model = train_and_impute(
        train_samples, target_samples, unlabeled["individual_id"],
        load, cov, args.penalty_weight, args.epochs, seed,
    )
    # How much each biomarker really counts: dial x weight.
    weights = torch.sigmoid(model.gate_logits) * model.predictor.weight[0]
    notes["penalty on"] = {
        "weights": weights.detach().cpu().numpy(),
        "safeguard": model.all_contaminated,
    }

    # Which biomarkers are truly clean in this world (the answer key).
    if world == "mixed":
        clean_columns = list(range(config.n_bypass_biomarkers, config.n_biomarkers))
    elif world == "clean":
        clean_columns = list(range(config.n_biomarkers))
    else:
        clean_columns = []  # all_faulty: no clean biomarker exists
    if clean_columns:
        proxies["perfect filter"] = perfect_filter_proxy(
            labeled, unlabeled, clean_columns
        )

    rows = []
    for version, proxy in proxies.items():
        pvalues = marginal_association_pvalues(unlabeled["genotypes"], proxy)
        scores = discovery_metrics(pvalues, is_causal)
        rows.append(
            {
                "world": world,
                "seed": seed,
                "version": version,
                "tpr": scores["tpr"],
                "fdr": scores["fdr"],
                "suspects": len(suspects),
                **notes.get(version, {}),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--n-labeled", type=int, default=5000)
    parser.add_argument("--n-unlabeled", type=int, default=20000)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--penalty-weight", type=float, default=30.0)
    args = parser.parse_args()
    # Keep the output to the results: hide the Trainer's per-step log lines and
    # the safeguard's warning (the summary below reports when it fired).
    logging.getLogger("pyhealth").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", message="Every biomarker carries bypass")

    rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work_dir:
        for world in WORLDS:
            for seed in range(args.seeds):
                root = f"{work_dir}/{world}_{seed}"
                rows += run_one(world, seed, args, root)
                print(f"done: {world}, seed {seed}", flush=True)

    # Mean (sd) over seeds, one line per world and version.
    print()
    print(f"| {'World':10s} | {'Version':14s} | {'TPR':11s} | {'FDR':11s} |")
    print(f"|{'-' * 12}|{'-' * 16}|{'-' * 13}|{'-' * 13}|")
    for world in WORLDS:
        for version in VERSIONS:
            subset = [
                r for r in rows if r["world"] == world and r["version"] == version
            ]
            if not subset:
                print(f"| {world:10s} | {version:14s} | {'n/a':11s} | {'n/a':11s} |")
                continue
            tpr = np.array([r["tpr"] for r in subset])
            fdr = np.array([r["fdr"] for r in subset])
            print(
                f"| {world:10s} | {version:14s} | "
                f"{tpr.mean():.2f} ({tpr.std():.2f}) | "
                f"{fdr.mean():.2f} ({fdr.std():.2f}) |"
            )

    # What the penalised model learned, averaged over seeds.
    print()
    for world in WORLDS:
        subset = [
            r for r in rows if r["world"] == world and r["version"] == "penalty on"
        ]
        weights = np.mean([r["weights"] for r in subset], axis=0)
        fired = sum(r["safeguard"] for r in subset)
        suspects = np.mean([r["suspects"] for r in subset])
        print(
            f"{world:10s} effective weights {np.round(weights, 3)} | "
            f"suspects {suspects:.0f} | safeguard fired {fired}/{len(subset)}"
        )


if __name__ == "__main__":
    main()
