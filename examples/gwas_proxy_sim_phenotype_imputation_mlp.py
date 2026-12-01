"""Ablation: which proxy model gives a trustworthy GWAS? (linear vs GBM vs MLP)

Authors:
    Tawheed Makhdoomi - tmakhdoomi3
    Habib Ezimokhai - hezimokhai6

Paper being reproduced:
    Mukherjee et al. (2025), "Causal considerations can determine the utility
    of machine learning assisted GWAS". CHIL 2025, PMLR volume 287.
    Link: https://proceedings.mlr.press/v287/mukherjee25a.html

What this script does:
    For each causal scenario (the paper's upstream, upstream_direct,
    downstream and downstream_direct, plus our downstream_mixed) it

    1. simulates a cohort with :class:`GWASProxySimDataset`,
    2. trains three "proxy" models that predict the phenotype from the
       biomarkers: a linear model (as in the authors' code), PyHealth's
       ``XGBoostModel`` (gradient-boosted trees) and PyHealth's ``MLP``,
    3. runs a simple GWAS (one regression per variant) on each proxy's
       predictions, and
    4. scores the discoveries against the known causal variants (TPR / FDR).

    A GWAS on the true phenotype ("gold") is shown for comparison.

    Every setting is repeated over several random seeds (``--n-seeds``,
    default 5), and the table shows the mean TPR / FDR with the range
    (min-max) across seeds. Each seed sets numpy, the simulator, the data
    loader, XGBoost and the PyTorch weight initialisation, so a run can be
    reproduced exactly. Use ``--n-seeds 1 --n-people 5000`` for a quick check.
"""

import argparse
import tempfile

import numpy as np
import torch

from pyhealth.datasets import GWASProxySimDataset, get_dataloader
from pyhealth.datasets.gwas_simulator import SCENARIOS, SimConfig
from pyhealth.metrics import discovery_metrics, marginal_association_pvalues
from pyhealth.models import MLP, XGBoostModel
from pyhealth.tasks import PhenotypeImputation
from pyhealth.trainer import Trainer


def fit_linear_proxy(
    train_biomarkers: np.ndarray, train_phenotype: np.ndarray, target: np.ndarray
) -> np.ndarray:
    """Fits ordinary least squares (as in the authors' code) and predicts.

    Args:
        train_biomarkers: Biomarkers of the labeled people, ``(n, k)``.
        train_phenotype: Their phenotype, ``(n,)``.
        target: Biomarkers of the people to predict, ``(n_target, k)``.

    Returns:
        Predicted phenotype for the target people, ``(n_target,)``.
    """
    # Add a column of ones so the model has an intercept.
    design = np.column_stack([np.ones(len(train_biomarkers)), train_biomarkers])
    coefficients = np.linalg.lstsq(design, train_phenotype, rcond=None)[0]
    target_design = np.column_stack([np.ones(len(target)), target])
    return target_design @ coefficients


def predict_in_order(
    model, samples, person_ids: np.ndarray, batch_size: int
) -> np.ndarray:
    """Predicts with a trained PyHealth model and puts results in ``person_ids`` order.

    Args:
        model: A trained PyHealth model.
        samples: The sample dataset to predict for (from ``set_task``).
        person_ids: The order the predictions should come back in.
        batch_size: Batch size for the data loader.

    Returns:
        One prediction per person, in the order of ``person_ids``.
    """
    loader = get_dataloader(samples, batch_size=batch_size, shuffle=False)
    trainer = Trainer(model=model, enable_logging=False)
    _, predictions, _, ids = trainer.inference(loader, return_patient_ids=True)
    by_id = {}
    for person_id, value in zip(ids, np.asarray(predictions).reshape(-1)):
        by_id[person_id] = value
    return np.array([by_id[person_id] for person_id in person_ids])


def run_one_setup(
    scenario: str,
    setup: str,
    n_people: int,
    epochs: int,
    seed: int,
    root: str,
) -> list[dict[str, object]]:
    """Runs the three proxies for one scenario and one setup.

    Args:
        scenario: One of the names in ``SCENARIOS``.
        setup: ``"in_sample"`` or ``"out_of_sample"``.
        n_people: Total number of simulated people.
        epochs: Training epochs for the MLP.
        seed: Random seed.
        root: Folder to write the simulated data into.

    Returns:
        One result row per method (gold, linear, gbm, mlp).
    """
    # Seed everything that is random, so the run can be repeated exactly.
    np.random.seed(seed)
    torch.manual_seed(seed)

    if setup == "in_sample":
        n_labeled, n_unlabeled = n_people, 0
    else:
        n_labeled = n_people // 5
        n_unlabeled = n_people - n_labeled
    config = SimConfig(scenario=scenario, n_labeled=n_labeled, n_unlabeled=n_unlabeled)
    dataset = GWASProxySimDataset(
        root=root, config=config, seed=seed, cache_dir=root + "/cache"
    )
    truth = dataset.get_truth()
    is_causal = truth["causal_target"].to_numpy()

    labeled = dataset.load_cohort("labeled")
    train_samples = dataset.set_task(PhenotypeImputation(cohort="labeled"))
    if n_unlabeled > 0:
        target = dataset.load_cohort("unlabeled")
        target_samples = dataset.set_task(PhenotypeImputation(cohort="unlabeled"))
    else:
        target = labeled  # in-sample: predict for the same people
        target_samples = train_samples

    predictions = {}

    # 1. Linear proxy.
    predictions["linear"] = fit_linear_proxy(
        labeled["biomarkers"], labeled["phenotype"], target["biomarkers"]
    )

    # 2. Gradient-boosted trees (PyHealth's XGBoostModel). Fitted in one call.
    gbm = XGBoostModel(
        train_samples,
        n_estimators=100,
        max_depth=3,
        learning_rate=0.1,
        objective="reg:squarederror",
        random_state=seed,
        n_jobs=1,
    )
    gbm.fit(get_dataloader(train_samples, batch_size=1024, shuffle=False))
    predictions["gbm"] = predict_in_order(
        gbm, target_samples, target["individual_id"], batch_size=1024
    )

    # 3. MLP (PyHealth's MLP). Trained with the Trainer.
    mlp = MLP(train_samples, embedding_dim=16, hidden_dim=32, n_layers=2)
    trainer = Trainer(model=mlp, enable_logging=False)
    trainer.train(
        train_dataloader=get_dataloader(
            train_samples, batch_size=256, shuffle=True, seed=seed
        ),
        epochs=epochs,
    )
    predictions["mlp"] = predict_in_order(
        mlp, target_samples, target["individual_id"], batch_size=1024
    )

    # GWAS on each proxy, scored against the known causal variants.
    rows = []
    genotypes = target["genotypes"]
    if n_unlabeled == 0:
        # Only possible in-sample, where the true phenotype is known.
        predictions = {"gold": target["phenotype"], **predictions}
    for method, proxy in predictions.items():
        pvalues = marginal_association_pvalues(genotypes, proxy)
        scores = discovery_metrics(pvalues, is_causal)
        rows.append(
            {
                "scenario": scenario,
                "setup": setup,
                "seed": seed,
                "method": method,
                "tpr": scores["tpr"],
                "fdr": scores["fdr"],
                "n_discoveries": scores["n_discoveries"],
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--n-people", type=int, default=25000)
    parser.add_argument(
        "--setup", choices=["in_sample", "out_of_sample", "both"], default="both"
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0, help="first seed")
    parser.add_argument("--n-seeds", type=int, default=5)
    args = parser.parse_args()
    seeds = range(args.seed, args.seed + args.n_seeds)

    setups = ["in_sample", "out_of_sample"] if args.setup == "both" else [args.setup]
    all_rows = []
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work_dir:
        for setup in setups:
            for scenario in SCENARIOS:
                for seed in seeds:
                    # One folder per simulation: the dataset refuses to reuse
                    # a folder made with another seed.
                    root = f"{work_dir}/{setup}_{scenario}_seed{seed}"
                    all_rows += run_one_setup(
                        scenario, setup, args.n_people, args.epochs, seed, root
                    )

    # Average over seeds for each (setup, scenario, method).
    print(f"Mean over {args.n_seeds} seed(s), range (min-max) in brackets")
    print(f"{'setup':14s} {'scenario':18s} {'method':7s} {'TPR':>17s} {'FDR':>17s}")
    groups = {}
    for row in all_rows:
        key = (row["setup"], row["scenario"], row["method"])
        groups.setdefault(key, []).append(row)
    for (setup, scenario, method), rows in groups.items():
        tpr = np.array([row["tpr"] for row in rows])
        fdr = np.array([row["fdr"] for row in rows])
        print(
            f"{setup:14s} {scenario:18s} {method:7s} "
            f"{tpr.mean():5.2f} [{tpr.min():.2f}-{tpr.max():.2f}] "
            f"{fdr.mean():5.2f} [{fdr.min():.2f}-{fdr.max():.2f}]"
        )


if __name__ == "__main__":
    main()
