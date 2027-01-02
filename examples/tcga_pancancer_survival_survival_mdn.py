# Contributors: Siddhi Jhunjhunwala (NetID: siddhij2, siddhij2@illinois.edu),
#               Kaushal Vyas (NetID: kpvyas2, kpvyas2@illinois.edu)
# Paper: Song et al. (2025), "Multimodal Cancer Modeling in the Age of
#        Foundation Model Embeddings", ML4H, PMLR 297.
#        https://arxiv.org/abs/2505.07683
"""Pan-cancer TCGA survival: paper reproduction and ablations.

Paper:
    Song, S., Borjigin-Wang, M., Madejski, I., and Grossman, R. L. (2025).
    Multimodal Cancer Modeling in the Age of Foundation Model Embeddings.
    ML4H, PMLR 297. https://arxiv.org/abs/2505.07683

Pipeline: ``TCGAPanCancerDataset`` -> ``TCGAPanCancerSurvivalPrediction`` ->
ridge Cox / ``SurvivalMDN`` / ``LogisticRegression`` -> 5-fold
cross-validated Harrell's C-index (``pyhealth.metrics.survival``) and AUROC.

Reproduction
    The paper's clinical and expression arms. Each feature group goes into a
    ridge-penalized Cox model (alpha = 0.1); one-hot groups are used as-is
    and expression is z-scored and reduced with PCA fit on the training
    fold, as in the paper. Raw expression replaces BulkRNABert embeddings.
    Paper reference C-index: demographics 0.630, cancer type 0.737,
    demographics + cancer type 0.747, BulkRNABert expression 0.753.

Ablations (none of them appear in the paper)
    1. Label definition: continuous time-to-event versus fixed-horizon
       mortality at 1, 3 and 5 years. At each horizon we compare a Cox model
       trained on the continuous labels with PyHealth's
       ``LogisticRegression`` trained on the binary horizon label, both
       scored by AUROC on the same test patients.
    2. Expression without a foundation model: the top 500, 2,000 and 5,000
       most variable genes, with PCA, instead of BulkRNABert embeddings.
    3. A nonlinear survival model: PyHealth's ``SurvivalMDN`` on every
       feature set, compared with the linear Cox model, to test the paper's
       claim that simple linear models are sufficient.

Run on synthetic data (about a minute on CPU; numbers carry no meaning)::

    python examples/tcga_pancancer_survival_survival_mdn.py --synthetic

Run on real data (see ``TCGAPanCancerDataset`` for the folder layout)::

    python examples/tcga_pancancer_survival_survival_mdn.py --root ~/tcga \\
        --projects TCGA-BRCA TCGA-KIRC TCGA-UCEC TCGA-LGG TCGA-HNSC \\
                   TCGA-LUSC TCGA-LUAD

Findings (real data)
    Cohort: TCGA-KIRC and TCGA-LGG, open-access GDC data release 46
    (August 2026); 1,040 patients with clinical and RNA-seq data, 298 deaths;
    5-fold cross-validation stratified by event, with patients in sorted ID
    order so every run uses the same folds. Runs on a MacBook Air CPU in
    about 10 minutes.

    ========================  ==================  =======  =====
    Experiment                Configuration       Metric   Value
    ========================  ==================  =======  =====
    Reproduction (ridge Cox)  demographics        C-index  0.638
    Reproduction (ridge Cox)  cancer_type         C-index  0.484
    Reproduction (ridge Cox)  demo+cancer         C-index  0.636
    Reproduction (ridge Cox)  expression          C-index  0.731
    Reproduction (ridge Cox)  demo+cancer+expr    C-index  0.720
    Ablation 3 (SurvivalMDN)  demographics        C-index  0.616
    Ablation 3 (SurvivalMDN)  cancer_type         C-index  0.508
    Ablation 3 (SurvivalMDN)  demo+cancer         C-index  0.635
    Ablation 3 (SurvivalMDN)  expression          C-index  0.715
    Ablation 3 (SurvivalMDN)  demo+cancer+expr    C-index  0.717
    Ablation 2 (genes, Cox)   top 500             C-index  0.686
    Ablation 2 (genes, Cox)   top 2000            C-index  0.731
    Ablation 2 (genes, Cox)   top 5000            C-index  0.712
    Ablation 1 (labels)       1y, Cox continuous  AUROC    0.812
    Ablation 1 (labels)       1y, LR horizon      AUROC    0.732
    Ablation 1 (labels)       3y, Cox continuous  AUROC    0.741
    Ablation 1 (labels)       3y, LR horizon      AUROC    0.792
    Ablation 1 (labels)       5y, Cox continuous  AUROC    0.738
    Ablation 1 (labels)       5y, LR horizon      AUROC    0.786
    ========================  ==================  =======  =====

    Reproduction. Demographics alone reach a C-index of 0.638, matching the
    paper's 0.630. Raw expression with PCA reaches 0.731 against the paper's
    0.753 for BulkRNABert, without any foundation model. Cancer type is at
    chance here (0.484, versus 0.737 in the paper) because with two cohorts
    it is a single binary feature and KIRC and LGG have similar survival;
    the paper's cancer-type signal comes from contrasting 32 cancer types.
    Concatenating all features (0.720) does not improve on expression alone.
    Note that this is early fusion, not the paper's late fusion of
    per-modality risk scores. The cohort is also smaller and different from
    the paper's 7,982 pan-cancer patients, so these numbers are not a
    like-for-like comparison.

    Ablation 1 (labels). Cox trained on continuous time-to-event ranks
    1-year deaths best (AUROC 0.812 vs 0.732), when few horizon positives
    are available to a binary model. At 3 and 5 years, a model trained
    directly on the horizon label is better (0.792 vs 0.741 and 0.786 vs
    0.738), so the best label definition depends on the horizon of interest.

    Ablation 2 (genes). Performance rises from 500 to 2,000 genes (0.686 to
    0.731) and shows no further gain at 5,000 (0.712, a difference within
    fold-to-fold noise), so most of the expression signal is captured by
    about 2,000 highly variable genes.

    Ablation 3 (nonlinear model). SurvivalMDN does not beat ridge Cox on any
    informative feature set (it trails by 0.001 to 0.022 C-index), supporting
    the paper's claim that simple linear survival models are sufficient on
    these features. On cancer type alone both models are at chance.

    All values are means over 5 folds without error bars. Before the patient
    order was fixed, reshuffled folds moved individual values by up to about
    0.04, so differences smaller than that should not be read as definitive.
    Across three runs with different folds, the 1-year advantage of
    continuous Cox (0.075 to 0.090 AUROC) was the most robust finding; the
    3- and 5-year advantage of horizon labels kept its direction in every
    run but ranged from 0.022 to 0.051.
"""

from __future__ import annotations

import argparse
import copy
import logging
import math
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import TCGAPanCancerDataset, create_sample_dataset
from pyhealth.datasets import get_dataloader
from pyhealth.metrics.survival import concordance_index
from pyhealth.models import LogisticRegression, SurvivalMDN
from pyhealth.tasks import TCGAPanCancerSurvivalPrediction
from pyhealth.trainer import Trainer

logging.basicConfig(level=logging.INFO, format="%(message)s")
logger = logging.getLogger(__name__)

SEED = 42
DAYS_PER_YEAR = 365.25
FEATURE_SETS: Dict[str, List[str]] = {
    "demographics": ["demographics"],
    "cancer_type": ["cancer_type"],
    "demo+cancer": ["demographics", "cancer_type"],
    "expression": ["expression"],
    "demo+cancer+expr": ["demographics", "cancer_type", "expression"],
}


# ---------------------------------------------------------------------------
# Synthetic data in GDC file format
# ---------------------------------------------------------------------------


def write_synthetic_gdc(root: Path, n_patients: int = 200, n_genes: int = 300) -> None:
    """Writes fake GDC files whose survival depends on age, two genes and type.

    Args:
        root: Output directory.
        n_patients: Number of synthetic patients.
        n_genes: Number of synthetic protein-coding genes.
    """
    rng = np.random.default_rng(SEED)
    projects = rng.choice(["TCGA-BRCA", "TCGA-LUAD", "TCGA-KIRC"], n_patients)
    age = rng.uniform(30, 85, n_patients)
    log_tpm = rng.normal(2.0, 1.0, (n_patients, n_genes)).clip(0)
    log_tpm[:, :2] *= 2.0  # make the informative genes the most variable
    risk = 0.03 * (age - 60) + 0.4 * (log_tpm[:, 0] - 4) - 0.3 * (log_tpm[:, 1] - 4)
    risk += np.where(projects == "TCGA-LUAD", 0.7, 0.0)
    event_time = rng.exponential(1500 * np.exp(-risk)) + 1.0
    censor_time = rng.uniform(100, 4000, n_patients)
    dead = event_time <= censor_time
    ids = [f"TCGA-SY-{i:04d}" for i in range(n_patients)]

    pd.DataFrame(
        {
            "cases.submitter_id": ids,
            "project.project_id": projects,
            "demographic.gender": rng.choice(["female", "male"], n_patients),
            "demographic.race": rng.choice(["white", "asian", "'--"], n_patients),
            "demographic.ethnicity": "not reported",
            "demographic.vital_status": np.where(dead, "Dead", "Alive"),
            "demographic.days_to_death": np.where(
                dead, event_time.round().astype(int).astype(str), "'--"
            ),
            "diagnoses.days_to_last_follow_up": censor_time.round().astype(int),
            "diagnoses.age_at_diagnosis": (age * DAYS_PER_YEAR).round().astype(int),
        }
    ).to_csv(root / "clinical.tsv", sep="\t", index=False)

    names = [f"s{i}.rna_seq.augmented_star_gene_counts.tsv" for i in range(n_patients)]
    pd.DataFrame(
        {
            "File ID": [f"id{i}" for i in range(n_patients)],
            "File Name": names,
            "Case ID": ids,
            "Sample Type": "Primary Tumor",
        }
    ).to_csv(root / "gdc_sample_sheet.tsv", sep="\t", index=False)

    rna_dir = root / "rna_seq"
    rna_dir.mkdir(exist_ok=True)
    gene_ids = [f"ENSGSYN{g:05d}" for g in range(n_genes)]
    for i, name in enumerate(names):
        counts = pd.DataFrame(
            {
                "gene_id": gene_ids,
                "gene_name": gene_ids,
                "gene_type": "protein_coding",
                "tpm_unstranded": np.power(2.0, log_tpm[i]) - 1.0,
            }
        )
        with open(rna_dir / name, "w") as f:
            f.write("# gene-model: synthetic\n")
            counts.to_csv(f, sep="\t", index=False)


# ---------------------------------------------------------------------------
# Shared preprocessing: task -> arrays -> fold-wise z-score and PCA
# ---------------------------------------------------------------------------


def collect_arrays(
    dataset: TCGAPanCancerDataset, task: TCGAPanCancerSurvivalPrediction
) -> Tuple[Dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """Runs the task on every patient and stacks each feature group.

    Args:
        dataset: Loaded dataset.
        task: Time-to-event task (``concat_features=False``).

    Returns:
        Feature arrays keyed by group, durations in days and events.
    """
    samples = []
    # Sort IDs: BaseDataset does not guarantee an order, and the folds are
    # assigned by position, so a fixed order keeps results reproducible.
    for patient_id in sorted(dataset.unique_patient_ids):
        samples.extend(task(dataset.get_patient(patient_id)))
    features = {
        name: np.asarray([s[name] for s in samples], dtype=float)
        for name in task.features
    }
    duration = np.asarray([s["duration"][0] for s in samples], dtype=float)
    event = np.asarray([s["event"][0] for s in samples], dtype=int)
    return features, duration, event


def stratified_folds(event: np.ndarray, n_folds: int) -> np.ndarray:
    """Assigns patients to folds, stratified by event status."""
    rng = np.random.default_rng(SEED)
    folds = np.empty(len(event), dtype=int)
    for value in (0, 1):
        idx = rng.permutation(np.where(event == value)[0])
        folds[idx] = np.arange(len(idx)) % n_folds
    return folds


def build_design(
    features: Dict[str, np.ndarray],
    train: np.ndarray,
    test: np.ndarray,
    pca_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Builds train/test matrices with fold-wise expression z-score and PCA.

    One-hot groups pass through unchanged, as in the paper. Expression
    statistics and PCA are fit on the training rows only.

    Args:
        features: Feature arrays keyed by group name.
        train: Boolean mask of training rows.
        test: Boolean mask of test rows.
        pca_dim: PCA dimension for expression.

    Returns:
        Training and test design matrices.
    """
    blocks_train, blocks_test = [], []
    for name, x in features.items():
        if name != "expression":
            blocks_train.append(x[train])
            blocks_test.append(x[test])
            continue
        mu, sd = x[train].mean(0), x[train].std(0) + 1e-8
        z_train, z_test = (x[train] - mu) / sd, (x[test] - mu) / sd
        center = z_train.mean(0)
        _, _, vt = np.linalg.svd(z_train - center, full_matrices=False)
        comps = vt[: min(pca_dim, vt.shape[0])]
        blocks_train.append((z_train - center) @ comps.T)
        blocks_test.append((z_test - center) @ comps.T)
    return np.hstack(blocks_train), np.hstack(blocks_test)


# ---------------------------------------------------------------------------
# Paper model: ridge-penalized Cox proportional hazards
# ---------------------------------------------------------------------------


def fit_ridge_cox(
    x: np.ndarray, duration: np.ndarray, event: np.ndarray, alpha: float = 0.1
) -> np.ndarray:
    """Fits a ridge Cox model with the Breslow partial likelihood.

    Minimizes ``-log PL(beta) + 0.5 * alpha * ||beta||^2``, the objective of
    scikit-survival's ``CoxPHSurvivalAnalysis(alpha=0.1)`` used in the paper.

    Args:
        x: Features, shape (n, d).
        duration: Survival times, shape (n,).
        event: Event indicators, shape (n,).
        alpha: Ridge penalty.

    Returns:
        Coefficients, shape (d,).
    """
    order = np.argsort(-duration, kind="stable")  # longest time first
    x, event = x[order], event[order].astype(float)

    def loss_and_grad(beta: np.ndarray) -> Tuple[float, np.ndarray]:
        eta = x @ beta
        shift = eta.max()
        w = np.exp(eta - shift)
        # Each risk set {j: t_j >= t_i} is a prefix of the sorted arrays.
        risk_sum = np.cumsum(w)
        risk_x = np.cumsum(w[:, None] * x, axis=0)
        log_risk = np.log(risk_sum) + shift
        loss = -np.sum(event * (eta - log_risk)) + 0.5 * alpha * beta @ beta
        grad = -(event[:, None] * (x - risk_x / risk_sum[:, None])).sum(axis=0)
        return float(loss), grad + alpha * beta

    result = minimize(loss_and_grad, np.zeros(x.shape[1]), jac=True, method="L-BFGS-B")
    return result.x


def cox_cv(
    features: Dict[str, np.ndarray],
    duration: np.ndarray,
    event: np.ndarray,
    folds: np.ndarray,
    pca_dim: int,
) -> float:
    """Mean test C-index of the ridge Cox model over the folds."""
    scores = []
    for k in range(folds.max() + 1):
        train, test = folds != k, folds == k
        x_train, x_test = build_design(features, train, test, pca_dim)
        beta = fit_ridge_cox(x_train, duration[train], event[train])
        scores.append(concordance_index(duration[test], event[test], x_test @ beta))
    return float(np.nanmean(scores))


# ---------------------------------------------------------------------------
# Ablation 3: SurvivalMDN (existing PyHealth model)
# ---------------------------------------------------------------------------


def _mdn_samples(x: np.ndarray, years: np.ndarray, event: np.ndarray) -> list:
    """Wraps arrays as PyHealth samples in SurvivalMDN's input format."""
    return [
        {
            "patient_id": f"p{i}",
            "features": x[i].tolist(),
            "duration": [float(years[i])],
            "event": [float(event[i])],
        }
        for i in range(len(x))
    ]


def train_mdn(
    x_train: np.ndarray,
    years: np.ndarray,
    event: np.ndarray,
    epochs: int,
    patience: int = 10,
) -> Tuple[SurvivalMDN, float]:
    """Trains SurvivalMDN with early stopping on a held-out 15% of training.

    Follows ``examples/metabric_survival_survival_mdn.py``: RMSprop, batch
    128, validation censored NLL for early stopping.

    Args:
        x_train: Training features (already z-scored / PCA reduced).
        years: Training durations in years.
        event: Training event indicators.
        epochs: Maximum epochs.
        patience: Early-stopping patience in epochs.

    Returns:
        The best model and the median training event time used for scoring.
    """
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(x_train))
    n_val = max(8, int(0.15 * len(order)))
    val_idx, fit_idx = order[:n_val], order[n_val:]

    head = fit_idx[:8]  # a few samples are enough to fit the schema
    schema_data = create_sample_dataset(
        samples=_mdn_samples(x_train[head], years[head], event[head]),
        input_schema={"features": "tensor"},
        output_schema={"duration": "tensor", "event": "tensor"},
    )
    grid_max = float(years.max()) * 1.05
    model = SurvivalMDN(
        schema_data,
        input_dim=x_train.shape[1],
        hidden_dim=32,
        num_components=10,
        time_grid=torch.linspace(grid_max / 200, grid_max, 200),
    )
    optimizer = torch.optim.RMSprop(model.parameters(), lr=1e-3)

    def as_tensors(idx: np.ndarray) -> Tuple[torch.Tensor, ...]:
        arrays = (x_train, years, event)
        return tuple(torch.as_tensor(a[idx], dtype=torch.float32) for a in arrays)

    x_fit, t_fit, e_fit = as_tensors(fit_idx)
    x_val, t_val, e_val = as_tensors(val_idx)
    batch = min(128, len(fit_idx))
    best, best_state, waited = math.inf, None, 0
    for _ in range(epochs):
        model.train()
        perm = rng.permutation(len(fit_idx))
        # Drop an incomplete last batch: BatchNorm cannot train on one sample.
        for start in range(0, len(perm) - batch + 1, batch):
            idx = torch.as_tensor(perm[start : start + batch])
            optimizer.zero_grad()
            loss = model(features=x_fit[idx], duration=t_fit[idx], event=e_fit[idx])
            loss["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 100.0)
            optimizer.step()
        model.eval()
        with torch.no_grad():
            params = model.network.mixture_parameters(x_val)
            val_nll = float(model.network.censored_nll(params, t_val, e_val))
        if val_nll < best:
            best, best_state, waited = val_nll, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    median_event_time = float(np.median(years[event == 1]))
    return model, median_event_time


def mdn_cv(
    features: Dict[str, np.ndarray],
    duration: np.ndarray,
    event: np.ndarray,
    folds: np.ndarray,
    pca_dim: int,
    epochs: int,
) -> float:
    """Mean test C-index of SurvivalMDN over the folds.

    Risk is ``1 - S(t | x)`` at the median training event time, as in the
    METABRIC SurvivalMDN example.
    """
    years = duration / DAYS_PER_YEAR
    scores = []
    for k in range(folds.max() + 1):
        train, test = folds != k, folds == k
        x_train, x_test = build_design(features, train, test, pca_dim)
        model, horizon = train_mdn(x_train, years[train], event[train], epochs)
        survival = model.predict_survival(
            torch.as_tensor(x_test, dtype=torch.float32),
            torch.as_tensor([horizon], dtype=torch.float32),
        ).detach().cpu().numpy()[:, 0]
        scores.append(concordance_index(duration[test], event[test], 1.0 - survival))
    return float(np.nanmean(scores))


# ---------------------------------------------------------------------------
# Ablation 1: continuous time-to-event versus fixed-horizon labels
# ---------------------------------------------------------------------------


def horizon_comparison(
    features: Dict[str, np.ndarray],
    duration: np.ndarray,
    event: np.ndarray,
    folds: np.ndarray,
    pca_dim: int,
    horizon_days: float,
    epochs: int,
) -> Tuple[float, float]:
    """Compares Cox (continuous labels) and LogisticRegression (horizon label).

    Horizon labels follow ``TCGAPanCancerSurvivalPrediction(label_type=
    "horizon")``: death on or before the horizon is 1, survival past it is 0,
    and patients censored earlier are excluded from training and scoring.

    Returns:
        Mean test AUROC of the Cox risk and of the logistic regression.
    """
    known = (duration >= horizon_days) | (event == 1)
    label = ((event == 1) & (duration <= horizon_days)).astype(int)
    cox_scores, lr_scores = [], []
    for k in range(folds.max() + 1):
        train, test = folds != k, folds == k
        x_train, x_test = build_design(features, train, test, pca_dim)
        beta = fit_ridge_cox(x_train, duration[train], event[train])
        h_train, h_test = known[train], known[test]
        y_test = label[test][h_test]
        if len(np.unique(y_test)) < 2 or len(np.unique(label[train][h_train])) < 2:
            continue
        cox_scores.append(roc_auc_score(y_test, (x_test @ beta)[h_test]))

        def to_samples(x: np.ndarray, y: np.ndarray) -> list:
            return [
                {"patient_id": f"p{i}", "features": x[i].tolist(), "label": int(y[i])}
                for i in range(len(x))
            ]

        train_ds = create_sample_dataset(
            samples=to_samples(x_train[h_train], label[train][h_train]),
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
        )
        test_ds = create_sample_dataset(
            samples=to_samples(x_test[h_test], y_test),
            input_schema={"features": "tensor"},
            output_schema={"label": "binary"},
            input_processors=train_ds.input_processors,
            output_processors=train_ds.output_processors,
        )
        torch.manual_seed(SEED)
        model = LogisticRegression(dataset=train_ds)
        trainer = Trainer(model=model, metrics=["roc_auc"], enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(train_ds, batch_size=64, shuffle=True),
            epochs=epochs,
            weight_decay=1e-3,
        )
        y_true, y_prob, _ = trainer.inference(
            get_dataloader(test_ds, batch_size=256, shuffle=False)
        )
        lr_scores.append(roc_auc_score(np.ravel(y_true), np.ravel(y_prob)))
    return float(np.mean(cox_scores)), float(np.mean(lr_scores))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(description="TCGA pan-cancer ablations.")
    parser.add_argument("--root", type=str, help="Folder with raw GDC files.")
    parser.add_argument("--synthetic", action="store_true", help="Use fake data.")
    parser.add_argument("--projects", nargs="*", default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--mdn-epochs", type=int, default=200)
    parser.add_argument("--lr-epochs", type=int, default=20)
    args = parser.parse_args()

    if args.synthetic:
        root = Path(tempfile.mkdtemp(prefix="tcga_synthetic_"))
        write_synthetic_gdc(root)
        gene_counts, pca_dim = [50, 100, 300], 16
        mdn_epochs, lr_epochs = min(args.mdn_epochs, 30), min(args.lr_epochs, 5)
    elif args.root:
        root = Path(args.root)
        gene_counts, pca_dim = [500, 2000, 5000], 256
        mdn_epochs, lr_epochs = args.mdn_epochs, args.lr_epochs
    else:
        parser.error("Pass --root or --synthetic.")

    dataset = TCGAPanCancerDataset(
        root=str(root),
        projects=args.projects,
        n_genes=max(gene_counts),
        cache_dir=args.cache_dir or str(root / "pyhealth_cache"),
    )
    task = TCGAPanCancerSurvivalPrediction(
        features=["demographics", "cancer_type", "expression"],
        n_genes=gene_counts[1],
    )
    groups, duration, event = collect_arrays(dataset, task)
    folds = stratified_folds(event, args.folds)
    logger.info("%d patients, %d deaths", len(event), int(event.sum()))
    rows: List[Dict[str, object]] = []

    def record(experiment: str, config: str, metric: str, value: float) -> None:
        rows.append(
            {"experiment": experiment, "config": config, "metric": metric,
             "value": round(value, 3)}
        )  # fmt: skip
        logger.info("%-28s %-18s %s = %.3f", experiment, config, metric, value)

    def subset(names: Sequence[str]) -> Dict[str, np.ndarray]:
        return {name: groups[name] for name in names}

    # Reproduction + ablation 3: Cox versus SurvivalMDN on every feature set.
    for name, names in FEATURE_SETS.items():
        feats = subset(names)
        record("reproduction (ridge Cox)", name, "C-index",
               cox_cv(feats, duration, event, folds, pca_dim))  # fmt: skip
        record("ablation 3 (SurvivalMDN)", name, "C-index",
               mdn_cv(feats, duration, event, folds, pca_dim, mdn_epochs))  # fmt: skip

    # Ablation 2: number of raw genes instead of a foundation model.
    for k in gene_counts:
        gene_task = TCGAPanCancerSurvivalPrediction(features=["expression"], n_genes=k)
        feats, dur_k, ev_k = collect_arrays(dataset, gene_task)
        record("ablation 2 (genes, Cox)", f"top {k}", "C-index",
               cox_cv(feats, dur_k, ev_k, stratified_folds(ev_k, args.folds),
                      pca_dim))  # fmt: skip

    # Ablation 1: continuous versus fixed-horizon labels.
    feats = subset(FEATURE_SETS["demo+cancer+expr"])
    for years in (1, 3, 5):
        cox_auc, lr_auc = horizon_comparison(
            feats, duration, event, folds, pca_dim, years * DAYS_PER_YEAR, lr_epochs
        )
        record("ablation 1 (labels)", f"{years}y, Cox continuous", "AUROC", cox_auc)
        record("ablation 1 (labels)", f"{years}y, LR horizon", "AUROC", lr_auc)

    table = pd.DataFrame(rows)
    cohort = (
        f"Cohort: {', '.join(args.projects) if args.projects else 'all projects'}; "
        f"{len(event)} patients, {int(event.sum())} deaths; {args.folds}-fold CV."
    )
    out = root / "ablation_results.md"
    try:
        body = table.to_markdown(index=False)
    except ImportError:  # tabulate not installed
        body = table.to_string(index=False)
    out.write_text(f"{cohort}\n\n{body}\n")
    print(cohort)
    print(table.to_string(index=False))
    print(f"\nSaved results to {out}. Paste it into the Findings section above.")


if __name__ == "__main__":
    main()
