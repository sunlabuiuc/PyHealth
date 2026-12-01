"""Sepsis 28-day mortality on MIMIC-III: GB model + Uni-ACS point score.

Example and ablation for the ``SepsisMortalityMIMIC3`` task. Reproduces the
headline comparison of Li et al., "Unified Auto Clinical Scoring (Uni-ACS)
with Interpretable ML models" (Proceedings of ML4H 2022, PMLR 182; see
https://proceedings.mlr.press/v182/li22a.html): a trained ML model vs. the
additive integer clinical score derived from its SHAP explanations.

Pipeline:
    1. Load MIMIC-III with ``MIMIC3Dataset``.
    2. Apply ``SepsisMortalityMIMIC3`` to build the sepsis cohort and the
       28-day mortality label.
    3. Split into train/test; median-impute missing labs.
    4. Train a ``GradientBoostingClassifier`` with the hyperparameters that
       our development-set CV picked (see ablation notes below).
    5. Compute per-feature SHAP values with ``shap.TreeExplainer`` and derive
       the Uni-ACS additive integer point score on the top-k features.
    6. Report test-set AUROC and average precision for both scorers.

Ablation (as required by the course rubric):
    1. Feature-set ablation: train GB on three nested subsets of the task's
       11 features (demographics only; + history flags; + labs). Shows how
       each feature family contributes to AUROC.
    2. Scorer ablation: on the full feature set, compare GB probability vs.
       the Uni-ACS integer score derived from TreeSHAP values. This is
       the paper's core experimental claim.

Running:
    With real MIMIC-III (credentialed PhysioNet access required):
        python mimic3_sepsis_mortality_gb.py --root /path/to/mimic-iii/1.4
    With the public 100-patient demo (no sepsis guaranteed, mostly a
    smoke test of the pipeline):
        python mimic3_sepsis_mortality_gb.py --root /path/to/mimic-iii-demo

Dependencies beyond PyHealth: scikit-learn, numpy, pandas, shap (optional
for the SHAP block; the script degrades gracefully if shap is missing).
"""

import argparse
import logging
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from scipy.special import logit

from pyhealth.datasets import MIMIC3Dataset
from pyhealth.tasks.sepsis_mortality_mimic3 import SepsisMortalityMIMIC3
from pyhealth.interpret.methods.uni_acs import UniACS
from pyhealth.models.xgboost_model import XGBoostModel
from pyhealth.datasets import get_dataloader, PatientSplit
from pyhealth.interpret.methods import TreeSHAP
from pyhealth.datasets.sample_dataset import SampleDataset
from pyhealth.datasets import create_sample_dataset
import torch

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
logger = logging.getLogger(__name__)


# GB hyperparameters: development-set 5-fold CV picked these from the grid
# {n_estimators: [100, 220], max_depth: [3, 7], learning_rate: [0.05, 0.1]}.
# See MIMIC_III_GB_CV.ipynb in the companion project repository for the
# tuning notebook and CV table. Values are hardcoded here so the example is
# reproducible without re-running the search.
GB_PARAMS: dict[str, object] = {
    "n_estimators": 220,
    "max_depth": 3,
    "learning_rate": 0.05,
    "random_state": 7,
}

GB_PARAMS_2: dict[str, object] = {
    "n_estimators": 170,
    "max_depth": 28,
    "min_samples_split": 7,
    "min_samples_leaf": 44,
    "random_state": 7,
}


# Number of top features (by mean |SHAP|) used to build the integer score.
# The paper uses 10 for its clinical scores (compare to TIMI, qSOFA, etc.).
TOP_K: int = 10

# Fraction of cohort patients held out for the test set.
TEST_SIZE: float = 0.25

# Random seed for the train/test split (kept separate from GB_PARAMS).
SPLIT_SEED: int = 42


# ---------------------------------------------------------------------------
# Main pipeline.
# ---------------------------------------------------------------------------


def samples_to_dataframe(
    samples, feature_names: list[str]
) -> tuple[pd.DataFrame, pd.Series]:
    """Convert a PyHealth SampleDataset into a (X, y) pair.

    Args:
        samples: Return value of ``dataset.set_task(task)``.
        feature_names: ``task.feature_names()``.

    Returns:
        X (DataFrame, rows = patients, columns = ``feature_names``) and
        y (Series of 0/1 mortality labels).
    """
    # PyHealth processors wrap scalar labels as length-1 tensors and feature
    # vectors as 1-D tensors; handle both tensors and plain python objects.
    def as_scalar(v):
        return int(v.item()) if hasattr(v, "item") else int(v)

    def as_vector(v):
        return v.numpy() if hasattr(v, "numpy") else np.asarray(v)

    feature_matrix = np.stack([as_vector(s["features"]) for s in samples])
    labels = np.array([as_scalar(s["mortality"])
                      for s in samples], dtype=np.int64)
    patient_ids = [s["patient_id"] for s in samples]
    X = pd.DataFrame(feature_matrix, columns=feature_names, index=patient_ids)
    y = pd.Series(labels, index=patient_ids, name="mortality")
    return X, y


def evaluate(name: str, y_true: np.ndarray, scores: np.ndarray) -> dict:
    """Compute and log AUROC and average precision for one scorer."""
    # Only compute when both classes are present (test set may be tiny on
    # the demo data).
    if len(np.unique(y_true)) < 2:
        logger.warning(
            "[%s] test set has only one class; skipping AUROC/AP.", name
        )
        return {"model": name, "auroc": float("nan"), "ap": float("nan")}
    auroc = roc_auc_score(y_true, scores)
    ap = average_precision_score(y_true, scores)
    logger.info("[%s] AUROC = %.4f  AP = %.4f", name, auroc, ap)
    return {"model": name, "auroc": auroc, "ap": ap}


def generate_synth_data(n: int = 3000, seed: int = 36):
    """Generate synthetic data based on mimic sepsis data"""
    feature_names = ["age", "temperature", "heart_rate", "wbc",
                     "hemoglobin", "iron", "LOS", "pneumonia", "diabetes", "gender"]
    np.random.seed(42)
    norm = np.random.normal(loc=0.0, scale=1.0, size=(n, 7))
    multi_norm = np.array([10, 1, 6, 3, 0.5, 10, 3])
    add_norm = np.array([59, 98, 80, 15, 10.5, 50, 15])
    norm_data = norm * multi_norm + add_norm
    binary_small = np.random.binomial(1, 0.1, (n, 2))
    binary_even = np.random.binomial(1, 0.5, (n, 1))

    total_synth = np.concat((norm_data, binary_small, binary_even), axis=1)

    pre_log = (total_synth[:, 6]-14)/48 + total_synth[:, 8] * \
        0.1 + total_synth[:, 9]*0.05 + (total_synth[:, 5]-60)/-60
    logit_val = logit(np.clip(pre_log, 1e-3, 1-1e-3))
    synth_y = np.random.binomial(1, 1/(1+np.exp(-logit_val)), n)
    return pd.DataFrame(total_synth, columns=feature_names), synth_y


def extract_data(dataset: SampleDataset, feature_key="features", label_key="mortality"):
    # extract samples
    X, y, meta = [], [], []
    for sample in dataset:
        # Convert tensor or list to 1D numpy array
        feat = sample[feature_key]
        if isinstance(feat, torch.Tensor):
            feat = feat.detach().cpu().numpy()
        X.append(np.asarray(feat, dtype=float))

        lbl = sample[label_key]
        if isinstance(lbl, torch.Tensor):
            lbl = lbl.item()  # Converts tensor([1.]) -> 1.0 (or int)
        elif isinstance(lbl, np.generic):
            lbl = lbl.item()
        y.append(int(lbl))
        meta.append({
            "patient_id": sample.get("patient_id"),
            "hadm_id": sample.get("hadm_id"),
        })
    return np.vstack(X), y, meta


def rebuild_sample_dataset(X_imp, y, meta, template_ds, feature_key="features", label_key="mortality"):
    rebuilt_samples = []
    for i in range(len(X_imp)):
        sample_dict = {
            "patient_id": meta[i]["patient_id"],
            "hadm_id": meta[i]["hadm_id"],
            feature_key: torch.tensor(X_imp[i], dtype=torch.float32),
            label_key: y[i],
        }
        rebuilt_samples.append(sample_dict)

    return create_sample_dataset(
        samples=rebuilt_samples,
        input_schema=template_ds.input_schema,
        output_schema=template_ds.output_schema,
        dataset_name=getattr(template_ds, "dataset_name", "imputed_dataset"),
        task_name=getattr(template_ds, "task_name", "custom_task"),
    )


def run_full_pipeline(
        dataset: SampleDataset,
        task, name: str,
        imputer=None, top_k:
        int = 10, bins:
        int = 20,
        label_key: str = "mortality"):
    train_size = 0.7
    train_ds, val_ds, test_ds = dataset.set_task(
        task, split=PatientSplit((train_size, 0.1, 0.2))
    )
    if not imputer:
        imputer = SimpleImputer(strategy="median")
    # extract, impute, and rebuild for imputed dataset for XGBoost
    X_train, y_train, meta_train = extract_data(train_ds, label_key=label_key)
    X_val, y_val, meta_val = extract_data(val_ds, label_key=label_key)
    X_test, y_test, meta_test = extract_data(test_ds, label_key=label_key)

    X_train_imp = imputer.fit_transform(X_train)
    X_val_imp = imputer.transform(X_val)
    X_test_imp = imputer.transform(X_test)

    train_ds_imp = rebuild_sample_dataset(
        X_train_imp, y_train, meta_train, train_ds, label_key=label_key)
    val_ds_imp = rebuild_sample_dataset(
        X_val_imp, y_val, meta_val, val_ds, label_key=label_key)
    test_ds_imp = rebuild_sample_dataset(
        X_test_imp, y_test, meta_test, test_ds, label_key=label_key)

    explainer = UniACS(top_k=top_k, bins=bins)
    train_loader = get_dataloader(
        train_ds_imp, batch_size=len(train_ds_imp), shuffle=False)
    # val_loader = get_dataloader(val_ds, batch_size=batch_size, shuffle=False)
    model = XGBoostModel(
        dataset=train_ds,
        label_key=label_key,
        mode="binary",
    )
    model.fit(train_ds_imp, val_ds_imp)
    test_loader = get_dataloader(
        test_ds_imp, batch_size=len(test_ds_imp), shuffle=False)
    batch = next(iter(train_loader))
    out = model.explain(**batch)
    shap_val = out["attributions"]["features"].detach().cpu().numpy()
    expected_val = out["bias"][0]

    X_train, y_train = samples_to_dataframe(train_ds_imp, task.feature_names())
    X_test, y_test = samples_to_dataframe(test_ds_imp, task.feature_names())
    y_test = np.vstack(y_test.to_numpy()).squeeze()
    ranges = explainer.shap_to_phi(X_train, shap_val)
    table = explainer.phi_to_scores(ranges)
    totals = explainer.score_patients(X_test, table)
    risks = totals.map(explainer.calculate_probabilites(table, expected_val))
    return evaluate(name, y_test, np.vstack(risks.to_numpy()).squeeze())


def run_normal(X_train_imp, X_test_imp, y_train, y_test, name, top_k: int = 10, cv: int = 5, bins: int = 20):
    base_explainer = UniACS(top_k=top_k, bins=bins)
    effects, baseline = base_explainer.shap_from_data(
        X_train_imp, y_train, X_test_imp, {}, cv=cv)
    ranges = base_explainer.shap_to_phi(X_train_imp, effects)
    table = base_explainer.phi_to_scores(ranges)
    totals = base_explainer.score_patients(X_test_imp, table)
    risks = totals.map(base_explainer.calculate_probabilites(table, baseline))
    return evaluate(name, y_test, np.vstack(risks.to_numpy()).squeeze())


def run(root: str = None, cache_dir: Optional[str] = None, full_pipeline: bool = False) -> pd.DataFrame:
    """Run the full example and return the comparison DataFrame.

    Args:
        root: Path to the MIMIC-III 1.4 root folder (with PATIENTS.csv.gz
            etc.).
        cache_dir: Optional PyHealth cache directory.

    Returns:
        DataFrame with one row per scorer (GB probability, Uni-ACS score)
        giving AUROC and AP on the held-out test set.
    """
    if root:
        logger.info("Loading MIMIC-III from %s ...", root)
        dataset = MIMIC3Dataset(
            root=root,
            tables=["diagnoses_icd", "labevents"],
            cache_dir=cache_dir,
        )

        task = SepsisMortalityMIMIC3()
        samples = dataset.set_task(task)
        logger.info("Task produced %d samples.", len(samples))

        X, y = samples_to_dataframe(samples, task.feature_names())
        y = np.vstack(y.to_numpy()).squeeze()
    else:
        logger.info("Generating Synthetic Data")
        X, y = generate_synth_data()

    logger.info(
        "Cohort: %d patients, %d deaths (%.1f%%).",
        len(y),
        int(y.sum()),
        100.0 * y.mean() if len(y) else 0.0,
    )

    if len(y) < 20 or y.sum() < 2:
        logger.warning(
            "Too few cohort patients / positives for a meaningful split; "
            "exiting after cohort stats."
        )
        return pd.DataFrame()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=SPLIT_SEED,
    )

    # ---- Ablation 1: feature-set ablation ------------------------------
    # Train GB on three nested subsets of the task's features and compare
    # test-set AUROC. Shows how each feature family contributes.
    demographics = ["age", "gender"]
    history = demographics + ["wbc", "hemoglobin", "diabetes"]
    full = list(X.columns)

    feature_subsets: dict[str, list[str]] = {
        f"demographics only ({len(demographics)} feat)": demographics,
        f"+ history flags ({len(history)} feat)": history,
        f"full ({len(full)} feat)": full,
    }

    results = []
    pipeline = None  # kept from the full-feature fit for the scorer ablation
    for label, cols in feature_subsets.items():
        pipe = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("gb", GradientBoostingClassifier(**GB_PARAMS)),
            ]
        )
        pipe.fit(X_train[cols], y_train)
        probs_sub = pipe.predict_proba(X_test[cols])[:, 1]
        results.append(evaluate(f"GB [{label}]", y_test, probs_sub))
        if cols == full:
            pipeline = pipe  # reused below for the Uni-ACS ablation
            probs = probs_sub

    # ---- Ablation 2: scorer ablation (full feature set) ----------------

    # Uni-ACS: derive integer point score from SHAP, then evaluate.
    # shap is an optional dependency; if it's not installed, log and skip
    # the comparison rather than hard-failing the example.
    try:
        import shap

        # Impute the training frame once (same imputer the pipeline uses)
        # so SHAP sees the same data layout as the trained GB.
        imputer = pipeline.named_steps["impute"]
        gb = pipeline.named_steps["gb"]
        X_train_imp = pd.DataFrame(
            imputer.transform(X_train),
            columns=X.columns,
            index=X_train.index,
        )
        X_test_imp = pd.DataFrame(
            imputer.transform(X_test),
            columns=X.columns,
            index=X_test.index,
        )

        explainer = shap.TreeExplainer(gb)
        shap_vals = explainer.shap_values(X_train_imp)
        expected_val = explainer.expected_value

        # Pick the TOP_K most impactful features (by mean |SHAP|).
        top_features = (
            X_train_imp.abs().mean().nlargest(TOP_K).index.tolist()
        )
        logger.info("Uni-ACS using top %d features: %s", TOP_K, top_features)

        uniacs_explainer = UniACS(top_k=TOP_K)

        ranges = uniacs_explainer.shap_to_phi(X_train_imp, shap_vals)
        table = uniacs_explainer.phi_to_scores(ranges)
        scores_test = uniacs_explainer.score_patients(X_test_imp, table)
        probabiliites = scores_test.map(
            uniacs_explainer.calculate_probabilites(table, expected_val))

        results.append(
            evaluate("Uni-ACS integer score custom GB", y_test,
                     np.vstack(probabiliites.to_numpy()).squeeze())
        )
    except ImportError:
        logger.warning(
            "shap not installed; skipping Uni-ACS comparison. "
            "pip install shap to enable."
        )

    del uniacs_explainer

    other_gb_explainer = UniACS()
    effects, baseline = other_gb_explainer.shap_from_data(
        X_train_imp, y_train, X_test, GB_PARAMS_2)
    ranges = other_gb_explainer.shap_to_phi(X_train_imp, effects)
    table = other_gb_explainer.phi_to_scores(ranges)
    totals = other_gb_explainer.score_patients(X_test_imp, table)
    risks = totals.map(
        other_gb_explainer.calculate_probabilites(table, baseline))
    results.append(
        evaluate("Uni-ACS integer score 2nd hp tuned", y_test,
                 np.vstack(risks.to_numpy()).squeeze())
    )

    del other_gb_explainer

    if root and full_pipeline:
        results.append(
            run_full_pipeline(
                dataset, task, "Uni-ACS integer score low top_k", top_k=5)
        )

        results.append(
            run_full_pipeline(
                dataset, task, "Uni-ACS integer score high top_k", top_k=20)
        )

        results.append(
            run_full_pipeline(
                dataset, task, "Uni-ACS integer score low bins", bins=5)
        )

        results.append(
            run_full_pipeline(
                dataset, task, "Uni-ACS integer score high bins", bins=40)
        )

        results.append(
            run_full_pipeline(dataset, task, "Uni-ACS integer score baseline")
        )
    else:
        if full_pipeline:
            print("Full Pipeline Requires Mimic-IV data, continuing with synthetic data")
        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score low top_k", top_k=5)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score high top_k", top_k=20)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score low bins", bins=5)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score high bins", bins=40)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score low cv", cv=2)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train, y_test,
                       "Uni-ACS integer score high cv", cv=10)
        )

        results.append(
            run_normal(X_train_imp, X_test_imp, y_train,
                       y_test, "Uni-ACS integer score baseline")
        )

    comparison = pd.DataFrame(results)
    logger.info("\n=== Ablation: GB model vs. Uni-ACS integer score ===")
    logger.info("\n%s", comparison.to_string(index=False))
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root",
        default=None,
        help="Optional Path to MIMIC-III 1.4 root folder (with PATIENTS.csv.gz etc.), synethic data will be utilized if left empty.",
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="Optional PyHealth cache directory.",
    )
    parser.add_argument(
        "--full-pipeline",
        default=False,
        help="Optional Usage of only pyhealth modules, must have root or synthetic data with sklearn modules will be utilized",
    )
    args = parser.parse_args()
    run(root=args.root, cache_dir=args.cache_dir,
        full_pipeline=args.full_pipeline)


if __name__ == "__main__":
    main()
