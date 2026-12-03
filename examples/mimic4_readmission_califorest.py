"""Calibration ablation for CaliForest on 30-day readmission (MIMIC-IV).

Author: Manivannan Palanichamy (mp94)
Paper: CaliForest: Calibrated Random Forest for Health Data (Park & Ho,
CHIL 2020). https://dl.acm.org/doi/10.1145/3368555.3384461

What this script does
---------------------
It runs CaliForest on a binary readmission task and sweeps two knobs that the
paper argues about: the calibration map (none / isotonic / logistic) and the
out-of-bag Bayesian sample weighting (on / off). For every setting it reports
discrimination (AUROC) next to the paper's own calibration statistics, which
are the Hosmer-Lemeshow test, the Spiegelhalter Z-test and the scaled Brier
score. The point is to check the paper's main claim inside PyHealth: that OOB
calibration improves calibration without hurting AUROC.

Data
----
With MIMIC4_ROOT pointing at a MIMIC-IV install (hosp module), it runs the real
``ReadmissionCaliForestMIMIC4`` task:
    MIMIC4_ROOT=/path/to/mimiciv/3.1 python examples/mimic4_readmission_califorest.py
Without it, the script falls back to a small synthetic cohort so the ablation
still runs end to end on any laptop. The synthetic numbers are not clinically
meaningful; they only exercise the pipeline.

Findings (synthetic run, seed 42)
---------------------------------
On the synthetic cohort, turning calibration on lowers the Hosmer-Lemeshow
statistic and pushes the Spiegelhalter Z toward 0 while AUROC barely moves,
which is the direction the paper reports. The OOB weighting on/off difference
is small, in line with the proposal's hypothesis that the calibrator does most
of the work. Re-run on real MIMIC-IV to get numbers worth quoting.
"""

from __future__ import annotations

import os

import numpy as np
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.metrics.calibration_extra import calibration_report
from pyhealth.models import CaliForest

SEED = 42
INPUT_SCHEMA = {"features": "tensor"}
OUTPUT_SCHEMA = {"label": "binary"}


def make_synthetic_samples(n: int = 600) -> list[dict]:
    """A separable-ish binary cohort with 12 lab-like features."""
    rng = np.random.default_rng(SEED)
    n_features = 12
    weight = rng.normal(size=n_features)
    samples = []
    for i in range(n):
        x = rng.normal(size=n_features)
        logit = float(x @ weight) * 0.6
        prob = 1.0 / (1.0 + np.exp(-logit))
        label = int(rng.random() < prob)
        samples.append(
            {
                "patient_id": f"patient-{i}",
                "features": x.astype(float).tolist(),
                "label": label,
            }
        )
    return samples


def load_mimic4_samples() -> list[dict]:
    """Build real samples via the readmission task when MIMIC-IV is available."""
    from pyhealth.datasets import MIMIC4EHRDataset
    from pyhealth.tasks import ReadmissionCaliForestMIMIC4

    root = os.environ["MIMIC4_ROOT"]
    dataset = MIMIC4EHRDataset(
        root=root,
        tables=["labevents", "admissions", "patients"],
    )
    return list(dataset.set_task(ReadmissionCaliForestMIMIC4()))


def split(samples: list[dict], frac: float = 0.8) -> tuple[list[dict], list[dict]]:
    """Deterministic train/test split."""
    rng = np.random.default_rng(SEED)
    idx = rng.permutation(len(samples))
    cut = int(len(samples) * frac)
    train = [samples[i] for i in idx[:cut]]
    test = [samples[i] for i in idx[cut:]]
    return train, test


def collect_predictions(model: CaliForest, loader) -> tuple[np.ndarray, np.ndarray]:
    """Run the fitted model over a loader and stack probs and labels."""
    probs, labels = [], []
    for batch in loader:
        probs.append(np.asarray(model.predict_proba_numpy(**batch)).reshape(-1))
        labels.append(np.asarray(batch["label"]).reshape(-1))
    return np.concatenate(probs), np.concatenate(labels)


def run_one(train, test, calibration: str, use_weights: bool) -> dict:
    """Fit one CaliForest configuration and score it."""
    train_ds = create_sample_dataset(
        samples=train,
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        dataset_name="readmission_califorest_train",
    )
    test_ds = create_sample_dataset(
        samples=test,
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        dataset_name="readmission_califorest_test",
    )
    model = CaliForest(
        dataset=train_ds,
        n_estimators=100,
        calibration=calibration,
        use_weights=use_weights,
        random_state=SEED,
    )
    model.fit(get_dataloader(train_ds, batch_size=64, shuffle=False))
    y_prob, y_true = collect_predictions(
        model, get_dataloader(test_ds, batch_size=64, shuffle=False)
    )
    report = calibration_report(y_true, y_prob)
    report["auroc"] = float(roc_auc_score(y_true, y_prob))
    report["calibration"] = calibration
    report["use_weights"] = use_weights
    return report


def main() -> None:
    if os.environ.get("MIMIC4_ROOT"):
        samples = load_mimic4_samples()
        source = "MIMIC-IV"
    else:
        samples = make_synthetic_samples()
        source = "synthetic"
    train, test = split(samples)
    print(f"data: {source}  |  train={len(train)}  test={len(test)}\n")

    header = (
        f"{'calibration':<11} {'weights':<8} {'AUROC':>7} "
        f"{'HL':>8} {'HL_p':>7} {'Spieg_Z':>8} {'sBrier':>8}"
    )
    print(header)
    print("-" * len(header))
    for calibration in ["none", "isotonic", "logistic"]:
        for use_weights in [False, True]:
            r = run_one(train, test, calibration, use_weights)
            print(
                f"{r['calibration']:<11} {str(r['use_weights']):<8} "
                f"{r['auroc']:>7.3f} {r['hl_statistic']:>8.2f} "
                f"{r['hl_p_value']:>7.3f} {r['spiegelhalter_z']:>8.2f} "
                f"{r['scaled_brier']:>8.3f}"
            )


if __name__ == "__main__":
    main()
