"""SUPPORT2 survival analysis with PyHealth DeepCoxPH and Trainer.

Reproduces the leakage-free SUPPORT2 experiment (9,105 hospitalized ICU
patients, 23 raw clinical predictors, stratified 80/20 split, Breslow
baseline hazard estimation, and held-out survival evaluation).

Requirements (optional for evaluation):
    pip install ucimlrepo scikit-learn scikit-survival
"""

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    integrated_brier_score,
)
from sksurv.util import Surv
from ucimlrepo import fetch_ucirepo

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DeepCoxPH
from pyhealth.trainer import Trainer

SEED = 2026

FEATURE_COLS = [
    "age", "sex", "race",
    "dzgroup", "dzclass",
    "num.co", "diabetes", "dementia", "ca",
    "scoma",
    "meanbp", "hrt", "resp", "temp",
    "wblc", "pafi", "alb", "bili",
    "crea", "sod", "ph", "glucose", "bun",
]
CATEGORICAL_COLS = ["sex", "race", "dzgroup", "dzclass", "ca"]
NUMERICAL_COLS = [c for c in FEATURE_COLS if c not in CATEGORICAL_COLS]


def build_samples(X: np.ndarray, T: np.ndarray, D: np.ndarray) -> list[dict]:
    return [
        {
            "patient_id": f"patient-{i}",
            "features": X[i].tolist(),
            "time": float(T[i]),
            "event": int(D[i]),
        }
        for i in range(len(X))
    ]


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    support2 = fetch_ucirepo(id=880)
    df = support2.data.original
    T_raw = df["d.time"].to_numpy(dtype=np.float32)
    D_raw = df["death"].to_numpy(dtype=np.float32)
    X_raw = df[FEATURE_COLS].copy()

    X_train_raw, X_test_raw, T_train, T_test, D_train, D_test = train_test_split(
        X_raw, T_raw, D_raw, test_size=0.2, random_state=SEED, stratify=D_raw
    )

    preprocessor = ColumnTransformer(
        [
            (
                "numerical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERICAL_COLS,
            ),
            (
                "categorical",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(
                                handle_unknown="ignore", sparse_output=False
                            ),
                        ),
                    ]
                ),
                CATEGORICAL_COLS,
            ),
        ]
    )

    # Fit preprocessing strictly on training split to prevent data leakage
    X_train = preprocessor.fit_transform(X_train_raw).astype(np.float32)
    X_test = preprocessor.transform(X_test_raw).astype(np.float32)

    train_dataset = create_sample_dataset(
        build_samples(X_train, T_train, D_train),
        input_schema={"features": "raw"},
        output_schema={"time": "raw", "event": "raw"},
        dataset_name="support2_train",
    )
    test_dataset = create_sample_dataset(
        build_samples(X_test, T_test, D_test),
        input_schema={"features": "raw"},
        output_schema={"time": "raw", "event": "raw"},
        dataset_name="support2_test",
    )

    # Full-batch dataloader preserves exact Cox risk sets
    train_loader = get_dataloader(
        train_dataset, batch_size=len(train_dataset), shuffle=False
    )

    model = DeepCoxPH(
        dataset=train_dataset,
        input_dim=X_train.shape[1],
        hidden_layers=(64,),
        dropout=0.3,
    )
    trainer = Trainer(model=model, enable_logging=False)
    trainer.train(
        train_dataloader=train_loader,
        epochs=127,
        optimizer_params={"lr": 1e-3},
        weight_decay=1e-4,
    )

    # Estimate Breslow baseline cumulative hazard on training cohort
    model.fit_baseline_hazard(train_loader)

    eval_times = np.array([30.0, 90.0, 180.0, 365.0, 730.0])
    model.eval()
    with torch.no_grad():
        test_log_risk = model(features=X_test)["log_risk"].cpu().numpy()

    y_train_surv = Surv.from_arrays(event=D_train.astype(bool), time=T_train)
    y_test_surv = Surv.from_arrays(event=D_test.astype(bool), time=T_test)

    harrell_c = concordance_index_censored(
        y_test_surv["event"], y_test_surv["time"], test_log_risk
    )[0]
    uno_c = concordance_index_ipcw(
        y_train_surv, y_test_surv, test_log_risk, tau=eval_times[-1]
    )[0]
    _, mean_auc = cumulative_dynamic_auc(
        y_train_surv, y_test_surv, test_log_risk, eval_times
    )
    ibs_times = np.linspace(eval_times[0], eval_times[-1], 100)
    ibs_surv = model.predict_survival(X_test, ibs_times)
    ibs = integrated_brier_score(y_train_surv, y_test_surv, ibs_surv, ibs_times)

    print(f"Harrell's C-index:  {harrell_c:.4f}")
    print(f"Uno's IPCW C-index: {uno_c:.4f}")
    print(f"Mean tAUC:          {mean_auc:.4f}")
    print(f"Integrated Brier:   {ibs:.4f}")


if __name__ == "__main__":
    main()