import numpy as np
import torch
from .model import fit_breslow_hazard, predict_survival
from sksurv.util import Surv
from sksurv.metrics import (
    concordance_index_censored,
    concordance_index_ipcw,
    cumulative_dynamic_auc,
    brier_score,
    integrated_brier_score
)


@torch.no_grad()
def evaluate_survival_model(
    model,
    X_train,
    T_train,
    D_train,
    X_eval,
    T_eval,
    D_eval,
    eval_times=(30, 90, 180, 365, 730),
    T_reference=None,
    D_reference=None
):
    model.eval()

    eval_times = np.asarray(eval_times, dtype=float)

    # Fixed reference data for IPCW estimation
    if T_reference is None:
        T_reference = T_train

    if D_reference is None:
        D_reference = D_train

    y_train = Surv.from_arrays(
        event=D_reference.cpu().numpy().astype(bool),
        time=T_reference.cpu().numpy()
    )

    y_eval = Surv.from_arrays(
        event=D_eval.cpu().numpy().astype(bool),
        time=T_eval.cpu().numpy()
    )

    log_risk = model(X_eval).cpu().numpy()

    # Estimate baseline hazard using actual training data
    base_times, base_cumhaz = fit_breslow_hazard(
        model,
        X_train,
        T_train,
        D_train
    )

    survival_probs = predict_survival(
        model,
        X_eval,
        eval_times,
        base_times,
        base_cumhaz
    )

    harrell_c = concordance_index_censored(
        y_eval["event"],
        y_eval["time"],
        log_risk
    )[0]

    uno_c = concordance_index_ipcw(
        y_train,
        y_eval,
        log_risk,
        tau=eval_times[-1]
    )[0]

    auc_scores, mean_auc = cumulative_dynamic_auc(
        y_train,
        y_eval,
        log_risk,
        eval_times
    )

    _, brier_scores = brier_score(
        y_train,
        y_eval,
        survival_probs,
        eval_times
    )

    ibs_times = np.linspace(
        eval_times[0],
        eval_times[-1],
        100
    )

    ibs_survival = predict_survival(
        model,
        X_eval,
        ibs_times,
        base_times,
        base_cumhaz
    )

    ibs = integrated_brier_score(
        y_train,
        y_eval,
        ibs_survival,
        ibs_times
    )

    return {
        "harrell_c": harrell_c,
        "uno_c": uno_c,
        "mean_auc": mean_auc,
        "ibs": ibs,
        "eval_times": eval_times,
        "auc_scores": auc_scores,
        "brier_scores": brier_scores
    }
