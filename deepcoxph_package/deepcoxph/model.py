"""Standalone DeepCoxPH model and Breslow survival utilities."""

import numpy as np
import torch
import torch.nn as nn

class DeepCoxPH(nn.Module):

    def __init__(self, in_features, hidden_layers=(100,), dropout=0.1):
        super().__init__()
        layers = []
        prev_dim = in_features
        for h in hidden_layers:
            layers.extend([nn.Linear(prev_dim, h), nn.ReLU(), nn.Dropout(dropout)])
            prev_dim = h
        layers.append(nn.Linear(prev_dim, 1, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x).squeeze(-1)

def cox_partial_llk_loss(log_risk, times, events):
    """Negative Cox partial log-likelihood with Breslow ties."""
    order = torch.argsort(times, descending=True)
    log_risk = log_risk[order]
    times = times[order]
    events = events[order]
    log_cumhaz = torch.logcumsumexp(log_risk, dim=0)
    _, counts = torch.unique_consecutive(times, return_counts=True)
    group_end_indices = torch.cumsum(counts, dim=0) - 1
    risk_set_indices = torch.repeat_interleave(group_end_indices, counts)
    log_risk_set = log_cumhaz[risk_set_indices]
    uncensored_llk = (log_risk - log_risk_set) * events
    return -uncensored_llk.sum() / events.sum().clamp_min(1)

@torch.no_grad()
def fit_breslow_hazard(model, X_train, times_train, events_train):
    model.eval()
    risk_scores = torch.exp(model(X_train)).cpu().numpy()
    times = times_train.cpu().numpy()
    events = events_train.cpu().numpy()
    uniq_etime = np.sort(np.unique(times[events == 1]))
    baseline_cumhaz = []
    cum_h = 0.0
    for t in uniq_etime:
        d_t = np.sum((times == t) & (events == 1))
        risk_set_sum = np.sum(risk_scores[times >= t])
        cum_h += d_t / risk_set_sum
        baseline_cumhaz.append(cum_h)
    return (uniq_etime, np.array(baseline_cumhaz))

@torch.no_grad()
def predict_survival(model, X_test, eval_times, base_times, base_cumhaz):
    model.eval()
    risk_scores = torch.exp(model(X_test)).cpu().numpy()
    eval_times = np.asarray(eval_times)
    indices = np.searchsorted(base_times, eval_times, side='right') - 1
    H0_t = np.zeros(len(eval_times))
    valid = indices >= 0
    H0_t[valid] = base_cumhaz[indices[valid]]
    return np.exp(-np.outer(risk_scores, H0_t))
