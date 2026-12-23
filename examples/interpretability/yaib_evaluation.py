# Author: Vlad Voropaev
"""Valid-only RQ2 perturbations on a fixed batch of YAIB stays (CPU)."""

from statistics import fmean

import numpy as np
import torch

from pyhealth.metrics.interpretability import Evaluator
from pyhealth.metrics.interpretability.feature_recovery import (
    _evaluate_faithfulness_batch,
    _select_valid_top_masks,
)
from pyhealth.metrics.interpretability.utils import SampleClass

from .yaib_regression_probe import summarize_changes


def eligible(inputs: dict, attrs: dict) -> dict:
    """Rank observed cells only, never missingness bits or imputed values."""
    if inputs.keys() != attrs.keys():
        raise ValueError("Attribution keys must match model inputs")
    valid = {}
    for key, (x, _, steps) in inputs.items():
        if x.ndim not in (2, 3) or attrs[key].shape != x.shape or x.shape[-1] % 2:
            raise ValueError("Expected one attribution per input coordinate")
        if not torch.isfinite(x).all() or not torch.isfinite(attrs[key]).all():
            raise ValueError("Nonfinite inputs or attributions")
        _, missing = x.chunk(2, dim=-1)
        if not ((missing == 0) | (missing == 1)).all():
            raise ValueError("Expected binary missingness indicators")
        if (
            steps.shape != (len(x), x.size(1) if x.ndim == 3 else 1)
            or steps.dtype != torch.bool
        ):
            raise ValueError("Expected one boolean validity flag per step")
        observed = (missing == 0) & (steps.unsqueeze(-1) if x.ndim == 3 else steps)
        valid[key] = torch.cat((observed, torch.zeros_like(observed)), -1)
    if not torch.cat([v.flatten(1) for v in valid.values()], 1).any(1).all():
        raise ValueError("Stay has no observed features")
    return valid


def predicted_class(prob, classifier_type):
    """Keep both binary classes and score the originally predicted class."""
    return torch.where(prob >= 0.5, SampleClass.POSITIVE, SampleClass.NEGATIVE)


@torch.no_grad()
def mortality_scores(model, inputs, attrs, percentages):
    """Reuse the RQ2 evaluator, including valid-only budgets and tie handling."""
    valid = eligible(inputs, attrs)
    _, by_metric, included = _evaluate_faithfulness_batch(
        Evaluator(model, sample_filter=predicted_class),
        model,
        inputs,
        attrs,
        valid,
        model.dataset.input_processors,
        percentages,
        use_abs=False,
        target_idx=None,
    )
    if not included.all():
        raise ValueError("Unexpected exclusion from the shared test cohort")
    return {
        str(p): {name: scores[p].mean().item() for name, scores in by_metric.items()}
        for p in percentages
    }


@torch.no_grad()
def kidney_scores(model, inputs, targets, attrs, percentages):
    """Provisional absolute sensitivity (mg/dL); never apply a class threshold.

    Perturb the same batch in its original order, without reloading or joining rows.
    Average over boundary ties within each stay before averaging over stays.
    """
    valid = eligible(inputs, attrs)
    ranking = {key: score.abs() for key, score in attrs.items()}

    def predict(batch):
        output = model(**batch)["y_prob"]
        if output.shape != targets.shape or output.numel() != len(targets):
            raise ValueError("Expected one prediction per stay")
        _, (pred,) = model.label_processor.to_numpy(targets, output)
        return pred.reshape(-1)

    full = predict(inputs)
    scores = {}
    for p in percentages:
        draws, counts = _select_valid_top_masks(
            ranking, valid, p, torch.ones(len(full), dtype=torch.bool)
        )

        def ablate(top, keep):
            return predict(
                {
                    k: (
                        x.masked_fill(valid[k] & (~top[k] if keep else top[k]), 0),
                        time,
                        mask,
                    )
                    for k, (x, time, mask) in inputs.items()
                }
            )

        removed = np.stack([ablate(top, False) for top in draws])
        retained = np.stack([ablate(top, True) for top in draws])
        per_stay = [
            summarize_changes(
                [float(full[i])] * n, removed[:n, i].tolist(), retained[:n, i].tolist()
            )
            for i, n in enumerate(counts)
        ]
        scores[str(p)] = {key: fmean(s[key] for s in per_stay) for key in per_stay[0]}
    return scores
