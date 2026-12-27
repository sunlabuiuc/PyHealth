"""Resolve the training plan that each role executes.

The order is fixed. Both roles start from the runner defaults, then
``controls.training`` applies to both, then a role's own
``controls_override.training``. Both plans use the paper's scoring keys.
Role overrides cannot change the cohort, split, seeds, labels or metrics.
"""

import copy

from .config import Experiment, Optimizer, TrainingOverride
from .results import ROLES

# Reports predating the defaults snapshot used this fixed recipe.
LEGACY_TRAINING = {
    "epochs": 10,
    "batch_size": 64,
    "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 0.001}},
    "trainer": {
        "weight_decay": 0.0,
        "max_grad_norm": 5.0,
        "monitor": "loss",
        "monitor_criterion": "min",
        "load_best_model_at_last": True,
    },
}

DEFAULT_TRAINING = copy.deepcopy(LEGACY_TRAINING)


def _optimizer(shared: dict, override: Optimizer) -> dict:
    """Merge optimizer settings, starting fresh when the target path changes.

    A parameter of one optimizer class, such as the AdamW ``betas``, can be
    invalid for another. An override that names a different target path therefore
    brings only the parameters it states.
    """
    target = override.target or shared["target"]
    params = shared["params"].copy() if target == shared["target"] else {}
    params.update(copy.deepcopy(override.params))
    return {"target": target, "params": params}


def _apply(plan: dict, settings: TrainingOverride | None) -> dict:
    """Write only the fields a level states onto the plan it receives."""
    if settings is None:
        return plan
    for field in ("epochs", "batch_size", "optimizer", "trainer"):
        if field not in settings.model_fields_set:
            continue
        value = getattr(settings, field)
        if field == "optimizer":
            plan[field] = _optimizer(plan[field], value)
        elif field == "trainer":
            # An explicit null is a stated value, such as disabling clipping.
            for option in value.model_fields_set:
                plan[field][option] = getattr(value, option)
        else:
            plan[field] = value
    return plan


def _shared_training(experiment: Experiment, defaults: dict | None = None) -> dict:
    """The plan both roles inherit: runner defaults, then controls.training."""
    plan = copy.deepcopy(DEFAULT_TRAINING if defaults is None else defaults)
    plan["metrics"] = experiment.metric_names
    return _apply(plan, experiment.controls.training)


def _role_training(
    experiment: Experiment, defaults: dict | None = None
) -> dict[str, dict]:
    """Each role's effective plan. No nested value is shared between roles."""
    shared = _shared_training(experiment, defaults)
    roles = dict(
        zip(ROLES, (experiment.reproduction, experiment.baseline), strict=True)
    )
    plans = {}
    for role, model in roles.items():
        override = model.controls_override
        plans[role] = _apply(
            copy.deepcopy(shared), override.training if override else None
        )
    return plans
