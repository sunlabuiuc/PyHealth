# Contributor: Igor Bondar, Joeseph Stefurak, Ian Wilkey (CS 598 project)
"""Compare Gaussian, logistic and heterogeneous Survival MDN components.

Trains :class:`pyhealth.models.SurvivalMDN` three times on synthetic
right-censored data with a long right tail and reports the held-out censored
negative log-likelihood. The only difference between the runs is
``component_types``. The data are synthetic and the numbers only show how to
call the option; they say nothing about real cohorts.

Run:
    python examples/survival_mdn_component_types.py --epochs 30
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import SurvivalMDN

ARMS = {
    "gaussian": ["gaussian"] * 3,
    "logistic": ["logistic"] * 3,
    "heterogeneous": ["gaussian", "logistic", "gaussian"],
}


def make_samples(n: int, seed: int) -> list[dict]:
    """Synthetic cohort: heavy-tailed event times, about half censored."""
    rng = np.random.default_rng(seed)
    features = rng.normal(size=(n, 4)).astype(np.float32)
    log_scale = 0.6 * features[:, 0] - 0.4 * features[:, 1]
    event_time = np.exp(log_scale) * (1.0 + rng.pareto(2.5, size=n))
    censor_time = rng.exponential(scale=2.0, size=n)
    duration = np.minimum(event_time, censor_time).clip(min=0.01)
    event = (event_time <= censor_time).astype(np.float32)
    return [
        {
            "patient_id": f"p{i}",
            "features": features[i].tolist(),
            "duration": [float(duration[i])],
            "event": [float(event[i])],
        }
        for i in range(n)
    ]


def fit_and_score(component_types, train_ds, test_ds, epochs: int, seed: int) -> float:
    """Train one arm and return the test censored NLL."""
    torch.manual_seed(seed)
    model = SurvivalMDN(
        train_ds,
        hidden_dim=16,
        num_components=3,
        component_types=component_types,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
    loader = get_dataloader(train_ds, batch_size=128, shuffle=True)
    model.train()
    for _ in range(epochs):
        for batch in loader:
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
    model.eval()
    losses = []
    with torch.no_grad():
        for batch in get_dataloader(test_ds, batch_size=256, shuffle=False):
            losses.append(float(model(**batch)["loss"]))
    return float(np.mean(losses))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-train", type=int, default=1500)
    parser.add_argument("--n-test", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    def dataset(samples):
        return create_sample_dataset(
            samples=samples,
            input_schema={"features": "tensor"},
            output_schema={"duration": "tensor", "event": "tensor"},
            dataset_name="survival_mdn_component_types",
        )

    train_ds = dataset(make_samples(args.n_train, args.seed))
    test_ds = dataset(make_samples(args.n_test, args.seed + 1))
    print(f"{'components':15s} test censored NLL (lower is better)")
    for name, types in ARMS.items():
        nll = fit_and_score(types, train_ds, test_ds, args.epochs, args.seed)
        print(f"{name:15s} {nll:.4f}")


if __name__ == "__main__":
    main()
