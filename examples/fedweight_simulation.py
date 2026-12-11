"""FedWeight on simulated sites with a known covariate shift.

Contributor: Rohit C Subhash (GitHub: @mysteryyoi), external contributor, no NetID

The eICU demo is too small and too uniform to show whether FedWeight's
re-weighting helps, so this example checks it where the answer is known.

Patients belong to one of two hidden groups, A and B. The group sets the
chance of each of 30 drug codes and of an ``age:young`` token (90% of group B,
10% of group A). The outcome depends on the codes only, through a rule that
mostly reverses between young and old patients, so ``p(y | x)`` is the same at
every site. The sites differ only in their share of group B: three sources
are mostly A, and the target is mostly B. A model fitted to the sources learns
the old patients' rule, which is wrong for most target patients, unless the
training favors the source patients who look like the target's, which is what
FedWeight's density-ratio weights should do. Because the simulation knows
every site's density, the script also compares the
:class:`~pyhealth.models.DensityVAE` log density ratios with the true ones.

For several simulations it compares, on the target's test half:

* FedAvg (``train_fedweight(..., reweight=False)``);
* FedWeight with the paper's ``lam = 1``;
* FedWeight with ``lam`` picked on the target's validation half by
  :func:`~pyhealth.models.fedweight.tune_lam`.

``--control`` adds simulations without a shift (every site has the sources'
mix), where re-weighting should not help, and too large a ``lam`` should
hurt. Usage::

    python examples/fedweight_simulation.py --seeds 5 --control
"""

import argparse
import time
from collections import defaultdict

import numpy as np
import torch
from sklearn.metrics import average_precision_score

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DensityVAE, FedWeight
from pyhealth.models.fedweight import train_fedweight, tune_lam

#: Probability of ``age:young`` in each hidden group.
YOUNG = {"A": 0.1, "B": 0.9}
#: ``{site: (patients, share of group B)}``.
SHIFT = {
    "s1": (1500, 0.05),
    "s2": (1500, 0.10),
    "s3": (1500, 0.15),
    "target": (2000, 0.85),
}
NO_SHIFT = {site: (size, 0.10) for site, (size, _) in SHIFT.items()}


def simulate(sites, num_codes=30, seed=0):
    """Simulates the sites; returns the dataset, the site of each sample, the
    inputs as arrays and a function giving each site's true log density."""
    rng = np.random.default_rng(seed)
    probs = {group: rng.uniform(0.05, 0.35, num_codes) for group in YOUNG}
    causal = rng.random(num_codes) < 0.5
    w_old = rng.normal(size=num_codes) * causal
    w_young = -w_old + 0.3 * rng.normal(size=num_codes) * causal
    site_of, codes, young, scores = [], [], [], []
    for site, (size, share_b) in sites.items():
        for _ in range(size):
            group = "B" if rng.random() < share_b else "A"
            is_young = rng.random() < YOUNG[group]
            x = rng.random(num_codes) < probs[group]
            site_of.append(site)
            codes.append(x)
            young.append(is_young)
            scores.append(x @ (w_young if is_young else w_old) + rng.normal(scale=0.5))
    codes, young, scores = np.array(codes), np.array(young), np.array(scores)
    # The top 20% of each age group is positive.
    cutoff = {flag: np.quantile(scores[young == flag], 0.8) for flag in (False, True)}
    samples = [
        {
            "patient_id": str(i),
            "codes": [f"d{j:02d}" for j in np.flatnonzero(codes[i])]
            + ["age:young" if young[i] else "age:old"],
            "label": int(scores[i] > cutoff[bool(young[i])]),
        }
        for i in range(len(codes))
    ]
    dataset = create_sample_dataset(
        samples, input_schema={"codes": "multi_hot"}, output_schema={"label": "binary"}
    )

    def log_density(rows, site):
        share_b = sites[site][1]
        per_group = []
        for group, prior in (("A", 1 - share_b), ("B", share_b)):
            p, q = probs[group], YOUNG[group]
            x, y = codes[rows], young[rows]
            per_group.append(
                np.log(prior)
                + x @ np.log(p)
                + (1 - x) @ np.log(1 - p)
                + y * np.log(q)
                + (1 - y) * np.log(1 - q)
            )
        return np.logaddexp(*per_group)

    return dataset, np.array(site_of), log_density


@torch.no_grad()
def features(model, dataset):
    return torch.cat(
        [model.features(**batch) for batch in get_dataloader(dataset, batch_size=512)]
    )


@torch.no_grad()
def auprc(model, dataset):
    model.eval()
    probs, labels = [], []
    for batch in get_dataloader(dataset, batch_size=512):
        output = model(**batch)
        probs.append(output["y_prob"].ravel())
        labels.append(output["y_true"].ravel())
    return average_precision_score(torch.cat(labels).numpy(), torch.cat(probs).numpy())


def ratio_check(model, sources, rows, val, log_density, vae_fit, seed):
    """Correlation and scale of the estimated vs the true log density ratios."""
    target_x = features(model, val)
    target_vae = DensityVAE(model.n_binary, 0)
    target_vae.fit(target_x, seed=seed, **vae_fit)
    corrs, scales = [], []
    for site, data in sources.items():
        x = features(model, data)
        source_vae = DensityVAE(model.n_binary, 0)
        source_vae.fit(x, seed=seed, **vae_fit)
        estimated = (target_vae.log_density(x) - source_vae.log_density(x)).numpy()
        true = log_density(rows[site], "target") - log_density(rows[site], site)
        if true.std() > 1e-9:
            corrs.append(np.corrcoef(estimated, true)[0, 1])
            scales.append(estimated.std() / true.std())
    return (np.mean(corrs), np.mean(scales)) if corrs else (None, None)


def run(name, sites, args):
    train_kwargs = {
        "rounds": args.rounds,
        "local_epochs": args.local_epochs,
        "lr": args.lr,
        "patience": args.patience,
        "vae_fit_kwargs": {"epochs": args.vae_epochs, "lr": args.vae_lr},
    }
    results = defaultdict(list)
    for seed in range(args.seeds):
        dataset, site_of, log_density = simulate(sites, seed=seed)
        rows = {site: np.flatnonzero(site_of == site) for site in sites}
        order = np.random.default_rng(seed).permutation(rows["target"])
        half = len(order) // 2
        val = dataset.subset(sorted(order[:half]))
        test = dataset.subset(sorted(order[half:]))
        sources = {
            site: dataset.subset(rows[site]) for site in sites if site != "target"
        }

        def model_fn(dataset=dataset):
            return FedWeight(dataset)

        # Every run starts from the same parameters, as tune_lam's runs do.
        torch.manual_seed(seed)
        model = model_fn()
        train_fedweight(
            model, sources, val, val, reweight=False, seed=seed, **train_kwargs
        )
        results["FedAvg"].append(auprc(model, test))
        torch.manual_seed(seed)
        model = model_fn()
        train_fedweight(model, sources, val, val, lam=1.0, seed=seed, **train_kwargs)
        results["FedWeight, lam = 1"].append(auprc(model, test))
        tuned = tune_lam(
            model_fn, sources, val, val, lams=args.lams, seed=seed, **train_kwargs
        )
        results["FedWeight, tuned lam"].append(auprc(tuned["model"], test))
        results["picked"].append(tuned["lam"])
        corr, scale = ratio_check(
            model, sources, rows, val, log_density, train_kwargs["vae_fit_kwargs"], seed
        )
        if corr is not None:
            results["corr"].append(corr)
            results["scale"].append(scale)
        print(
            f"[{name}] seed {seed}: FedAvg {results['FedAvg'][-1]:.3f}, "
            f"lam = 1 {results['FedWeight, lam = 1'][-1]:.3f}, "
            f"tuned (lam = {tuned['lam']:g}) {results['FedWeight, tuned lam'][-1]:.3f}"
        )

    fedavg = np.array(results["FedAvg"])
    print(
        f"\n== {name}: AUPRC on the target's test half, "
        f"over {args.seeds} simulations"
    )
    for method in ("FedAvg", "FedWeight, lam = 1", "FedWeight, tuned lam"):
        scores = np.array(results[method])
        line = f"{method:<22}{scores.mean():.3f} +/- {scores.std():.3f}"
        if method != "FedAvg":
            gain = scores - fedavg
            line += f"   vs FedAvg {gain.mean():+.3f}, higher in {(gain > 0).sum()}"
            line += f"/{len(gain)}"
        print(line)
    print("lam picked:", ", ".join(f"{lam:g}" for lam in results["picked"]))
    if results["corr"]:
        print(
            "DensityVAE vs true log density ratios: "
            f"r = {np.mean(results['corr']):.2f}, "
            f"scale {np.mean(results['scale']):.2f} of the true spread"
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--lams", type=float, nargs="+", default=[1.0, 4.0, 16.0, 64.0])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--local-epochs", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--vae-epochs", type=int, default=100)
    parser.add_argument("--vae-lr", type=float, default=1e-3)
    parser.add_argument(
        "--control", action="store_true", help="Also run without shift."
    )
    args = parser.parse_args()
    started = time.time()
    run("covariate shift", SHIFT, args)
    if args.control:
        run("no shift", NO_SHIFT, args)
    print(f"done in {time.time() - started:.0f}s")


if __name__ == "__main__":
    main()
