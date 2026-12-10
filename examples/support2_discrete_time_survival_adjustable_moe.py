"""Adjustable survival MoE vs MTLR and Personalized MoE on SUPPORT2, with ablations.

Author: Trustan Price (NetID: tpric5).
Paper: Let the Experts Speak: Improving Survival Prediction & Calibration via
Mixture-of-Experts Heads, Morrill et al., ML4H 2025.
https://proceedings.mlr.press/v297/morrill26a.html

Usage::

    # Quick check on synthetic SUPPORT2-shaped data (no download, ~1 minute):
    python examples/support2_discrete_time_survival_adjustable_moe.py --synthetic

    # Real data: put support2.csv (UCI dataset 880) in data/support2/.
    python examples/support2_discrete_time_survival_adjustable_moe.py \\
        --root data/support2 --experiment all

Pipeline: ``Support2Dataset`` -> ``DiscreteTimeSurvivalSupport2`` (new task,
bin edges and feature scaling fitted on training patients only) ->
``AdjustableSurvivalMoE`` (new), compared with the existing
``PersonalizedSurvivalMoE`` -> censoring-aware evaluation. The paper's Fixed
head is proposed separately in PyHealth PR #1622 and is not repeated here.

Setup. One patient-level 80/10/10 split (seed 42) of the 8,872 patients
present in every feature set (the 8,873 complete-case patients minus one
with no day-3 scores), shared by all experiments. Unless an ablation says
otherwise, inputs are the ``extended`` set (49 features, no
outcome-adjacent inputs; see the task's note on the day-3 time origin), which
differs from the reference code's inputs, so absolute numbers are not
expected to match the paper exactly. Bins are 100 finite bins plus an
overflow bin, fitted on training times. Adam, batch 64, early stopping on validation NLL
with patience 10 (max 200 epochs). Paper hyperparameters per head:
Adjustable (186 units, 2 layers, 10 experts, lr 5e-3), Personalized (128, 1,
8, 5e-4). "MTLR" is the Personalized head with one
expert, i.e. a single MTLR output layer, the paper's main baseline.

Metrics, all on the test split and comparable across bin settings because
they are computed on a fixed set of real-time horizons, not on bins:

* C-index: Harrell's, with risk = minus the median survival time read off
  the linearly interpolated curve (as in the paper).
* Brier@25/50/75: IPCW Brier score at the 25th/50th/75th percentiles of
  training event times.
* ECE: IPCW equal-mass expected calibration error (10 groups) of
  ``P(T <= t)``, averaged over 19 horizons at training event-time quantiles
  0.05, 0.10, ..., 0.95. This re-implements the paper's metric; the paper
  averages over its 100 bins instead.

Experiments (``--experiment``):

* ``heads``: the paper's Table 1 rows for MTLR, Adjustable and Personalized
  (extended features, 100 uniform bins, the paper's bin setting).
* ``features``: ablation 1, feature set (deepsurv / extended / day3 /
  reference) for every head. The paper uses only the reference code's
  inputs, which include whole-stay costs and other non-baseline fields.
* ``bins``: ablation 2, time-bin spacing (uniform vs quantile) at 10, 25, 50
  and 100 bins. The paper uses 100 uniform bins only.
* ``balance``: ablation 3, load-balancing weight 0, 0.01, 0.1 for the
  Adjustable head. The paper only discusses it qualitatively.

The paper already varies the number of experts (its Figure 9), so that is
deliberately not repeated here.

Results on SUPPORT2 are recorded in ``RESULTS`` at the bottom of this file
and in the JSON written to ``--output``. In short: with the reference
code's inputs the C-index reproduces the paper (about 0.81), about 0.04 of
it comes from non-baseline inputs, the three heads differ by at most 0.013,
and quantile time bins calibrate better than the paper's uniform bins.
"""

import argparse
import copy
import csv
import json
import math
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import yaml

from pyhealth.datasets import Support2Dataset
from pyhealth.metrics.survival import concordance_index, ipcw_brier_score
from pyhealth.models import AdjustableSurvivalMoE, PersonalizedSurvivalMoE
from pyhealth.tasks import DiscreteTimeSurvivalSupport2, fit_time_bin_edges

HEADS = {
    "MTLR": (PersonalizedSurvivalMoE, {"hidden_dim": 128, "num_experts": 1}, 5e-4),
    "Adjustable": (
        AdjustableSurvivalMoE,
        {"hidden_dim": 186, "num_experts": 10, "num_hidden_layers": 2},
        5e-3,
    ),
    "Personalized": (
        PersonalizedSurvivalMoE,
        {"hidden_dim": 128, "num_experts": 8},
        5e-4,
    ),
}


@dataclass
class RunResult:
    """Test metrics and settings of one training run."""

    head: str
    seed: int
    features: str
    num_bins: int
    spacing: str
    load_balance_weight: float
    actual_bins: int
    epochs: int
    seconds: float
    c_index: float
    brier_25: float
    brier_50: float
    brier_75: float
    ece: float


# ---------------------------------------------------------------- data ----


def write_synthetic_support2(root: Path, n: int = 600, seed: int = 0) -> None:
    """Write a SUPPORT2-shaped CSV whose death times depend on age and crea."""
    rng = np.random.default_rng(seed)
    config = Path(__file__).parents[1] / "pyhealth/datasets/configs/support2.yaml"
    columns = ["sno"] + yaml.safe_load(config.read_text())["tables"]["support2"][
        "attributes"
    ]
    with (root / "support2.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, restval="")
        writer.writeheader()
        for i in range(1, n + 1):
            age, crea = rng.uniform(20, 90), rng.lognormal(0.1, 0.4)
            scale = 1500 * math.exp(-0.03 * (age - 60) - 0.8 * (crea - 1))
            death_time = rng.exponential(scale) + 3
            censor_time = rng.uniform(30, 2000)
            writer.writerow(
                {
                    "sno": i,
                    "age": f"{age:.2f}",
                    "meanbp": f"{rng.normal(85, 15):.1f}",
                    "hrt": f"{rng.normal(95, 20):.0f}",
                    "resp": f"{rng.normal(23, 6):.0f}",
                    "temp": f"{rng.normal(37.2, 0.8):.1f}",
                    "sod": f"{rng.normal(137, 5):.0f}",
                    "wblc": f"{rng.lognormal(2.3, 0.4):.2f}",
                    "crea": f"{crea:.2f}",
                    "sex": rng.choice(["male", "female"]),
                    "num.co": str(rng.integers(0, 4)),
                    "race": rng.choice(["white", "black", "hispanic", ""]),
                    "diabetes": str(rng.integers(0, 2)),
                    "dementia": "0",
                    "ca": rng.choice(["no", "yes", "metastatic"]),
                    "d.time": f"{min(death_time, censor_time):.0f}",
                    "death": int(death_time <= censor_time),
                    # Day-3 covariates for the extended/day3/reference sets.
                    "scoma": str(rng.choice([0, 0, 0, 26, 100])),
                    "sps": f"{rng.normal(25, 8):.1f}",
                    "aps": f"{rng.normal(35, 15):.0f}",
                    "hday": str(rng.integers(1, 10)),
                    "adlsc": f"{rng.uniform(0, 7):.2f}",
                    "dzgroup": rng.choice(["ARF/MOSF w/Sepsis", "CHF", "COPD", "Coma"]),
                    "pafi": f"{rng.normal(250, 80):.0f}",
                    "alb": rng.choice(["", f"{rng.normal(3, 0.5):.1f}"]),
                    "bili": f"{rng.lognormal(0, 0.6):.2f}",
                    "bun": f"{rng.lognormal(3, 0.5):.0f}",
                    "urine": rng.choice(["", f"{rng.normal(2000, 800):.0f}"]),
                    "avtisst": f"{rng.normal(22, 8):.0f}",
                    "ph": f"{rng.normal(7.4, 0.07):.2f}",
                    "glucose": rng.choice(["", f"{rng.normal(150, 50):.0f}"]),
                    "edu": str(rng.integers(6, 18)),
                    "adls": f"{rng.integers(0, 7)}",
                    "adlp": rng.choice(["", f"{rng.integers(0, 7)}"]),
                    "prg2m": f"{rng.uniform(0.1, 0.9):.2f}",
                    "prg6m": f"{rng.uniform(0.1, 0.9):.2f}",
                    "income": rng.choice(["", "under $11k", "$25-$50k"]),
                    "charges": f"{rng.lognormal(10, 1):.0f}",
                    "totcst": rng.choice(["", f"{rng.lognormal(9.5, 1):.0f}"]),
                    "totmcst": rng.choice(["", f"{rng.lognormal(9.5, 1):.0f}"]),
                    "surv2m": f"{rng.uniform(0.2, 0.9):.3f}",
                    "surv6m": f"{rng.uniform(0.1, 0.8):.3f}",
                    "dnr": rng.choice(["no dnr", "dnr after sadm"]),
                    "dnrday": str(rng.integers(0, 30)),
                }
            )


def raw_samples(
    dataset: Support2Dataset, feature_set: str
) -> dict[str, tuple[np.ndarray, float, int]]:
    """Unscaled features, times and events per patient for one feature set."""
    task = DiscreteTimeSurvivalSupport2(bin_edges=[1e12], feature_set=feature_set)
    samples = dataset.set_task(task)
    return {
        str(s["patient_id"]): (
            np.asarray(s["features"], float),
            float(s["duration"][0]),
            int(s["event"][0]),
        )
        for s in samples
    }


def make_split(patient_ids: set[str], seed: int = 42) -> dict[str, set]:
    """Patient-level 80/10/10 split of IDs, independent of input order."""
    ids = np.array(sorted(patient_ids, key=int))
    order = np.random.default_rng(seed).permutation(len(ids))
    n_test = n_val = len(ids) // 10
    return {
        "train": set(ids[order[n_test + n_val :]]),
        "val": set(ids[order[n_test : n_test + n_val]]),
        "test": set(ids[order[:n_test]]),
    }


def train_statistics(raw: dict, train_ids: set) -> dict:
    """Feature scaling and time statistics from training patients only."""
    rows = [raw[i] for i in train_ids]
    features = np.stack([r[0] for r in rows])
    durations = np.array([r[1] for r in rows])
    events = np.array([r[2] for r in rows])
    scale = features.std(0)
    scale[scale == 0] = 1.0
    return {
        "feature_mean": features.mean(0).tolist(),
        "feature_scale": scale.tolist(),
        "train_durations": durations,
        "train_event_times": durations[events == 1],
    }


def make_tensors(
    dataset: Support2Dataset,
    parts: dict,
    stats: dict,
    edges: list[float],
    feature_set: str,
) -> dict:
    """Apply the discrete-time task and stack each split into tensors."""
    task = DiscreteTimeSurvivalSupport2(
        bin_edges=edges,
        feature_set=feature_set,
        feature_mean=stats["feature_mean"],
        feature_scale=stats["feature_scale"],
    )
    samples = dataset.set_task(task)
    rows = {name: [] for name in parts}
    for s in samples:
        for name, members in parts.items():
            if str(s["patient_id"]) in members:
                rows[name].append(s)
    out = {}
    for name, items in rows.items():
        out[name] = {
            "features": torch.stack([torch.as_tensor(s["features"]) for s in items]),
            "time_bin": torch.tensor([int(s["time_bin"][0]) for s in items]),
            "event": torch.tensor([int(s["event"][0]) for s in items]),
            "duration": np.array([float(s["duration"][0]) for s in items]),
        }
    out["num_categories"] = task.num_categories
    return out


# ------------------------------------------------------------- metrics ----


def curve_at(survival: np.ndarray, edges: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Linearly interpolate S(t) through (0, 1) and (edges[j], S_j)."""
    grid = np.concatenate([[0.0], edges])
    curves = np.concatenate([np.ones((len(survival), 1)), survival], 1)
    return np.stack([np.interp(times, grid, row) for row in curves])


def median_survival(survival: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """First time the interpolated curve reaches 0.5 (last edge if never)."""
    grid = np.concatenate([[0.0], edges])
    curves = np.concatenate([np.ones((len(survival), 1)), survival], 1)
    medians = np.full(len(curves), grid[-1])
    for i, row in enumerate(curves):
        below = np.nonzero(row <= 0.5)[0]
        if below.size:
            j = below[0]
            s0, s1 = row[j - 1], row[j]
            frac = (s0 - 0.5) / max(s0 - s1, 1e-12)
            medians[i] = grid[j - 1] + frac * (grid[j] - grid[j - 1])
    return medians


def km_censoring(durations: np.ndarray, events: np.ndarray):
    """Kaplan-Meier estimate of the censoring survival function G.

    Defined here (rather than imported from a private PyHealth helper) so the
    example depends only on public APIs. It uses the same estimator as
    ``pyhealth.metrics.survival.ipcw_brier_score``.

    Args:
        durations: Observed times, shape ``[n]``.
        events: 1 for an observed event, 0 for censoring, shape ``[n]``.

    Returns:
        A function ``g(t, left=False)`` giving ``G(t)``, or the left limit
        ``G(t-)`` when ``left`` is true.
    """
    censored_flag = np.asarray(events) == 0
    times = np.unique(durations)
    at_risk = np.array([(durations >= t).sum() for t in times], dtype=float)
    censored = np.array(
        [((durations == t) & censored_flag).sum() for t in times], dtype=float
    )
    surv = np.cumprod(1.0 - censored / at_risk)

    def g(t: np.ndarray, left: bool = False) -> np.ndarray:
        idx = np.searchsorted(times, t, side="left" if left else "right") - 1
        return np.where(idx >= 0, surv[np.clip(idx, 0, None)], 1.0)

    return g


def ipcw_ece(
    durations: np.ndarray,
    events: np.ndarray,
    survival_at: np.ndarray,
    horizons: np.ndarray,
    groups: int = 10,
) -> float:
    """IPCW equal-mass ECE of P(T <= t), averaged over horizons.

    At each horizon, patients with an observed event by ``t`` have label 1
    and weight ``1 / G(T)``; patients still at risk have label 0 and weight
    ``1 / G(t)``; patients censored before ``t`` get weight 0. Patients are
    sorted by predicted risk into equal-size groups and the weighted
    observed event rate is compared with the weighted mean prediction.
    """
    g = km_censoring(durations, events)
    # G(T-) for events, as in ipcw_brier_score, and G(t) for those at risk.
    g_own = np.clip(g(durations, left=True), 1e-8, None)
    g_t = np.clip(g(horizons), 1e-8, None)
    errors = []
    for k, t in enumerate(horizons):
        pred = 1 - survival_at[:, k]
        died = (durations <= t) & (events == 1)
        at_risk = durations > t
        weight = np.where(died, 1 / g_own, np.where(at_risk, 1 / g_t[k], 0.0))
        keep = weight > 0
        pred, label, weight = pred[keep], died[keep].astype(float), weight[keep]
        total, ece = weight.sum(), 0.0
        for idx in np.array_split(np.argsort(pred), groups):
            w = weight[idx]
            if w.sum() == 0:
                continue
            gap = np.average(label[idx], weights=w) - np.average(pred[idx], weights=w)
            ece += w.sum() / total * abs(gap)
        errors.append(ece)
    return float(np.mean(errors))


def evaluate(
    model: torch.nn.Module, data: dict, edges: list[float], horizons: dict
) -> dict:
    """Censoring-aware test metrics of one trained model."""
    model.eval()
    with torch.no_grad():
        survival = model(features=data["features"])["survival"].double().numpy()
    durations, events = data["duration"], data["event"].numpy()
    edges = np.asarray(edges)
    risk = -median_survival(survival, edges)
    brier_times = horizons["brier"]
    s_brier = curve_at(survival, edges, brier_times)
    s_ece = curve_at(survival, edges, horizons["ece"])
    return {
        "c_index": concordance_index(durations, events, risk),
        **{
            f"brier_{q}": ipcw_brier_score(durations, events, s_brier[:, i], t)
            for i, (q, t) in enumerate(zip((25, 50, 75), brier_times))
        },
        "ece": ipcw_ece(durations, events, s_ece, horizons["ece"]),
    }


# ------------------------------------------------------------ training ----


def train_one(
    head: str,
    data: dict,
    seed: int,
    load_balance_weight: float = 0.01,
    max_epochs: int = 200,
    patience: int = 10,
) -> tuple[torch.nn.Module, int]:
    """Train one head with early stopping on validation NLL."""
    cls, kwargs, lr = HEADS[head]
    torch.manual_seed(seed)
    kwargs = dict(kwargs)
    if cls is AdjustableSurvivalMoE:
        kwargs["load_balance_weight"] = load_balance_weight
    model = cls(
        None,
        input_dim=data["train"]["features"].shape[1],
        num_time_bins=data["num_categories"],
        **kwargs,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    train, val = data["train"], data["val"]
    generator = torch.Generator().manual_seed(seed)
    best, best_state, stale, epoch = math.inf, None, 0, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(len(train["event"]), generator=generator)
        for batch in order.split(64):
            out = model(
                features=train["features"][batch],
                time_bin=train["time_bin"][batch],
                event=train["event"][batch],
            )
            optimizer.zero_grad()
            out["loss"].backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            nll = model(
                features=val["features"],
                time_bin=val["time_bin"],
                event=val["event"],
            )["nll"].item()
        if nll < best - 1e-5:
            best, best_state, stale = nll, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= patience:
                break
    if best_state is None:
        raise RuntimeError(f"{head}: validation NLL was never finite")
    model.load_state_dict(best_state)
    return model, epoch


# ---------------------------------------------------------- experiments ----


def experiment_grid(name: str, seeds: list[int]) -> list[dict]:
    """List (head, features, bins, spacing, lambda, seed) runs."""
    base = {"features": "extended", "num_bins": 100, "spacing": "uniform", "lam": 0.01}
    runs = []
    if name in ("heads", "all"):
        runs += [dict(base, head=head) for head in HEADS]
    if name in ("features", "all"):
        # "extended" is the baseline row; under "all" it comes from "heads".
        sets = ("deepsurv", "day3", "reference")
        sets = sets if name == "all" else ("deepsurv", "extended", "day3", "reference")
        for features in sets:
            runs += [dict(base, head=head, features=features) for head in HEADS]
    if name in ("bins", "all"):
        for head in ("Adjustable", "Personalized"):
            for spacing in ("uniform", "quantile"):
                for num_bins in (10, 25, 50, 100):
                    if (num_bins, spacing) == (100, "uniform") and name == "all":
                        continue  # already run in "heads"
                    runs += [dict(base, head=head, num_bins=num_bins, spacing=spacing)]
    if name in ("balance", "all"):
        lams = (0.0, 0.1) if name == "all" else (0.0, 0.01, 0.1)
        runs += [dict(base, head="Adjustable", lam=lam) for lam in lams]
    return [dict(run, seed=seed) for run in runs for seed in seeds]


def summarize(results: list[RunResult]) -> list[dict]:
    """Mean and standard deviation over seeds for each configuration."""
    groups: dict[tuple, list[RunResult]] = {}
    for r in results:
        key = (r.head, r.features, r.num_bins, r.spacing, r.load_balance_weight)
        groups.setdefault(key, []).append(r)
    rows = []
    for (head, features, bins, spacing, lam), runs in groups.items():
        row = {
            "head": head,
            "features": features,
            "bins": bins,
            "spacing": spacing,
            "lam": lam,
            "n": len(runs),
        }
        for metric in ("c_index", "brier_25", "brier_50", "brier_75", "ece"):
            values = np.array([getattr(r, metric) for r in runs])
            row[metric] = float(values.mean())
            row[metric + "_sd"] = float(values.std(ddof=1)) if len(runs) > 1 else 0.0
        rows.append(row)
    return rows


def main() -> None:
    """Parse arguments, run the chosen experiment and print a summary."""
    torch.set_num_threads(1)  # small MLPs: one thread per run is fastest on CPU
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", default="data/support2")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument(
        "--experiment",
        choices=["heads", "features", "bins", "balance", "all"],
        default="heads",
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--max-epochs", type=int, default=200)
    parser.add_argument("--output", default="survival_moe_results.json")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="keep runs already in --output and skip their configurations",
    )
    args = parser.parse_args()

    tmp = None
    root = Path(args.root)
    if args.synthetic:
        tmp = tempfile.TemporaryDirectory()
        root = Path(tmp.name)
        write_synthetic_support2(root)
        args.max_epochs = min(args.max_epochs, 5)
        args.seeds = args.seeds[:1]
        if args.output == parser.get_default("output"):
            args.output = str(root / "survival_moe_results.json")
    try:
        run_experiments(args, root)
    finally:
        if tmp is not None:
            tmp.cleanup()


def run_experiments(args: argparse.Namespace, root: Path) -> None:
    """Load SUPPORT2 from ``root``, train every configured run, report."""
    dataset = Support2Dataset(
        root=str(root),
        tables=["support2"],
        cache_dir=str(root / ".cache"),
        num_workers=1,
    )
    runs = experiment_grid(args.experiment, args.seeds)
    feature_sets = sorted({r["features"] for r in runs} | {"extended"})
    raws = {fs: raw_samples(dataset, fs) for fs in feature_sets}
    # Same patients and split for every feature set: those present in all.
    shared = set.intersection(*(set(raw) for raw in raws.values()))
    parts = make_split(shared)
    stats = {fs: train_statistics(raw, parts["train"]) for fs, raw in raws.items()}
    # Horizons depend only on training times, identical across feature sets.
    event_times = stats["extended"]["train_event_times"]
    horizons = {
        "brier": np.quantile(event_times, [0.25, 0.50, 0.75]),
        "ece": np.quantile(event_times, np.linspace(0.05, 0.95, 19)),
    }
    sizes = [len(parts[k]) for k in ("train", "val", "test")]
    print(f"train/val/test patients: {sizes}")
    print(f"Brier horizons (days): {np.round(horizons['brier'], 1).tolist()}")

    cache: dict[tuple, tuple] = {}
    results: list[RunResult] = []
    output = Path(args.output)
    if args.resume and output.exists():
        for row in json.loads(output.read_text())["runs"]:
            row.setdefault("actual_bins", row["num_bins"])
            results.append(RunResult(**row))
    done = {
        (r.head, r.features, r.num_bins, r.spacing, r.load_balance_weight, r.seed)
        for r in results
    }
    for i, run in enumerate(runs, 1):
        run_id = (
            run["head"],
            run["features"],
            run["num_bins"],
            run["spacing"],
            run["lam"],
            run["seed"],
        )
        if run_id in done:
            continue
        key = (run["features"], run["num_bins"], run["spacing"])
        if key not in cache:
            fs_stats = stats[run["features"]]
            # SUPPORT2 times are whole days, so tied quantile edges are
            # merged (e.g. 100 quantile bins become 96); see actual_bins.
            edges = fit_time_bin_edges(
                fs_stats["train_durations"],
                run["num_bins"],
                run["spacing"],
                merge_ties=True,
            )
            data = make_tensors(dataset, parts, fs_stats, edges, run["features"])
            cache[key] = (edges, data)
        edges, data = cache[key]
        start = time.time()
        model, epochs = train_one(
            run["head"], data, run["seed"], run["lam"], args.max_epochs
        )
        metrics = evaluate(model, data["test"], edges, horizons)
        result = RunResult(
            head=run["head"],
            seed=run["seed"],
            features=run["features"],
            num_bins=run["num_bins"],
            spacing=run["spacing"],
            load_balance_weight=run["lam"],
            actual_bins=len(edges),
            epochs=epochs,
            seconds=round(time.time() - start, 1),
            **{k: float(v) for k, v in metrics.items()},
        )
        results.append(result)
        print(
            f"[{i}/{len(runs)}] {run['head']:>12} {run['features']:>8} "
            f"bins={run['num_bins']:>3} {run['spacing']:>8} lam={run['lam']:<4} "
            f"seed={run['seed']} C={result.c_index:.4f} ECE={result.ece:.4f} "
            f"B50={result.brier_50:.4f} ({result.seconds}s, {epochs} ep)"
        )
        Path(args.output).write_text(
            json.dumps(
                {
                    "runs": [asdict(r) for r in results],
                    "summary": summarize(results),
                },
                indent=2,
            )
        )
    print(
        "\nhead         features bins spacing  lam   C-index  B@25   B@50   B@75   ECE"
    )
    for row in summarize(results):
        print(
            f"{row['head']:<12} {row['features']:<8} {row['bins']:>4} "
            f"{row['spacing']:<8} {row['lam']:<5}"
            f" {row['c_index']:.4f}  {row['brier_25']:.4f} {row['brier_50']:.4f}"
            f" {row['brier_75']:.4f} {row['ece']:.4f}"
        )


RESULTS = """
SUPPORT2 results: test split (887 patients), mean +/- sample SD over seeds
0, 1, 2. Run with ``--experiment features``, ``bins`` and ``balance``
(``--experiment all`` runs the same 84 configurations). C = Harrell's
C-index; B@q = IPCW Brier at the q-th percentile of training event times
(14, 56 and 253 days); ECE = IPCW equal-mass ECE averaged over 19 horizons.

1) Heads and feature set (100 uniform bins, lambda = 0.01)

    features    head           C              B@25   B@50   B@75   ECE
    deepsurv    MTLR           0.613 +/- .006 0.139  0.210  0.230  0.042
    (27)        Adjustable     0.626 +/- .003 0.139  0.207  0.226  0.043
                Personalized   0.621 +/- .005 0.139  0.208  0.226  0.038
    extended    MTLR           0.737 +/- .003 0.108  0.153  0.179  0.039
    (49)        Adjustable     0.737 +/- .005 0.111  0.153  0.179  0.043
                Personalized   0.742 +/- .004 0.107  0.150  0.175  0.037
    day3        MTLR           0.764 +/- .001 0.096  0.137  0.169  0.037
    (69)        Adjustable     0.766 +/- .003 0.099  0.134  0.171  0.040
                Personalized   0.770 +/- .004 0.095  0.134  0.167  0.036
    reference   MTLR           0.802 +/- .002 0.075  0.104  0.146  0.039
    (84)        Adjustable     0.807 +/- .004 0.074  0.101  0.144  0.037
                Personalized   0.810 +/- .003 0.073  0.101  0.142  0.038
    Paper (Table 1, reference-code inputs, 5 seeds):
                MTLR           0.799          0.156  0.149  0.148  0.057
                Adjustable     0.798          0.158  0.145  0.143  0.048
                Personalized   0.808          0.154  0.142  0.138  0.048

Findings. (a) With inputs close to the reference code's, the C-index
reproduces the paper (Personalized 0.810 vs 0.808; MTLR 0.802 vs 0.799;
Adjustable 0.807 vs 0.798). (b) About 0.04 of that C-index depends on
inputs that are not baseline predictors: removing whole-stay charges and costs, the
SUPPORT model's own survival estimates and DNR status/day ("day3") lowers
C by about 0.04 and raises Brier@50 from about 0.10 to 0.135 for every head.
(c) The head ordering mostly matches the paper's direction (Personalized
has the best C in three of four feature sets; Adjustable is best on
deepsurv) but the gaps are small: at most 0.007 C with the richer feature
sets (about 1-2 seed SDs) and 0.013 on deepsurv. On the extended and day3 sets
the Adjustable head roughly ties MTLR on C (0.737 vs 0.737; 0.766 vs
0.764) with slightly worse ECE (0.043 vs 0.039; 0.040 vs 0.037). (d)
Absolute Brier and ECE differ from the paper because the horizons and ECE
implementation differ (see the module docstring), so compare them within
this table only.

2) Time-bin spacing x number of bins (extended features, lambda = 0.01)

    bins   spacing    Adjustable C / ECE     Personalized C / ECE
    10     uniform    0.733 / 0.117          0.744 / 0.113
    25     uniform    0.734 / 0.076          0.744 / 0.073
    50     uniform    0.732 / 0.055          0.745 / 0.048
    100    uniform    0.737 / 0.043          0.742 / 0.037
    10     quantile   0.738 / 0.037          0.745 / 0.031
    25     quantile   0.741 / 0.034          0.746 / 0.030
    50     quantile   0.741 / 0.032          0.746 / 0.029
    100*   quantile   0.739 / 0.034          0.745 / 0.031
    * whole-day ties merge 4 quantile edges, leaving 96 bins.

Finding. Discrimination barely depends on the bins, but calibration does.
Uniform bins put most deaths in the first bin (with 10 uniform bins the
first spans about 200 days, while the median training death is at 56
days), so the survival curve is coarse exactly where risk is concentrated: ECE is 0.11
with 10 uniform bins and still 0.04 at the paper's 100. Quantile bins give
better calibration than 100 uniform bins with as few as 10 bins, and 25-50
quantile bins give the lowest ECE in this study for both heads. Early
Brier@25 also improves (Personalized 0.104 vs 0.107; Adjustable 0.104-0.107
vs 0.111 with 100 uniform bins).

3) Load-balancing weight (Adjustable, extended, 100 uniform bins)

    lambda   C              ECE
    0.0      0.741 +/- .002 0.043
    0.01     0.737 +/- .005 0.043
    0.1      0.740 +/- .003 0.044

Finding. Within this range the penalty has no measurable effect on
discrimination or calibration (differences are within one seed SD), so the
paper's choice of 0.01 is not a sensitive hyperparameter for these metrics.
Expert usage itself was not measured here.

Limitations: one fixed split and three seeds; all feature sets use day-3
measurements with time counted from study entry (138 patients who died by
day 3 are kept), so excluding outcome-adjacent inputs is not a strict
landmark analysis; and "reference" approximates (does not copy) the
reference code's 42 inputs and imputation. Runtime on a laptop CPU: about
7-10 s per MTLR/Personalized run and 50-130 s per Adjustable run.
"""

if __name__ == "__main__":
    main()
