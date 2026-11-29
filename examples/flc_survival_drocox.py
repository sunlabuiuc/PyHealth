# Authors: Brian Paspuel (bpaspuel3) and Oladele Oluwaseun (ooladele8).
# Hu and Chen, Distributionally Robust Survival Analysis: A Novel Fairness Loss
# Without Demographics, 2022. https://arxiv.org/abs/2211.10508
"""Tune and compare Cox, DRO-COX and Weibull DRO models on FLC or SUPPORT2.

Experimental setup, following the paper:

* one fixed 20% test set; each repeat holds out 20% of the rest for validation;
* every method is trained with Adam on the full training set for 500 steps;
* linear models and two-layer networks (24 hidden units), learning rates 0.01,
  0.001 and 0.0001, and ``alpha`` in 0.1, 0.15, 0.2, 0.3, 0.4 and 0.5;
* per repeat and sensitive attribute, keep the settings whose validation
  c-index is at most 5% (relative) below the unregularized model of the same
  architecture, then take the one with the lowest validation concordance
  imparity. If none qualifies, take the highest validation c-index. The
  unregularized baselines are chosen by validation c-index.

Extension: ``weibull`` and ``dro_weibull`` fit a Weibull accelerated failure
time model, whose per-patient loss needs no sample splitting. Their baseline is
the maximum likelihood Weibull model of the same architecture. The network
outputs each patient's scale and shape; the ``_aft`` methods share one shape
(run them with ``--methods``). Group fairness is not reported for Weibull
models, whose risk score is not a Cox log hazard ratio.

Usage (``--root`` holds ``flc.csv`` or ``support2.csv``, see
``prepare_flc_csv`` and ``prepare_support2_csv``)::

    python examples/flc_survival_drocox.py run --dataset flc --root data/flc \
        --out flc_results.csv
    python examples/flc_survival_drocox.py summarize flc_results.csv

``--test-split released`` uses the test set of the authors' code, for
comparison with the paper's tables. Results depend strongly on which patients
are held out, so use a separate ``--out`` per split and report both.

``run`` appends one row per trained model and skips rows already present, so it
can be stopped and resumed, or split across processes with ``--repeats`` and a
separate ``--out`` for each. The default methods are 1200 models per dataset. ``--demo`` trains on
a small synthetic cohort instead, to check the installation.

Ablations: the table printed by ``summarize`` compares loss (average, DRO,
split DRO) and likelihood (Cox, Weibull) by architecture; ``--alphas`` shows
the effect of ``alpha``.
"""

import argparse
import csv
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from pyhealth.datasets import FLCDataset, Support2Dataset, create_sample_dataset
from pyhealth.metrics.survival import (
    concordance_imparity,
    concordance_index,
    group_fairness,
)
from pyhealth.models import (
    DROCox,
    DROWeibullAFT,
    dro_cox_split_ids,
    fit_dro_cox,
    weibull_time_scale,
)
from pyhealth.tasks import (
    SurvivalFairnessFLC,
    SurvivalFairnessSupport2,
    apply_survival_preprocessing,
    fit_survival_preprocessing,
    survival_split_ids,
)

# name: (uses DRO, uses the split, hidden units)
METHODS = {
    "cox": (False, False, None),
    "dro_cox": (True, False, None),
    "dro_cox_split": (True, True, None),
    "deepsurv": (False, False, 24),
    "deep_dro_cox": (True, False, 24),
    "deep_dro_cox_split": (True, True, 24),
    "weibull": (False, False, None),
    "dro_weibull": (True, False, None),
    "deep_weibull": (False, False, 24),
    "deep_dro_weibull": (True, False, 24),
    "weibull_aft": (False, False, None),
    "dro_weibull_aft": (True, False, None),
    "deep_weibull_aft": (False, False, 24),
    "deep_dro_weibull_aft": (True, False, 24),
}
DEFAULT_METHODS = tuple(m for m in METHODS if not m.endswith("_aft"))
ALPHAS = (0.1, 0.15, 0.2, 0.3, 0.4, 0.5)
LEARNING_RATES = (0.01, 0.001, 0.0001)
KEY = ("repeat", "method", "alpha", "lr")


def family(method: str) -> str:
    """Likelihood of a method: ``cox``, ``weibull`` or ``weibull_aft``."""
    if "weibull" not in method:
        return "cox"
    return "weibull_aft" if method.endswith("_aft") else "weibull"


def released_split_ids(samples: Mapping, repeat: int, seed: int = 7) -> dict:
    """Rebuild the test set of the authors' released code.

    Their preprocessing orders rows by demographic group (gender then age for
    FLC; age, gender, race for SUPPORT), keeping file order within a group, and
    then makes the same stratified cuts as ``survival_split_ids``. Patient IDs
    must end in the file row number, as FLC IDs and SUPPORT2 ``sno`` do. With
    ``seed=7`` and ``repeat=0`` the three parts follow their example commands.
    Here later repeats change only the validation set.
    """
    first = next(iter(samples.values()))
    if "race_group" in first:
        fields = ("age_group", "gender_group", "race_group")
    else:
        fields = ("gender_group", "age_group")
    order = sorted(
        samples,
        key=lambda i: (
            tuple(samples[i][f] for f in fields),
            int(i.rsplit("_", 1)[-1]),
        ),
    )
    events = [int(samples[i]["event"][0]) for i in order]
    rest, test, rest_events, _ = train_test_split(
        order, events, test_size=0.2, stratify=events, random_state=seed
    )
    train, val = train_test_split(
        rest, test_size=0.2, stratify=rest_events, random_state=seed + repeat
    )
    return {"train": train, "val": val, "test": test}


def make_batch(samples: Mapping, ids: Sequence[str], stats: Mapping) -> dict:
    """Preprocess the chosen patients into one full model batch."""
    rows = apply_survival_preprocessing([samples[i] for i in ids], stats)
    return {
        "patient_id": list(ids),
        "features": torch.tensor(
            np.stack([r["features"] for r in rows]), dtype=torch.float32
        ),
        "duration": torch.tensor([[float(r["duration"][0])] for r in rows]),
        "event": torch.tensor([[float(r["event"][0])] for r in rows]),
    }


def score(model: torch.nn.Module, batch: dict, samples: Mapping, prefix: str) -> dict:
    """C-index, concordance imparity and group fairness on one batch.

    Group fairness compares hazard ratios, so it is NaN for Weibull models.
    """
    with torch.no_grad():
        risk = model(features=batch["features"])["logit"].reshape(-1).numpy()
    duration = batch["duration"].reshape(-1).numpy()
    event = batch["event"].reshape(-1).numpy()
    out = {f"{prefix}_c_index": concordance_index(duration, event, risk)}
    first = samples[batch["patient_id"][0]]
    for name in sorted(k for k in first if k.endswith("_group")):
        group = [samples[i][name] for i in batch["patient_id"]]
        short = name.removesuffix("_group")
        out[f"{prefix}_ci_{short}"] = concordance_imparity(duration, event, risk, group)
        for key, smoothing in (("fg", 0.0), ("fg_smoothed", 1.0)):
            out[f"{prefix}_{key}_{short}"] = (
                group_fairness(risk, group, smoothing)
                if isinstance(model, DROCox)
                else float("nan")
            )
    return out


def train_and_score(
    dataset,
    samples: Mapping,
    split: Mapping,
    method: str,
    alpha: float | None,
    lr: float,
    seed: int,
    iterations: int = 500,
) -> dict:
    """Train one model on ``split['train']`` and score validation and test.

    Statistics are fitted on the training patients. For the split methods the
    scaler is fitted on D1 only, as in the authors' code.
    """
    _, use_split, hidden = METHODS[method]
    kind = family(method)
    train_ids = split["train"]
    d1 = None
    fit_ids = train_ids
    if use_split:
        events = [float(samples[i]["event"][0]) for i in train_ids]
        d1, _ = dro_cox_split_ids(train_ids, events, seed)
        fit_ids = d1
    stats = fit_survival_preprocessing(samples.values(), fit_ids, train_ids)
    train = make_batch(samples, train_ids, stats)
    torch.manual_seed(seed)
    if kind == "cox":
        model = DROCox(dataset, alpha=alpha, hidden_dim=hidden, d1_ids=d1)
    else:
        model = DROWeibullAFT(
            dataset,
            alpha=alpha,
            hidden_dim=hidden,
            shared_shape=kind == "weibull_aft",
            time_scale=weibull_time_scale(train["duration"], train["event"]),
        )
    fit_dro_cox(model, train, lr=lr, iterations=iterations)
    row = {}
    for part in ("val", "test"):
        row.update(score(model, make_batch(samples, split[part], stats), samples, part))
    return row


def read_rows(paths: Sequence[str | Path]) -> list[dict]:
    """Read result files, converting numeric fields."""
    rows = []
    for path in paths:
        with open(path, newline="") as stream:
            for raw in csv.DictReader(stream):
                row = {
                    k: v
                    if k in ("dataset", "test_split", "method")
                    else float(v or "nan")
                    for k, v in raw.items()
                }
                row["repeat"] = int(row["repeat"])
                rows.append(row)
    return rows


def select(rows: Sequence[dict], group: str, tolerance: float = 0.05) -> list[dict]:
    """Apply the paper's selection rule to the rows of one dataset.

    Only validation scores are used. Returns one row per repeat and method,
    with ``fallback`` true when no setting met the c-index threshold.
    """
    chosen = []
    for repeat in sorted({r["repeat"] for r in rows}):
        here = [r for r in rows if r["repeat"] == repeat]
        best = {}
        for name, (dro, _, hidden) in METHODS.items():
            base = [r for r in here if r["method"] == name]
            if base and not dro:
                pick = max(base, key=lambda r: r["val_c_index"])
                best[family(name), hidden] = pick
                chosen.append({**pick, "fallback": False})
        for name, (dro, _, hidden) in METHODS.items():
            options = [r for r in here if r["method"] == name]
            if not dro or not options:
                continue
            if (family(name), hidden) not in best:
                raise ValueError(f"{name} needs its unregularized baseline")
            floor = (1 - tolerance) * best[family(name), hidden]["val_c_index"]
            allowed = [
                r
                for r in options
                if r["val_c_index"] >= floor and np.isfinite(r[f"val_ci_{group}"])
            ]
            if allowed:
                pick = min(allowed, key=lambda r: r[f"val_ci_{group}"])
            else:
                pick = max(options, key=lambda r: r["val_c_index"])
            chosen.append({**pick, "fallback": not allowed})
    return chosen


def summarize(rows: Sequence[dict], tolerance: float = 0.05) -> str:
    """Test-set mean (std) of the selected settings, one table per attribute."""
    groups = sorted(k[len("val_ci_") :] for k in rows[0] if k.startswith("val_ci_"))
    lines = []
    for group in groups:
        chosen = select(rows, group, tolerance)
        lines.append(f"\nSensitive attribute: {group} (CI in %)")
        lines.append(
            f"{'method':20s} {'n':>2s} {'c-index':>15s} {'CI':>13s} "
            f"{'FG':>15s} {'FG smoothed':>15s}  alpha chosen; fallbacks"
        )
        for name in METHODS:
            picked = [r for r in chosen if r["method"] == name]
            if not picked:
                continue
            cells = []
            for key, factor, digits in (
                ("test_c_index", 1, 4),
                (f"test_ci_{group}", 100, 3),
                (f"test_fg_{group}", 1, 4),
                (f"test_fg_smoothed_{group}", 1, 4),
            ):
                values = factor * np.array([r[key] for r in picked])
                cells.append(f"{values.mean():.{digits}f} ({values.std():.{digits}f})")
            alphas = [r["alpha"] for r in picked if np.isfinite(r["alpha"])]
            counts = {a: alphas.count(a) for a in sorted(set(alphas))}
            note = ", ".join(f"{a:g}x{n}" for a, n in counts.items()) or "-"
            lines.append(
                f"{name:20s} {len(picked):2d} {cells[0]:>15s} {cells[1]:>13s} "
                f"{cells[2]:>15s} {cells[3]:>15s}  {note}; "
                f"{sum(r['fallback'] for r in picked)}"
            )
    return "\n".join(lines)


def load_cohort(args) -> tuple:
    """Return the sample dataset and ``{patient_id: sample}``."""
    if args.demo:
        if getattr(args, "test_split", "random") == "released":
            raise SystemExit("--demo has no released split")
        rng = np.random.default_rng(0)
        rows = []
        for i in range(120):
            x = rng.normal(size=4)
            rows.append(
                {
                    "patient_id": f"p{i}",
                    "features": x.tolist(),
                    "duration": [float(rng.exponential(np.exp(-x[0])) + 0.01)],
                    "event": [float(rng.random() < 0.7)],
                    "age_group": int(x[1] > 0),
                }
            )
        dataset = create_sample_dataset(
            rows,
            {"features": "tensor"},
            {"duration": "tensor", "event": "tensor"},
        )
    elif args.root is None:
        raise SystemExit("give --root, or --demo for synthetic data")
    elif args.dataset == "flc":
        dataset = FLCDataset(args.root).set_task(SurvivalFairnessFLC())
    else:
        base = Support2Dataset(args.root, tables=["support2"])
        dataset = base.set_task(SurvivalFairnessSupport2())
    return dataset, {str(s["patient_id"]): s for s in dataset}


def run(args) -> None:
    torch.set_num_threads(args.threads)
    dataset, samples = load_cohort(args)
    ids = sorted(samples)
    events = [float(samples[i]["event"][0]) for i in ids]
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {tuple(str(r[k]) for k in KEY) for r in read_rows([out])}
    for repeat in args.repeats:
        if args.test_split == "released":
            split = released_split_ids(samples, repeat, args.seed)
        else:
            split = survival_split_ids(ids, events, repeat, seed=args.seed)
        for method in args.methods:
            for alpha in args.alphas if METHODS[method][0] else [None]:
                for lr in args.lrs:
                    stored = float("nan") if alpha is None else alpha
                    key = (str(repeat), method, str(stored), str(float(lr)))
                    if key in done:
                        continue
                    scores = train_and_score(
                        dataset,
                        samples,
                        split,
                        method,
                        alpha,
                        lr,
                        args.seed + repeat,
                        args.iterations,
                    )
                    row = {
                        "dataset": "demo" if args.demo else args.dataset,
                        "test_split": args.test_split,
                        "repeat": repeat,
                        "method": method,
                        "alpha": stored,
                        "lr": float(lr),
                        **scores,
                    }
                    new = not out.exists()
                    with out.open("a", newline="") as stream:
                        writer = csv.DictWriter(stream, fieldnames=list(row))
                        if new:
                            writer.writeheader()
                        writer.writerow(row)
                    print(
                        f"repeat {repeat} {method} alpha={alpha} lr={lr} "
                        f"val c-index {scores['val_c_index']:.4f}",
                        flush=True,
                    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="train the grid")
    runner.add_argument("--dataset", choices=("flc", "support2"), default="flc")
    runner.add_argument("--root", help="folder with the prepared CSV")
    runner.add_argument("--out", required=True, help="results CSV (appended)")
    runner.add_argument("--demo", action="store_true", help="synthetic data")
    runner.add_argument(
        "--methods", nargs="+", choices=list(METHODS), default=list(DEFAULT_METHODS)
    )
    runner.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    runner.add_argument("--lrs", nargs="+", type=float, default=list(LEARNING_RATES))
    runner.add_argument("--repeats", nargs="+", type=int, default=list(range(10)))
    runner.add_argument("--seed", type=int, default=7)
    runner.add_argument(
        "--test-split",
        choices=("random", "released"),
        default="random",
        help="released rebuilds the authors' test set",
    )
    runner.add_argument("--iterations", type=int, default=500)
    runner.add_argument("--threads", type=int, default=1)
    summary = commands.add_parser("summarize", help="select settings and report")
    summary.add_argument("results", nargs="+", help="CSV files of one dataset")
    summary.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
    else:
        rows = read_rows(args.results)
        if len({(r["dataset"], r.get("test_split")) for r in rows}) != 1:
            raise SystemExit("summarize one dataset and test split at a time")
        print(summarize(rows, args.tolerance))


if __name__ == "__main__":
    main()
