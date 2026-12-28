"""DKAFT on MIMIC-III length of stay: reproduction and ablations.

Authors: Gayatri Gopavajhala and Abhinav Pasula

Paper: Wu et al., "Uncertainty-Aware Time-to-Event Prediction using Deep
Kernel Accelerated Failure Time Models", MLHC 2021.
https://proceedings.mlr.press/v149/wu21a.html

Setup (paper Sec. 4-5, LoS-MIMIC task)
--------------------------------------
* Cohort: the first ICU stay of each adult patient in MIMIC-III with at least
  ``--observation-hours`` (48) hours in the ICU, after PyHealth's YAIB base
  cohort exclusions.
* Inputs: the 48 hourly YAIB dynamic features (forward-filled, z-scored,
  with missing-value indicators) over the first 48 hours, and the 4 static
  features (age, sex, height, weight).
* Target: hospital length of stay in days (admission to discharge). Every
  stay has an observed discharge, so no sample is censored.
* Split: 81% train / 9% validation / 10% test by patient (the paper keeps a
  fixed 10% test set and validates on 10% of the rest). Processors are fitted
  on the training patients only.
* Metrics on the test set: MAD in days, RMSE of log LoS, Harrell's C-index,
  Gaussian CRPS of log LoS, quantile-performance (QP) curves with their
  Spearman correlation, and inference time.

Ablations (``--ablations``)
---------------------------
* ``heads``: output layer, the paper's Table 1 and Fig. 3: RNN+AFT (linear
  head), MC Dropout (p=0.2, 50 passes), DKAFT (SVGP) and DKAFT (PPGP).
* ``censoring`` (extension; the paper derives a censoring-aware objective but
  never evaluates it): right-censor 10/30/50% of the training and validation
  patients at a uniform time between the end of the observation window and
  their discharge, then train DKAFT (PPGP) with the paper's survival-function
  loss (``sigma_f + sigma_obs``, as written, or the predictive
  ``sqrt(sigma_f^2 + sigma_obs^2)``), by dropping censored patients, or by
  treating censoring times as discharges. The test set stays uncensored.
* ``dml``: deep metric learning pre-training of the encoder (paper Sec. 3.3)
  for DKAFT (PPGP).

Usage
-----
Synthetic data in the same format (runs in a few minutes on a laptop)::

    python examples/mimic3_length_of_stay_dkaft.py --synthetic

MIMIC-III v1.4 (or the MIMIC-III demo, whose ~100 patients only show that
the pipeline runs)::

    python examples/mimic3_length_of_stay_dkaft.py --root /path/to/mimic-iii \
        --cache-dir /path/to/private/cache --seeds 0 1 2 \
        --output-dir dkaft_results

On the MIMIC-III demo (51 patients in the cohort), lower ``--num-inducing``
below the number of training patients, e.g. ``--num-inducing 16``.

Seeds can run as parallel processes (after a first run has cached the
processed MIMIC-III samples) and be combined afterwards::

    python examples/mimic3_length_of_stay_dkaft.py --root ... --seeds 1 \
        --threads 6 --output-dir dkaft_seed1
    python examples/mimic3_length_of_stay_dkaft.py --merge dkaft_seed0 \
        dkaft_seed1 dkaft_seed2 --output-dir dkaft_results

Results
-------
On the MIMIC-III demo (51 patients, 6 for testing, 3 seeds; full MIMIC-III
was not run), DKAFT (SVGP/PPGP) reaches a log-RMSE of 0.42/0.44 against 0.84
for RNN+AFT, a CRPS of 0.30/0.28 against 0.52 for MC Dropout, and predicts
about 8x faster than MC Dropout. QP curves, DML and the censoring strategies
cannot be told apart on 6 test patients. See
``examples/mimic3_length_of_stay_dkaft.md`` for all tables, the comparison
with the paper and the differences from its setup.
"""

import argparse
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
import polars as pl
import torch
from scipy.stats import norm, spearmanr

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.metrics.survival import concordance_index
from pyhealth.models import DKAFT
from pyhealth.tasks.yaib_mimic3 import _parse_time, _YAIBMIMIC3Task
from pyhealth.trainer import Trainer


# --------------------------------------------------------------------- task
class LengthOfStayMIMIC3(_YAIBMIMIC3Task):
    """Hospital length of stay from the first hours of the first ICU stay.

    One sample per patient: the patient's first ICU stay, if it passes the
    YAIB base cohort and lasts at least ``observation_hours``. ``dynamic``
    holds hourly bins ``0 .. observation_hours - 1``; ``duration`` is the
    hospital length of stay of that admission in days and ``event`` is 1.
    """

    task_name: str = "DKAFTLengthOfStayMIMIC3"
    input_fields: ClassVar[tuple[str, ...]] = ()
    input_schema: ClassVar[dict[str, Any]] = {
        "dynamic": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "series",
                        "values": [len(_YAIBMIMIC3Task.DYNAMIC_FEATURES)],
                        "impute": [
                            {"method": "forward_fill"},
                            {"method": "mean", "by_dims": ()},
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
        "static": (
            "jagged",
            {
                "levels": [
                    {
                        "ordering": "single",
                        "values": [len(_YAIBMIMIC3Task.STATIC_FEATURES)],
                        "impute": [
                            {"method": "mean", "by_dims": ()},
                            {"method": "zero"},
                        ],
                        "normalize": {"method": "zscore"},
                        "missing_indicator": True,
                    }
                ]
            },
        ),
    }
    output_schema: ClassVar[dict[str, Any]] = {
        "duration": "tensor",
        "event": "tensor",
    }
    _EXTRA_TABLES: ClassVar[tuple[str, ...]] = ("admissions",)

    def __init__(self, observation_hours: int = 48) -> None:
        super().__init__()
        self.observation_hours = observation_hours

    def __call__(self, patient: Any) -> list[dict[str, Any]]:
        all_stays = self._stays(patient)
        if all_stays.height == 0:
            return []
        stays, hourly, static = self._base_cohort(patient, all_stays)
        first = all_stays.row(0, named=True)  # stays are sorted by intime
        stay = stays.filter(pl.col("stay_id") == first["stay_id"])
        if stay.height == 0:
            return []
        stay = stay.row(0, named=True)
        if stay["los_hours"] < self.observation_hours:
            return []
        admission = (
            patient.get_events(event_type="admissions", return_df=True)
            .select(
                pl.col("admissions/hadm_id").cast(pl.Int64).alias("hadm_id"),
                pl.col("timestamp").alias("admittime"),
                _parse_time("admissions/dischtime").alias("dischtime"),
            )
            .filter(pl.col("hadm_id") == stay["hadm_id"])
            .drop_nulls()
        )
        if admission.height == 0:
            return []
        admission = admission.row(0, named=True)
        days = (admission["dischtime"] - admission["admittime"]).total_seconds()
        days /= 86400
        if days <= 0:
            return []
        stay_id = stay["stay_id"]
        return [
            {
                "patient_id": patient.patient_id,
                "stay_id": stay_id,
                "dynamic": self._dynamic(
                    hourly, stay_id, self.observation_hours - 1
                ),
                "static": self._static_record(static[stay_id]),
                "duration": [days],
                "event": [1.0],
            }
        ]


# --------------------------------------------------------------------- data
def load_mimic3(
    root: str, observation_hours: int, dev: bool, cache_dir: str | None = None
):
    """Train/validation/test datasets from MIMIC-III, split by patient.

    ``cache_dir`` is where PyHealth stores processed copies of the data; keep
    it inside storage allowed by the MIMIC-III data use agreement.
    """
    from pyhealth.datasets import MIMIC3Dataset, PatientSplit

    dataset = MIMIC3Dataset(
        root=root,
        tables=["labevents", "chartevents", "outputevents", "admissions"],
        dev=dev,
        cache_dir=cache_dir,
    )
    return dataset.set_task(
        LengthOfStayMIMIC3(observation_hours),
        split=PatientSplit(ratios=(0.81, 0.09, 0.10), seed=42),
    )


def synthetic_samples(n: int, hours: int, seed: int = 0) -> list[dict]:
    """Patients in the YAIB MIMIC-III format with a known LoS mechanism.

    Log LoS (days) depends on the trajectory (recent level of feature 0, trend
    of feature 1) and on age, plus noise whose scale grows with feature 2, so
    a model with meaningful uncertainty should be most accurate where it is
    most confident. 30% of the dynamic values are missing.
    """
    rng = np.random.default_rng(seed)
    n_features = len(LengthOfStayMIMIC3.DYNAMIC_FEATURES)
    samples = []
    for i in range(n):
        values = rng.normal(size=(hours, n_features))
        age = float(rng.uniform(18, 90))
        noise_sd = 0.15 + 0.35 * abs(values[:, 2].mean()) * math.sqrt(hours) / 2
        log_los = (
            1.3
            + 0.5 * values[-6:, 0].mean()
            + 0.25 * (values[-1, 1] - values[0, 1])
            + 0.01 * (age - 60)
            + noise_sd * rng.normal()
        )
        values[rng.random(values.shape) < 0.3] = np.nan
        samples.append(
            {
                "patient_id": f"p{i}",
                "dynamic": {
                    "time": [float(h) for h in range(hours)],
                    "values": values,
                },
                "static": {
                    "values": [[age, float(rng.integers(2)), np.nan, 80.0]]
                },
                "duration": [float(np.exp(log_los)) + hours / 24],
                "event": [1.0],
            }
        )
    return samples


def load_synthetic(n: int, hours: int):
    """Train/validation/test datasets of synthetic patients (81/9/10%)."""
    dataset = create_sample_dataset(
        samples=synthetic_samples(n, hours),
        input_schema=LengthOfStayMIMIC3.input_schema,
        output_schema=LengthOfStayMIMIC3.output_schema,
        dataset_name="synthetic_los",
    )
    order = np.random.default_rng(42).permutation(n)
    n_test, n_val = n // 10, int(0.09 * n)
    test, val, train = np.split(order, [n_test, n_test + n_val])
    return tuple(dataset.subset(sorted(part)) for part in (train, val, test))


# ---------------------------------------------------------------- censoring
class CensoredLoader:
    """Replaces the labels of chosen patients with a right-censored time.

    Args:
        loader: The wrapped dataloader.
        censor_times: Patient ID to censoring time.
        as_event: Mark censored patients as discharged at the censoring time
            (the naive baseline) instead of censored.
    """

    def __init__(self, loader, censor_times: dict[str, float], as_event: bool):
        self.loader, self.dataset = loader, loader.dataset
        self.censor_times, self.as_event = censor_times, as_event

    def __len__(self) -> int:
        return len(self.loader)

    def __getattr__(self, name: str) -> Any:
        # batch_size and other DataLoader attributes the Trainer reads
        return getattr(self.loader, name)

    def __iter__(self):
        for batch in self.loader:
            duration = batch["duration"].clone().float()
            event = batch["event"].clone().float()
            for i, patient_id in enumerate(batch["patient_id"]):
                if patient_id in self.censor_times:
                    duration[i] = self.censor_times[patient_id]
                    event[i] = 1.0 if self.as_event else 0.0
            yield {**batch, "duration": duration, "event": event}


def choose_censoring(
    loaders, fraction: float, min_time: float, seed: int
) -> dict[str, float]:
    """Censor ``fraction`` of the patients in ``loaders`` at a uniform time.

    The censoring time is uniform between ``min_time`` (the end of the
    observation window) and the patient's true duration.
    """
    durations = {}
    for loader in loaders:
        for batch in loader:
            for pid, d in zip(batch["patient_id"], batch["duration"].reshape(-1)):
                durations[pid] = float(d)
    rng = np.random.default_rng(seed)
    patients = sorted(durations)
    chosen = rng.choice(len(patients), round(fraction * len(patients)), False)
    times = {}
    for index in chosen:
        pid = patients[index]
        low = min(min_time, durations[pid])
        times[pid] = low + (durations[pid] - low) * float(rng.uniform())
    return times


# ------------------------------------------------------------ configuration
@dataclass(frozen=True)
class RunConfig:
    """One model configuration of an ablation."""

    name: str
    head: str = "ppgp"
    mc_dropout: float = 0.0
    dml: bool = False
    censor_fraction: float = 0.0
    censor_strategy: str = "survival"  # "survival", "drop" or "as_event"
    censor_std: str = "sum"


def ablation_configs(args) -> dict[str, list[RunConfig]]:
    """The configurations of each ablation (shared ones run only once)."""
    linear = RunConfig("RNN+AFT", head="linear")
    svgp = RunConfig("DKAFT (SVGP)", head="svgp")
    ppgp = RunConfig("DKAFT (PPGP)", head="ppgp")
    configs = {
        "heads": [
            linear,
            RunConfig("MC Dropout", head="linear", mc_dropout=0.2),
            svgp,
            ppgp,
        ],
        "dml": [ppgp, RunConfig("DKAFT (PPGP) + DML", head="ppgp", dml=True)],
        "censoring": [ppgp],
    }
    for fraction in args.censor_fractions:
        pct = f"{round(100 * fraction)}%"
        base = replace(ppgp, censor_fraction=fraction)
        configs["censoring"] += [
            replace(base, name=f"{pct} censored: survival loss (paper)"),
            replace(
                base,
                name=f"{pct} censored: survival loss, sqrt sigma",
                censor_std="sqrt",
            ),
            replace(
                base, name=f"{pct} censored: drop censored", censor_strategy="drop"
            ),
            replace(
                base,
                name=f"{pct} censored: censoring as discharge",
                censor_strategy="as_event",
            ),
        ]
    return {name: configs[name] for name in args.ablations}


# ------------------------------------------------------------------ metrics
@torch.no_grad()
def predict(model: DKAFT, loader, mc_samples: int) -> dict[str, np.ndarray]:
    """Predictive mean/variance of log LoS and the true labels of a loader."""
    model.eval()
    outputs = {"mean": [], "variance": [], "duration": [], "event": []}
    start = time.perf_counter()
    for batch in loader:
        mean, variance = model.predict_distribution(mc_samples=mc_samples, **batch)
        outputs["mean"].append(mean.cpu())
        outputs["variance"].append(variance.cpu())
        outputs["duration"].append(batch["duration"].reshape(-1).float())
        outputs["event"].append(batch["event"].reshape(-1).float())
    result = {k: torch.cat(v).numpy() for k, v in outputs.items()}
    result["seconds"] = time.perf_counter() - start
    return result


def evaluate(pred: dict[str, np.ndarray], quantiles: int = 10) -> dict[str, Any]:
    """Point, ranking, calibration and uncertainty metrics (paper Sec. 5.1)."""
    mu, var = pred["mean"], pred["variance"]
    days, y = pred["duration"], np.log(pred["duration"])
    sigma = np.sqrt(var)
    w = (y - mu) / sigma
    # closed-form CRPS of a Gaussian forecast (Gneiting and Raftery, 2007)
    crps = sigma * (
        w * (2 * norm.cdf(w) - 1) + 2 * norm.pdf(w) - 1 / math.sqrt(math.pi)
    )
    qs = np.arange(1, quantiles + 1) / quantiles
    qp_mad, qp_rmse = [], []
    for q in qs:
        keep = var <= np.quantile(var, q)
        qp_mad.append(float(np.median(np.abs(days[keep] - np.exp(mu[keep])))))
        qp_rmse.append(float(np.sqrt(np.mean((y[keep] - mu[keep]) ** 2))))
    return {
        "mad": float(np.median(np.abs(days - np.exp(mu)))),
        "rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
        "c_index": float(concordance_index(days, pred["event"], -mu)),
        "crps": float(crps.mean()),
        "qp_spearman_mad": float(spearmanr(qs, qp_mad)[0]),
        "qp_spearman_rmse": float(spearmanr(qs, qp_rmse)[0]),
        "mad_at_10pct": qp_mad[0],
        "rmse_at_10pct": qp_rmse[0],
        "inference_seconds": pred["seconds"],
        "qp_mad": qp_mad,
        "qp_rmse": qp_rmse,
    }


# ----------------------------------------------------------------- training
def optimizer_factory(model: DKAFT, lr: float, weight_decay: float, head_lr: float):
    """Adam with the original parameter groups (encoder with weight decay)."""

    def factory(params, **kwargs):
        return torch.optim.Adam(
            [
                {
                    "params": model.feature_parameters(),
                    "lr": lr,
                    "weight_decay": weight_decay,
                },
                {"params": model.head_parameters(), "lr": head_lr},
            ]
        )

    return factory


def run(config: RunConfig, data, args, seed: int) -> dict[str, Any]:
    """Train one configuration with one seed and evaluate it on the test set."""
    train_ds, val_ds, test_ds = data
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    def loader(ds, shuffle):
        return get_dataloader(ds, batch_size=args.batch_size, shuffle=shuffle)

    train_loader, val_loader = loader(train_ds, True), loader(val_ds, False)
    test_loader = loader(test_ds, False)
    if config.censor_fraction > 0:
        censor = choose_censoring(
            [loader(train_ds, False), val_loader],
            config.censor_fraction,
            args.min_time,
            seed,
        )
        if config.censor_strategy == "drop":
            keep = [
                i
                for i in range(len(train_ds))
                if train_ds[i]["patient_id"] not in censor
            ]
            # censored validation patients stay, as censored, for early stopping
            train_loader = loader(train_ds.subset(keep), True)
        as_event = config.censor_strategy == "as_event"
        train_loader = CensoredLoader(train_loader, censor, as_event)
        val_loader = CensoredLoader(val_loader, censor, as_event)

    model = DKAFT(
        train_ds,
        seq_keys=["dynamic"],
        static_keys=["static"],
        head=config.head,
        mc_dropout=config.mc_dropout,
        censor_std=config.censor_std,
        num_inducing=args.num_inducing,
    ).to(args.device)
    start = time.perf_counter()
    if config.dml:
        model.pretrain_encoder(
            train_loader,
            val_loader,
            epochs=args.dml_epochs,
            patience=args.dml_patience,
        )
    model.initialize_inducing_points(train_loader)
    trainer = Trainer(model, metrics=[], enable_logging=False, device=args.device)
    trainer.train(
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        epochs=args.epochs,
        optimizer_class=optimizer_factory(model, 3e-4, 1e-2, 1e-2),
        monitor="loss",
        monitor_criterion="min",
        patience=args.patience,
    )
    train_seconds = time.perf_counter() - start
    mc_samples = 50 if config.mc_dropout > 0 else 1
    metrics = evaluate(predict(model, test_loader, mc_samples))
    metrics["train_seconds"] = train_seconds
    return metrics


# ------------------------------------------------------------------ reports
SUMMARY = [
    ("mad", "MAD (days)"),
    ("rmse", "log-RMSE"),
    ("c_index", "C-index"),
    ("crps", "CRPS"),
    ("qp_spearman_rmse", "QP rho (RMSE)"),
    ("rmse_at_10pct", "RMSE @10% var"),
    ("inference_seconds", "Infer. (s)"),
    ("train_seconds", "Train (s)"),
]


def markdown_table(rows: list[tuple[str, list[dict]]]) -> str:
    """Mean +- std over seeds of the summary metrics."""
    lines = [
        "| Configuration | " + " | ".join(label for _, label in SUMMARY) + " |",
        "|---" * (len(SUMMARY) + 1) + "|",
    ]
    for name, results in rows:
        cells = []
        for key, _ in SUMMARY:
            values = np.array([r[key] for r in results], dtype=float)
            std = values.std(ddof=1) if len(values) > 1 else 0.0
            cells.append(f"{values.mean():.3f} ± {std:.3f}")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_report(raw: dict, output: Path) -> None:
    """Print the tables per ablation and save ``results.md``/``results.json``."""
    report, ablations = [], {}
    for key, entry in raw.items():
        ablation, name = key.split("/", 1)
        ablations.setdefault(ablation, []).append((name, entry["results"]))
    for ablation, rows in ablations.items():
        table = markdown_table(rows)
        report.append(f"### {ablation}\n\n{table}\n")
        print(f"\n### {ablation}\n{table}\n", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    (output / "results.md").write_text("\n".join(report))
    (output / "results.json").write_text(json.dumps(raw, indent=2))
    print(f"Saved {output / 'results.md'} and {output / 'results.json'}")


def merge(directories: list[str], output: Path) -> None:
    """Combine ``results.json`` of runs with different seeds."""
    merged: dict[str, dict] = {}
    for directory in directories:
        runs = json.loads((Path(directory) / "results.json").read_text())
        for key, entry in runs.items():
            if key not in merged:
                merged[key] = {**entry, "seeds": [], "results": []}
            merged[key]["seeds"] += entry["seeds"]
            merged[key]["results"] += entry["results"]
    write_report(merged, output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", help="MIMIC-III v1.4 (or demo) directory")
    source.add_argument("--synthetic", action="store_true")
    source.add_argument(
        "--merge", nargs="+", metavar="DIR", help="combine results of earlier runs"
    )
    parser.add_argument("--dev", action="store_true", help="1000 MIMIC patients")
    parser.add_argument("--cache-dir", help="where PyHealth caches processed data")
    parser.add_argument("--synthetic-patients", type=int, default=2000)
    parser.add_argument("--observation-hours", type=int, default=48)
    parser.add_argument(
        "--ablations",
        nargs="+",
        default=["heads", "censoring", "dml"],
        choices=["heads", "censoring", "dml"],
    )
    parser.add_argument("--censor-fractions", type=float, nargs="+",
                        default=[0.1, 0.3, 0.5])
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--dml-epochs", type=int, default=50)
    parser.add_argument("--dml-patience", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--num-inducing", type=int, default=512)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--output-dir", default="dkaft_results")
    args = parser.parse_args()
    if args.merge:
        merge(args.merge, Path(args.output_dir))
        return
    if args.threads:
        torch.set_num_threads(args.threads)
    # censoring times are drawn after the observation window
    args.min_time = args.observation_hours / 24

    if args.synthetic:
        data = load_synthetic(args.synthetic_patients, args.observation_hours)
    else:
        data = load_mimic3(
            args.root, args.observation_hours, args.dev, args.cache_dir
        )
    print("patients (train/val/test):", [len(part) for part in data])

    cache: dict[tuple, dict] = {}
    raw = {}
    for ablation, configs in ablation_configs(args).items():
        for config in configs:
            results = []
            for seed in args.seeds:
                key = (replace(config, name=""), seed)
                if key not in cache:
                    print(f"[{ablation}] {config.name} (seed {seed})", flush=True)
                    cache[key] = run(config, data, args, seed)
                results.append(cache[key])
            raw[f"{ablation}/{config.name}"] = {
                "config": asdict(config),
                "seeds": args.seeds,
                "results": results,
            }
    write_report(raw, Path(args.output_dir))


if __name__ == "__main__":
    main()
