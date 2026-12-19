"""Competing risks on the Framingham cohort with Neural Fine-Gray.

Contributor: Haozhe Zhao (haozhez6).
Paper: Neural Fine-Gray: Monotonic neural networks for competing risks.
https://proceedings.mlr.press/v209/jeanselme23a.html

Trains NeuralFineGray on FraminghamDataset with CompetingRisksFramingham, sets the
scores next to the Framingham rows of Tables 2 and 3 of the paper, and runs two studies
of task options that the paper does not examine. Without --root the script simulates a
cohort with the Framingham columns and needs no download. Scores on the simulated cohort
are not comparable with the rows of the paper, which are then shown for layout only.

Setup. The cohort has 4,434 participants: 1,157 have cardiovascular disease (CVD)
first, 787 die without CVD and 2,490 are censored. The protocol is the paper's: 5 folds
stratified on the event, each training fold split 80/10/10 into parts for fitting, for
selecting a configuration and for early stopping, and a random search over the learning
rate (1e-3, 1e-4), the batch size (100, 250), dropout (0, 0.25, 0.5, 0.75) and 1 to 4
layers of 25 or 50 units for hidden_dims and survival_dims. The search trains the first
--draws of the paper's 100 configurations and keeps the one with the lowest loss on the
selection part. With seed 0 the folds, the parts and the configurations are those of
the authors' code. The horizons are the quartiles of the observed event times of both
causes: 2,153.75, 4,589.5 and 6,620.75 days.

Three things differ from the authors' code. CompetingRisksPreprocessor is fitted on the
fitting part, while the authors impute and scale on all rows. The PyHealth Trainer runs
Adam with weight decay 1e-3 on the weights and not on the biases, and stops after 30
epochs without a new lowest loss on the stopping part, while their loop stops after
four epochs in a row whose loss does not fall. The noncompeting model of Table 3 is
NeuralFineGray with one risk on labels with death as censoring, while theirs keeps both
heads and maximizes the sum of the likelihoods of the two causes.

Two scorings are printed. The paper's notebook scores a cause with scikit-survival
after recoding the other cause as censoring. Paper scoring applies that recoding and
then pyhealth.metrics.competing_risks, which on this cohort equals the scikit-survival
value to the three decimals shown. PyHealth scoring keeps a participant with the other
cause in the score as someone known to be free of the scored cause.

The numbers are from the real cohort with seed 0, 100 draws and at most 1,000 epochs.
Each is a mean over the 5 folds and SD is the standard deviation over folds. Unless it
says otherwise, a statement also holds with seed 1.

Table 2. With paper scoring the C-index of CVD at the three horizons is 0.873, 0.811,
0.780 against 0.872, 0.812, 0.782 in the paper, and the Brier score is 0.049, 0.094,
0.128 against 0.050, 0.095, 0.128. For death (the competing row of Table 3 in the
paper) the C-index is 0.742, 0.713, 0.713 against 0.745, 0.717, 0.713 and the Brier
score is 0.027, 0.070, 0.112 in both. The gaps are at most 0.004 for the C-index and
0.001 for the Brier score (twice that with seed 1), below the SD over folds (0.019 to
0.066 and 0.003 to 0.009). The search has the paper's size. The Trainer loop and the
preprocessing are the likely sources of the rest; no run separates the two. The scoring
matters more: PyHealth scoring gives death a C-index of 0.729, 0.693, 0.687 and a Brier
score of 0.025, 0.066, 0.103.

Table 3. The paper reports worse CVD scores for its noncompeting model: C-index 0.862,
0.807, 0.780 and Brier score 0.053, 0.099, 0.129. That difference is not reproduced.
The one risk model reaches 0.869, 0.812, 0.784 and 0.049, 0.094, 0.126 with paper
scoring, which is 0.007, 0.005, 0.004 above and 0.004, 0.005, 0.003 below the paper's
row. The competing risks model minus the one risk model is 0.004, -0.001, -0.003 in
C-index (SD 0.006, 0.003, 0.005) and at most 0.002 in Brier score.

Study 1, covariate source. Later exams fill 456 of the 675 covariate values missing at
the baseline exam. Keeping to the baseline exam changes no mean by more than 0.002: the
C-index of CVD is 0.871, 0.808, 0.773 against 0.872, 0.807, 0.773.

Study 2, CVD at baseline. CVD is recorded at the baseline exam for 161 participants.
Without them in the test folds the C-index of CVD falls from 0.872, 0.807, 0.773 to
0.774, 0.745, 0.725 for the same models, so much of the discrimination in Table 2 is
disease known at baseline. Training without them (include_prevalent=False) lowers the
Brier score on the other participants from 0.047, 0.095, 0.130 to 0.043, 0.090, 0.126
(paired SD 0.001). Their C-index is 0.787, 0.759, 0.737, up by 0.013, 0.014, 0.012 (SD
0.010, 0.006, 0.006). With seed 1 the gain is smaller; only its direction is stable.

Usage (the simulated run takes a little over a minute on one CPU thread; the real run
adds --root DIR --draws 100 --epochs 1000 --workers 12 and takes about half an hour):
    python examples/framingham_competing_risks_neural_fine_gray.py
Options: --root DIR --folds 5 --epochs 100 --draws 3 --seed 0 --workers 1.
"""

import argparse
import io
import logging
import tempfile
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from contextlib import redirect_stderr, redirect_stdout, suppress
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import ParameterSampler, StratifiedKFold, train_test_split

from pyhealth.datasets import FraminghamDataset, create_sample_dataset, get_dataloader
from pyhealth.metrics.competing_risks import (
    CensoringDistribution,
    MetricSupportError,
    competing_risk_brier,
    competing_risk_concordance,
)
from pyhealth.models import NeuralFineGray
from pyhealth.tasks import CompetingRisksFramingham
from pyhealth.tasks.competing_risks import CompetingRisksPreprocessor
from pyhealth.trainer import Trainer

Sample = dict[str, Any]
Config = dict[str, Any]
Job = tuple[CompetingRisksFramingham, list[list[Sample]], Config, np.ndarray, int, int]
Table = dict[str, Any]

CVD, DEATH = 1, 2
CAUSES = {CVD: "CVD", DEATH: "death"}
AUTHOR_CODES = np.array([0, 2, 1])
QUANTILES = {"q25": 0.25, "q50": 0.5, "q75": 0.75}
COLUMNS = [f"{metric} {name}" for metric in ("C-index", "Brier") for name in QUANTILES]
WIDTHS = [[units] * depth for units in (25, 50) for depth in (1, 2, 3, 4)]
SEARCH_GRID = {
    "learning_rate": [1e-3, 1e-4],
    "batch": [100, 250],
    "dropout": [0.0, 0.25, 0.5, 0.75],
    "layers_surv": WIDTHS,
    "layers": WIDTHS,
}
SEARCH_SIZE = 100
WEIGHT_DECAY = 1e-3
PATIENCE = 30
NONCOMPETING = "CVD, noncompeting"
PAPER_MEAN = {
    "CVD": (0.872, 0.812, 0.782, 0.050, 0.095, 0.128),
    "death": (0.745, 0.717, 0.713, 0.027, 0.070, 0.112),
    NONCOMPETING: (0.862, 0.807, 0.780, 0.053, 0.099, 0.129),
}
PAPER_SD = {
    "CVD": (0.024, 0.029, 0.018, 0.003, 0.010, 0.004),
    "death": (0.055, 0.038, 0.022, 0.003, 0.004, 0.005),
    NONCOMPETING: (0.029, 0.032, 0.020, 0.004, 0.011, 0.005),
}


def simulate_cohort(folder: Path, seed: int, size: int = 800) -> None:
    """Write a simulated cohort with the Framingham columns to ``framingham.csv``.

    A participant has up to three exams about six years apart and is
    followed for 24 years. Both hazards grow with age, smoking and diabetes.
    A myocardial infarction or a stroke before the first exam gives CVD on
    day 0. Every exam leaves some measurements empty.

    Args:
        folder: Existing folder that receives the file.
        seed: Seed of the simulation.
        size: Number of participants.
    """
    rng = np.random.default_rng(seed)
    base = pd.DataFrame({"RANDID": np.arange(1, size + 1)})
    base["SEX"] = rng.integers(1, 3, size)
    base["AGE"] = rng.integers(32, 71, size)
    base["SYSBP"] = (108 + 0.9 * (base.AGE - 32) + rng.normal(0, 18, size)).round()
    base["DIABP"] = (0.45 * base.SYSBP + 23 + rng.normal(0, 8, size)).round()
    spreads = {
        "TOTCHOL": (237, 44),
        "BMI": (26, 4),
        "HEARTRTE": (76, 12),
        "GLUCOSE": (82, 14),
    }
    for name, (mean, spread) in spreads.items():
        base[name] = rng.normal(mean, spread, size).round()
    rates = {
        "DIABETES": 0.04,
        "CURSMOKE": 0.49,
        "BPMEDS": 0.03,
        "PREVAP": 0.03,
        "PREVMI": 0.03,
        "PREVSTRK": 0.01,
    }
    for name, rate in rates.items():
        base[name] = (rng.random(size) < rate).astype(int)
    base["CIGPDAY"] = base.CURSMOKE * rng.integers(1, 41, size)
    base["educ"] = pd.Series(rng.integers(1, 5, size)).mask(rng.random(size) < 0.03)
    base["PREVCHD"] = base[["PREVAP", "PREVMI"]].max(axis=1)
    base["PREVHYP"] = ((base.SYSBP >= 140) | (base.DIABP >= 90)).astype(int)
    frailty = 0.09 * (base.AGE - 50) + 0.4 * base.CURSMOKE + 0.5 * base.DIABETES
    risk = 0.7 * frailty + 0.015 * (base.SYSBP - 133) + 0.5 * (base.SEX == 1)
    cvd_day = np.ceil(46000 * np.exp(-risk) * rng.weibull(1.2, size))
    cvd_day[(base.PREVMI + base.PREVSTRK) > 0] = 0
    death_day = np.ceil(38000 * np.exp(-frailty) * rng.weibull(1.6, size))
    base["TIMEDTH"] = np.minimum(death_day, 8766)
    base["DEATH"] = (death_day <= 8766).astype(int)
    base["CVD"] = (cvd_day <= base.TIMEDTH).astype(int)
    base["TIMECVD"] = np.where(base.CVD == 1, cvd_day, base.TIMEDTH)
    measured = ["GLUCOSE", "TOTCHOL", "BPMEDS", "CIGPDAY", "BMI"]
    exams = []
    for period, day in enumerate((0, 2175, 4350), start=1):
        days = (rng.normal(day, 80, size) * (period > 1)).round()
        exam = base.assign(PERIOD=period, TIME=days)
        exam["AGE"] += (days / 365.25).round()
        exam["SYSBP"] += rng.normal(2 * period - 2, 10, size).round()
        lost = rng.random((size, 5)) < [0.09, 0.012, 0.014, 0.007, 0.004]
        exam[measured] = exam[measured].mask(lost)
        attends = (days < base.TIMEDTH) & (rng.random(size) < 0.9)
        exams.append(exam[attends | (period == 1)])
    table = pd.concat(exams).sort_values(["RANDID", "PERIOD"])
    table.to_csv(folder / "framingham.csv", index=False)


def start_process() -> None:
    """Keep a process on one CPU thread and silence the PyHealth log."""
    logging.getLogger("pyhealth").setLevel(logging.WARNING)
    torch.set_num_threads(1)


def load_samples(dataset: FraminghamDataset, **task_options: Any) -> dict[int, Sample]:
    """Apply a task configuration and return its samples by participant id.

    Args:
        dataset: The loaded cohort.
        **task_options: Arguments of CompetingRisksFramingham.

    Returns:
        The sample of every participant that the task keeps.
    """
    task = CompetingRisksFramingham(**task_options)
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        sample_dataset = dataset.set_task(task, num_workers=1)
    return {int(sample["patient_id"]): sample for sample in sample_dataset}


def fit_and_predict(job: Job) -> tuple[float, np.ndarray]:
    """Train one configuration on one fold with the PyHealth Trainer.

    The preprocessor is fitted on the fitting part only. The Trainer stops
    early on the loss of the stopping part and restores the best weights.

    Args:
        job: The task, the samples of the fitting, selection, stopping and
            test parts, the configuration, the horizons in days, the maximum
            number of epochs and the seed of the weights and the batches.

    Returns:
        The loss on the selection part and the cumulative incidence of the
        test part, [participants, horizons, risks].
    """
    task, parts, config, horizons, epochs, seed = job
    processor = CompetingRisksPreprocessor().fit(parts[0])
    fitting, selection, stopping, test = (processor.transform(part) for part in parts)
    schemas = task.input_schema, task.output_schema
    fitting_set = create_sample_dataset(fitting, *schemas)
    stopping_set = create_sample_dataset(stopping, *schemas)
    torch.manual_seed(seed)
    model = NeuralFineGray(
        fitting_set,
        input_dim=len(task.feature_names),
        num_risks=task.num_risks,
        hidden_dims=config["layers"],
        survival_dims=config["layers_surv"],
        dropout=config["dropout"],
    )
    trainer = Trainer(model, device="cpu", enable_logging=False)
    with redirect_stderr(io.StringIO()):
        trainer.train(
            get_dataloader(fitting_set, config["batch"], shuffle=True),
            get_dataloader(stopping_set, len(stopping)),
            epochs=epochs,
            optimizer_params={"lr": config["learning_rate"]},
            weight_decay=WEIGHT_DECAY,
            monitor="loss",
            monitor_criterion="min",
            patience=PATIENCE,
        )
    keys = ("features", "time", "event")
    held = {key: [sample[key] for sample in selection] for key in keys}
    features = [sample["features"] for sample in test]
    scaled = horizons / processor.state["time_scale"]
    model.eval()
    with torch.no_grad():
        loss = model(**held)["loss"].item()
        return loss, model.predict_cif(features, scaled).numpy()


class CrossValidation:
    """Fixed folds of one cohort with the random search of the paper.

    Folds are stratified on the event label. Each training fold is split
    80/10/10 into a fitting part, a part that selects the configuration and a
    part for early stopping. The label is passed in the authors' coding, which
    gives the folds and the parts of their code for the same seed.

    Args:
        dataset: The loaded cohort.
        num_folds: Number of folds.
        epochs: Maximum number of training epochs.
        draws: Number of configurations that the search tries per fold.
        seed: Seed of the splits, the search, the weights and the batches.
        run: ``map`` or the ``map`` method of a process pool.

    Attributes:
        ids: Participant ids in increasing order.
        times: Days to the first event or to censoring, per participant.
        events: Event label per participant, 0 for censoring.
        folds: Fitting, selection, stopping and test indices of each fold.
        horizons: Quartiles of the observed event times of both causes.
        configs: The leading configurations of the search of the paper.
    """

    def __init__(
        self,
        dataset: FraminghamDataset,
        num_folds: int,
        epochs: int,
        draws: int,
        seed: int,
        run: Callable[..., Any] = map,
    ) -> None:
        self.dataset = dataset
        self.epochs = epochs
        self.seed = seed
        self.run = run
        samples = load_samples(dataset)
        self.ids = sorted(samples)
        self.times = np.array([samples[key]["time"] for key in self.ids])
        self.events = np.array([samples[key]["event"] for key in self.ids])
        strata = AUTHOR_CODES[self.events]
        splitter = StratifiedKFold(n_splits=num_folds, shuffle=True, random_state=seed)
        self.folds: list[tuple[np.ndarray, ...]] = []
        for rest, test in splitter.split(strata, strata):
            fitting, held = train_test_split(
                rest, test_size=0.2, stratify=strata[rest], random_state=seed
            )
            selection, stopping = train_test_split(
                held, test_size=0.5, stratify=strata[held], random_state=seed
            )
            self.folds.append((fitting, selection, stopping, test))
        quartiles = np.quantile(self.times[self.events > 0], list(QUANTILES.values()))
        self.horizons = dict(zip(QUANTILES, quartiles))
        sampler = ParameterSampler(SEARCH_GRID, n_iter=SEARCH_SIZE, random_state=seed)
        self.configs: list[Config] = list(sampler)[:draws]

    def select(
        self, candidates: list[list[int]], **task_options: Any
    ) -> tuple[list[int], list[np.ndarray]]:
        """Train the candidate configurations of every fold and keep the best.

        Args:
            candidates: For each fold, the positions in ``configs`` to train.
            **task_options: Arguments of CompetingRisksFramingham.

        Returns:
            For each fold, the candidate with the lowest loss on the
            selection part, and its cumulative incidence for the test
            participants that the task keeps, in the order of the fold.
        """
        samples = load_samples(self.dataset, **task_options)
        task = CompetingRisksFramingham(**task_options)
        days = np.array(list(self.horizons.values()))
        jobs: list[Job] = []
        for fold, draws in zip(self.folds, candidates):
            parts = [
                [samples[self.ids[row]] for row in part if self.ids[row] in samples]
                for part in fold
            ]
            for draw in draws:
                config = self.configs[draw]
                jobs.append((task, parts, config, days, self.epochs, self.seed))
        fits = iter(self.run(fit_and_predict, jobs))
        best, predictions = [], []
        for draws in candidates:
            trained = [next(fits) for _ in draws]
            winner = int(np.argmin([loss for loss, _ in trained]))
            best.append(draws[winner])
            predictions.append(trained[winner][1])
        return best, predictions

    def score(
        self,
        predictions: list[np.ndarray],
        risk: int,
        paper_scoring: bool = False,
        keep: np.ndarray | None = None,
    ) -> np.ndarray:
        """Score one cause on every test fold at the three horizons.

        The censoring distribution is fitted on the participants outside the
        test fold. A score that the labels cannot support is NaN.

        Args:
            predictions: For each fold, the cumulative incidence of the test
                participants that enter the score.
            risk: Cause to score, 1 for CVD and 2 for death.
            paper_scoring: If True, the other cause counts as censoring, as
                in the notebook of the paper. If False, a participant with
                the other cause stays in the score as someone known to be
                free of the scored cause.
            keep: Participants that enter the score. Defaults to all.

        Returns:
            The C-index and the Brier score, [columns, folds].
        """
        keep = np.ones(len(self.ids), dtype=bool) if keep is None else keep
        events = (
            np.where(self.events == risk, risk, 0) if paper_scoring else self.events
        )
        scores = np.full((2, len(QUANTILES), len(self.folds)), np.nan)
        for number, (fold, incidence) in enumerate(zip(self.folds, predictions)):
            train, test = np.concatenate(fold[:3]), fold[3]
            train, test = train[keep[train]], test[keep[test]]
            censoring = CensoringDistribution(self.times[train], events[train])
            for position, horizon in enumerate(self.horizons.values()):
                predicted = incidence[:, position, risk - 1]
                labels = self.times[test], events[test]
                inputs = (*labels, predicted, horizon, risk, censoring)
                with suppress(MetricSupportError):
                    scores[0, position, number] = competing_risk_concordance(*inputs)[0]
                with suppress(MetricSupportError):
                    scores[1, position, number] = competing_risk_brier(*inputs)
        return scores.reshape(len(COLUMNS), -1)


def print_table(title: str, table: Table) -> None:
    """Print one table.

    A row of fold values, [columns, folds], is shown as its mean and
    standard deviation over folds. A row of the paper is the pair of its
    means and standard deviations. A gap is one signed number per column.

    Args:
        title: Heading of the table.
        table: Rows keyed by row label.
    """
    width = max(len(label) for label in table)
    print(f"\n{title}")
    print(" " * width + "".join(f"{name:>15}" for name in COLUMNS))
    for label, row in table.items():
        if np.ndim(row) == 1:
            cells = [f"{value:+.3f}" for value in row]
        else:
            if isinstance(row, np.ndarray):
                row = np.nanmean(row, axis=1), np.nanstd(row, axis=1, ddof=1)
            cells = [f"{mean:.3f} ({spread:.3f})" for mean, spread in zip(*row)]
        print(label.ljust(width) + "".join(f"{cell:>15}" for cell in cells))


def reproduce_tables(
    cv: CrossValidation, competing: list[np.ndarray], single: list[np.ndarray]
) -> dict[str, Table]:
    """Set the reproduced scores next to Tables 2 and 3 of the paper.

    Args:
        cv: The shared folds.
        competing: Test predictions of the model with competing risks labels.
        single: Test predictions of the model with death as censoring.

    Returns:
        The table of both causes for the competing risks model, where the
        paper's death row is the competing row of its Table 3, and the table
        of CVD for the two label definitions.
    """
    paper = {key: (means, PAPER_SD[key]) for key, means in PAPER_MEAN.items()}
    table_2: Table = {}
    for risk, cause in CAUSES.items():
        reproduced = cv.score(competing, risk, paper_scoring=True)
        table_2[f"{cause}, paper"] = paper[cause]
        table_2[f"{cause}, reproduced, paper scoring"] = reproduced
        gap = np.nanmean(reproduced, axis=1) - PAPER_MEAN[cause]
        table_2[f"{cause}, gap to paper"] = gap
        table_2[f"{cause}, reproduced, PyHealth scoring"] = cv.score(competing, risk)
    competing_paper = table_2["CVD, reproduced, paper scoring"]
    competing_pyhealth = table_2["CVD, reproduced, PyHealth scoring"]
    single_paper = cv.score(single, CVD, paper_scoring=True)
    single_pyhealth = cv.score(single, CVD)
    gap = np.nanmean(single_paper, axis=1) - PAPER_MEAN[NONCOMPETING]
    table_3: Table = {
        "competing, paper": paper["CVD"],
        "competing, reproduced, paper scoring": competing_paper,
        "noncompeting, paper": paper[NONCOMPETING],
        "noncompeting, reproduced, paper scoring": single_paper,
        "noncompeting, gap to paper": gap,
        "competing minus noncompeting, paper scoring": competing_paper - single_paper,
        "competing, reproduced, PyHealth scoring": competing_pyhealth,
        "noncompeting, reproduced, PyHealth scoring": single_pyhealth,
        "competing minus noncompeting, PyHealth scoring": (
            competing_pyhealth - single_pyhealth
        ),
    }
    return {
        "Table 2. NeuralFineGray with competing risks labels": table_2,
        "Table 3. CVD with death as a competing risk or as censoring": table_3,
    }


def run_studies(
    root: str,
    cache_dir: str,
    num_folds: int,
    epochs: int,
    draws: int,
    seed: int,
    workers: int = 1,
) -> tuple[dict[str, Table], dict[str, list[Config]]]:
    """Run the reproduction and the two studies on one cohort.

    Args:
        root: Folder that holds ``framingham.csv``.
        cache_dir: Folder for the PyHealth cache.
        num_folds: Number of folds.
        epochs: Maximum number of training epochs.
        draws: Number of configurations that the search tries per fold.
        seed: Seed of the splits, the search, the weights and the batches.
        workers: Number of processes that train models. With 1 the models
            are trained in the calling process.

    Returns:
        The rows of every table keyed by table title and row label, and the
        configuration selected in each fold for the two label definitions.
    """
    dataset = FraminghamDataset(root, cache_dir=cache_dir)
    filled = {"fill_from_later_exams": True}
    with ProcessPoolExecutor(workers, initializer=start_process) as pool:
        run = pool.map if workers > 1 else map
        cv = CrossValidation(dataset, num_folds, epochs, draws, seed, run)
        prevalent = (cv.events == CVD) & (cv.times == 1)
        missing = [
            sum(sum(sample["missing_mask"]) for sample in samples.values())
            for samples in (load_samples(dataset), load_samples(dataset, **filled))
        ]
        print("Censored, CVD, death:", *np.bincount(cv.events, minlength=3))
        print("Participants with CVD at the baseline exam:", prevalent.sum())
        print(f"Covariate values missing at the baseline exam: {missing[0]:g}")
        print(f"Missing values that later exams fill: {missing[0] - missing[1]:g}")
        print("Horizons in days:", *(f"{value:g}" for value in cv.horizons.values()))
        print(f"Random search: {len(cv.configs)} of {SEARCH_SIZE} draws per fold")
        everything = [list(range(len(cv.configs)))] * num_folds
        # Table 2: the paper's search on competing risks labels.
        chosen, competing = cv.select(everything, **filled)
        print("Selected draw per fold, competing risks labels:", *chosen)
        # Table 3: the same search with death treated as censoring.
        chosen_single, single = cv.select(everything, **filled, death_as_censoring=True)
        print("Selected draw per fold, death as censoring:", *chosen_single)
        # Both studies refit the configuration selected for each fold above.
        again = [[draw] for draw in chosen]
        # Study 1: covariates from the baseline exam only, without the later fill.
        first_exam = cv.select(again)[1]
        # Study 2: train without the participants who have CVD at baseline.
        incident = cv.select(again, **filled, include_prevalent=False)[1]
    tables = reproduce_tables(cv, competing, single)
    # Study 2 also scores the Table 2 models on the incident participants alone.
    subset = [rows[~prevalent[fold[3]]] for rows, fold in zip(competing, cv.folds)]
    source: Table = {}
    prevalence: Table = {}
    for risk, cause in CAUSES.items():
        later = cv.score(competing, risk)
        first = cv.score(first_exam, risk)
        source[f"fill_from_later_exams=True, {cause}"] = later
        source[f"fill_from_later_exams=False, {cause}"] = first
        source[f"False minus True, {cause}"] = first - later
        scores = [cv.score(rows, risk, keep=~prevalent) for rows in (subset, incident)]
        prevalence[f"include_prevalent=True, all test participants, {cause}"] = later
        prevalence[f"include_prevalent=True, incident only, {cause}"] = scores[0]
        prevalence[f"include_prevalent=False, incident only, {cause}"] = scores[1]
        prevalence[f"False minus True, incident only, {cause}"] = scores[1] - scores[0]
    tables["Study 1. Missing baseline covariates filled from later exams"] = source
    tables["Study 2. Participants with CVD at the baseline exam"] = prevalence
    for title, table in tables.items():
        print_table(title, table)
    selected = {"competing risks labels": chosen, "death as censoring": chosen_single}
    return tables, {
        label: [cv.configs[draw] for draw in picks] for label, picks in selected.items()
    }


def main() -> None:
    """Read the command line and run on real or simulated data."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", help="folder with framingham.csv, else simulated")
    parser.add_argument("--folds", type=int, default=5, help="number of folds")
    parser.add_argument("--epochs", type=int, default=100, help="maximum epochs")
    parser.add_argument("--draws", type=int, default=3, help="configurations per fold")
    parser.add_argument("--seed", type=int, default=0, help="random seed")
    parser.add_argument("--workers", type=int, default=1, help="training processes")
    options = parser.parse_args()
    start_process()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        if options.root is None:
            simulate_cohort(Path(scratch), options.seed)
            print("No --root given. Running on a simulated cohort.")
            print("Its scores are not comparable with the rows of the paper.")
        run_studies(
            root=options.root or scratch,
            cache_dir=str(Path(scratch) / "cache"),
            num_folds=options.folds,
            epochs=options.epochs,
            draws=options.draws,
            seed=options.seed,
            workers=options.workers,
        )


if __name__ == "__main__":
    main()
