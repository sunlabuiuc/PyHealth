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
separate ``--out`` for each. The default methods are 1200 models per dataset.

``--demo`` needs no data: it writes a synthetic FLC or SUPPORT2 file to a
temporary directory and runs the whole pipeline on it (preparation, dataset
class, task, preprocessing, model training and evaluation), also for ``alpha``
and ``ablation``. For example::

    python examples/flc_survival_drocox.py run --demo --dataset flc \
        --repeats 0 --iterations 20 --out demo.csv
    python examples/flc_survival_drocox.py summarize demo.csv

``report`` retrains the selected settings of one or more result files and
prints every metric of the paper in the layout of its tables. ``alpha`` trains
one method for every ``alpha`` with a fixed learning rate and can plot the
accuracy and fairness tradeoff (the paper's Figure 1; needs matplotlib)::

    python examples/flc_survival_drocox.py report flc_results.csv \
        --root data/flc --out flc_metrics.csv
    python examples/flc_survival_drocox.py alpha --dataset flc \
        --root data/flc --out flc_alpha.csv --figure flc_alpha.png

Group and intersectional fairness use the pseudo-count of the released code
(``--smoothing 1``). Weibull models report c-index, AUC, integrated Brier
score and concordance imparity only.

Shrinkage ablation: does DRO-COX look fairer only because its risk scores are
smaller? ``ablation`` removes the DRO objective and compares DRO-COX with two
controls: Cox with a ridge penalty (``cox_l2``), and the unpenalized Cox model
with its scores multiplied down to the spread of DRO-COX (``cox_scaled``).
Both families get the same learning rate, selection rule and splits. Every
fairness measure is also computed on risk scores standardized with the training
mean and standard deviation (``std_`` columns)::

    python examples/flc_survival_drocox.py ablation --dataset flc \
        --root data/flc --test-split resampled --out flc_shrinkage.csv
    python examples/flc_survival_drocox.py ablation-summary flc_shrinkage.csv

``resampled`` draws a new test set for each of 20 repeats, so that paired tests
reflect which patients are held out; the test sets overlap, which makes the
p-values optimistic. ``ablation`` prints them without correction for multiple
comparisons.

Shrinkage results (linear models, lr 0.01, 20 resampled test sets, real
data). Mean test values at ``alpha`` = 0.3, DRO-COX / scaled Cox:

===============  =============  =============  ===========
data, attribute  c-index        F_I            CI (%)
===============  =============  =============  ===========
FLC, age         0.795 / 0.794  0.088 / 0.089  0.85 / 0.81
FLC, gender      0.795 / 0.794  0.088 / 0.089  1.38 / 1.46
SUPPORT, age     0.540 / 0.595  0.010 / 0.010  1.20 / 1.89
SUPPORT, gender  0.540 / 0.595  0.010 / 0.010  0.52 / 0.96
SUPPORT, race    0.540 / 0.595  0.010 / 0.010  1.10 / 1.05
===============  =============  =============  ===========

Scaling plain Cox reproduces DRO-COX's individual fairness at this ``alpha``
without changing its ranking. With each family tuned by the paper's rule,
DRO-COX had significantly lower concordance imparity than ridge Cox (Holm
corrected over the resampled test sets) only for SUPPORT age, at a c-index
cost of 0.02. On the rebuilt authors' test set it was lower for all three
SUPPORT attributes and higher for FLC gender.

Feature configurations: do the results depend on what the model is given?
``features`` trains linear Cox and DRO-COX on several task configurations,
using the same patients in every split, and tunes DRO-COX within each::

    python examples/flc_survival_drocox.py features --dataset support2 \
        --root data/support2 --out support_features.csv
    python examples/flc_survival_drocox.py features-summary support_features.csv

``paper`` is the paper's feature set. ``no_demographics`` removes age and sex
(and race on SUPPORT2) from the model input; group-median imputation still uses
those groups. ``continuous_age`` (SUPPORT2) gives age in years where the
authors' code uses an indicator of age over 65.

Feature results (lr 0.01, 20 resampled test sets, real data), mean c-index and
CI (%) for each configuration; ``*`` marks a Holm corrected p below 0.05
against ``paper``:

=======================  =================  =================  =================
data, attribute          paper              no_demographics    continuous_age
=======================  =================  =================  =================
FLC age, Cox             0.794 / 0.81       0.673* / 0.92      not run
FLC age, DRO             0.791 / 0.77       0.669* / 0.98      not run
FLC gender, Cox          0.794 / 1.46       0.673* / 1.25      not run
FLC gender, DRO          0.786 / 1.40       0.671* / 1.34      not run
SUPPORT age, Cox         0.595 / 1.89       0.587* / 2.02*     0.599* / 1.55*
SUPPORT age, DRO         0.574 / 0.71       0.564* / 0.74      0.575 / 0.61
SUPPORT gender, Cox      0.595 / 0.96       0.587* / 1.00      0.599* / 1.00
SUPPORT gender, DRO      0.569 / 0.65       0.560* / 0.65      0.576* / 0.77
SUPPORT race, Cox        0.595 / 1.05       0.587* / 1.19      0.599* / 0.98
SUPPORT race, DRO        0.572 / 0.76       0.565* / 0.79      0.577* / 0.84
=======================  =================  =================  =================

* Without demographic inputs the c-index fell significantly in every row, by
  about 0.12 on FLC and about 0.01 on SUPPORT, and the integrated Brier score
  was worse in every row (significantly in all but FLC gender, DRO-COX).
* Removing them did not make rankings fairer: concordance imparity changed
  significantly in only one of ten rows, and it rose (SUPPORT age, Cox). Group
  fairness F_G, the gap in predicted risk between groups, did fall
  significantly for age on both datasets, so the two measures disagree.
* Continuous age on SUPPORT raised the Cox c-index by 0.004 and lowered its age
  imparity from 1.89% to 1.55%. For DRO-COX it raised the c-index when tuned on
  gender or race, with no significant change in imparity.
* These p-values are optimistic because the test sets overlap.

Reproduction results (real data, 10 repeats, rebuilt authors' test set),
c-index / CI (%), ours and the paper's:

==================  ===============  ===============  ===============  ===============
data, attribute     Cox, ours        Cox, paper       DRO-COX, ours    DRO-COX, paper
==================  ===============  ===============  ===============  ===============
FLC age             0.803 / 0.56     0.803 / 0.54     0.796 / 0.48     0.796 / 0.05
FLC gender          0.803 / 0.85     0.803 / 0.86     0.799 / 0.84     0.760 / 0.30
SUPPORT age         0.602 / 2.23     0.603 / 2.22     0.571 / 2.00     0.572 / 1.83
SUPPORT gender      0.602 / 1.44     0.603 / 1.43     0.568 / 0.38     0.573 / 0.43
SUPPORT race        0.602 / 1.41     0.603 / 1.42     0.573 / 0.48     0.574 / 0.46
==================  ===============  ===============  ===============  ===============

Counting a result as reproduced when the c-index is within 0.01 and CI within
0.25 points: 10 of 10 Cox and DeepSurv rows, 5 of 10 linear and 1 of 10 deep
DRO rows. On a different (random) test set only 1, 0 and 0 rows, so the
paper's numbers depend strongly on the held-out patients.

Loss and ``alpha``: DRO-COX and DRO-COX (SPLIT) did not differ significantly
(linear models, 20 test sets). Smaller ``alpha`` lowered individual fairness
F_I on both datasets, partly because risk scores shrink. On FLC it also lowered
accuracy at the smallest values and age imparity, while gender imparity rose;
SUPPORT showed no consistent trend in imparity.

Weibull extension (linear models, shape per patient): over 20 test sets,
DRO-Weibull and DRO-COX did not differ significantly in c-index or CI. Its
survival curves were worse calibrated in the 10-repeat evaluation: integrated
Brier score 0.165 to 0.274 against 0.115 to 0.125 on FLC, and 0.239 to 0.243
against 0.217 to 0.219 on SUPPORT, over both test sets and all attributes.

The table printed by ``summarize`` compares loss (average, DRO, split DRO) and
likelihood (Cox, Weibull) by architecture.
"""

import argparse
import csv
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.stats import wilcoxon
from sklearn.model_selection import train_test_split

import pyhealth.datasets
from pyhealth.datasets import (
    FLCDataset,
    SampleDataset,
    Support2Dataset,
    prepare_flc_csv,
    prepare_support2_csv,
)
from pyhealth.metrics.survival import (
    concordance_imparity,
    concordance_index,
    cox_evaluation_fn,
    group_fairness,
    individual_fairness,
    integrated_ipcw_brier_score,
    intersectional_fairness,
    mean_cumulative_dynamic_auc,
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
TEXT_COLUMNS = ("dataset", "test_split", "method", "config")
# Task arguments of each configuration compared by the ``features`` command.
FEATURE_CONFIGS = {
    "flc": {
        "paper": {},
        "no_demographics": {"exclude_features": ("age", "sex")},
    },
    "support2": {
        "paper": {},
        "no_demographics": {"exclude_features": ("age", "sex", "race")},
        "continuous_age": {"binarize_age": False},
    },
}


def family(method: str) -> str:
    """Likelihood of a method: ``cox``, ``weibull`` or ``weibull_aft``.

    Args:
        method: Key of ``METHODS``.

    Returns:
        The likelihood name.

    Example:
        >>> family("dro_weibull")
        'weibull'
    """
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

    Args:
        samples: Samples by patient ID.
        repeat: Changes only the validation set.
        seed: Random seed of the authors' split.

    Returns:
        ``{"train": ids, "val": ids, "test": ids}``.

    Example:
        >>> split = released_split_ids(flc_samples, repeat=0)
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
    """Preprocess the chosen patients into one full model batch.

    Args:
        samples: Samples by patient ID.
        ids: Patients to include, in order.
        stats: Preprocessing statistics.

    Returns:
        Batch with ``patient_id``, ``features``, ``duration`` and ``event``.

    Example:
        >>> batch = make_batch(samples, split["train"], stats)
    """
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

    Args:
        model: Trained model.
        batch: Labeled batch.
        samples: Samples by patient ID.
        prefix: Prefix of the result names.

    Returns:
        ``{prefix_metric: value}``.

    Example:
        >>> scores = score(model, batch, samples, "val")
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


def train_model(
    dataset: SampleDataset,
    samples: Mapping,
    split: Mapping,
    method: str,
    alpha: float | None,
    lr: float,
    seed: int,
    iterations: int = 500,
) -> tuple:
    """Train one model on ``split['train']``.

    Statistics are fitted on the training patients. For the split methods the
    scaler is fitted on D1 only, as in the authors' code.

    Returns:
        The model, the preprocessing statistics and the training batch.

    Args:
        dataset: Sample dataset that defines the model inputs.
        samples: Samples by patient ID.
        split: Patient IDs of each part.
        method: Key of ``METHODS``.
        alpha: DRO level, or None for an average loss.
        lr: Adam learning rate.
        seed: Seed of the initial weights and the D1 split.
        iterations: Full-batch training steps.

    Example:
        >>> model, stats, train = train_model(
        ...     dataset, samples, split, "dro_cox", 0.3, 0.01, seed=7, iterations=2
        ... )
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
    return model, stats, train


def train_and_score(
    dataset: SampleDataset,
    samples: Mapping,
    split: Mapping,
    method: str,
    alpha: float | None,
    lr: float,
    seed: int,
    iterations: int = 500,
) -> dict:
    """Train one model and compute the validation and test tuning scores.

    Args:
        dataset: Sample dataset that defines the model inputs.
        samples: Samples by patient ID.
        split: Patient IDs of each part.
        method: Key of ``METHODS``.
        alpha: DRO level, or None for an average loss.
        lr: Adam learning rate.
        seed: Seed of the initial weights and the D1 split.
        iterations: Full-batch training steps.

    Returns:
        ``val_`` and ``test_`` scores.

    Example:
        >>> row = train_and_score(
        ...     dataset, samples, split, "cox", None, 0.01, seed=7, iterations=2
        ... )
    """
    model, stats, _ = train_model(
        dataset, samples, split, method, alpha, lr, seed, iterations
    )
    row = {}
    for part in ("val", "test"):
        row.update(score(model, make_batch(samples, split[part], stats), samples, part))
    return row


def evaluate(
    model: torch.nn.Module,
    train: dict,
    test: dict,
    samples: Mapping,
    smoothing: float = 1.0,
) -> dict:
    """Every metric of the paper on one test batch.

    Weibull models get NaN for the metrics defined only for Cox hazard ratios.

    Args:
        model: Trained model.
        train: Training batch.
        test: Test batch.
        samples: Samples by patient ID.
        smoothing: Pseudo-count of the group fairness measures.

    Returns:
        ``{metric: value}``.

    Example:
        >>> metrics = evaluate(model, train, batch, samples)
    """
    with torch.no_grad():
        train_risk = model(features=train["features"])["logit"].reshape(-1).numpy()
        risk = model(features=test["features"])["logit"].reshape(-1).numpy()
    train_time = train["duration"].reshape(-1).numpy()
    train_event = train["event"].reshape(-1).numpy()
    time = test["duration"].reshape(-1).numpy()
    event = test["event"].reshape(-1).numpy()
    first = samples[test["patient_id"][0]]
    groups = {
        name.removesuffix("_group"): [samples[i][name] for i in test["patient_id"]]
        for name in sorted(k for k in first if k.endswith("_group"))
    }
    if isinstance(model, DROCox):
        return cox_evaluation_fn(
            train_time,
            train_event,
            train_risk,
            time,
            event,
            risk,
            test["features"].numpy(),
            groups,
            smoothing=smoothing,
        )
    # The same time points as cox_evaluation_fn, with the model's own curves.
    start = max(train_time.min(), time.min(), model.min_duration)
    grid = np.linspace(start, time.max(), 50, endpoint=False)
    with torch.no_grad():
        curves = model.survival(test["features"], torch.tensor(grid)).numpy()
    horizons = np.percentile(time, np.linspace(5, 81, 15))
    out = dict.fromkeys(("lpl", "f_individual", "f_intersectional"), float("nan"))
    out["c_index"] = concordance_index(time, event, risk)
    out["auc"] = mean_cumulative_dynamic_auc(time, event, risk, horizons)
    out["ibs"] = integrated_ipcw_brier_score(
        time, event, curves, grid, train_time, train_event
    )
    for name, labels in groups.items():
        out[f"ci_{name}"] = concordance_imparity(time, event, risk, labels)
        out[f"f_group_{name}"] = out[f"f_average_{name}"] = float("nan")
    return out


def read_rows(paths: Sequence[str | Path]) -> list[dict]:
    """Read result files, converting numeric fields.

    Args:
        paths: CSV files to read.

    Returns:
        One dictionary per row.

    Example:
        >>> rows = read_rows(["grid.csv"])
    """
    rows = []
    for path in paths:
        with open(path, newline="") as stream:
            for raw in csv.DictReader(stream):
                row = {
                    k: v if k in TEXT_COLUMNS else float(v or "nan")
                    for k, v in raw.items()
                }
                row["repeat"] = int(row["repeat"])
                rows.append(row)
    return rows


def select(rows: Sequence[dict], group: str, tolerance: float = 0.05) -> list[dict]:
    """Apply the paper's selection rule to the rows of one dataset.

    Only validation scores are used. Returns one row per repeat and method,
    with ``fallback`` true when no setting met the c-index threshold.

    Args:
        rows: Tuning results of one dataset.
        group: Sensitive attribute, such as ``"age"``.
        tolerance: Allowed relative loss of validation c-index.

    Returns:
        The chosen rows.

    Example:
        >>> chosen = select(rows, "age")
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
    """Test-set mean (std) of the selected settings, one table per attribute.

    Args:
        rows: Tuning results of one dataset.
        tolerance: Allowed relative loss of validation c-index.

    Returns:
        The printable tables.

    Example:
        >>> print(summarize(rows))
    """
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


def append_row(path: Path, row: Mapping) -> None:
    """Append one result, keeping the column order of an existing file.

    Models build their results in different orders, so values are placed by
    column name. A row with other columns than the file is rejected.

    Args:
        path: CSV file, created if needed.
        row: ``{column: value}``.

    Example:
        >>> append_row(Path("one.csv"), {"repeat": 0, "c_index": 0.7})
    """
    new = not path.exists() or path.stat().st_size == 0
    fields = list(row)
    if not new:
        with path.open(newline="") as stream:
            fields = next(csv.reader(stream))
        if set(fields) != set(row):
            raise ValueError(f"{path} has different columns; use a new output file")
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        if new:
            writer.writeheader()
        writer.writerow(row)


def model_key(row: Mapping) -> tuple:
    """Identify a trained setting by repeat, method, alpha and learning rate.

    Args:
        row: Result row holding the columns in ``KEY``.

    Returns:
        Their values as strings.

    Example:
        >>> model_key({"repeat": 0, "method": "cox", "alpha": "nan", "lr": 0.01})
        ('0', 'cox', 'nan', '0.01')
    """
    return tuple(str(row[k]) for k in KEY)


def metrics_table(rows: Sequence[dict], group: str) -> str:
    """Mean (std) over repeats of every metric, one line per method.

    Args:
        rows: Metric rows of the selected settings.
        group: Sensitive attribute.

    Returns:
        The printable table.

    Example:
        >>> print(metrics_table(metric_rows, "age"))
    """
    columns = (
        ("c-index", "c_index", 1),
        ("AUC", "auc", 1),
        ("LPL", "lpl", 1),
        ("IBS", "ibs", 1),
        ("F_I", "f_individual", 1),
        ("F_G", f"f_group_{group}", 1),
        ("F_cap", "f_intersectional", 1),
        ("F_A", f"f_average_{group}", 1),
        ("CI(%)", f"ci_{group}", 100),
    )
    lines = [
        f"\nSensitive attribute: {group}",
        f"{'method':20s}" + "".join(f"{title:>17s}" for title, _, _ in columns),
    ]
    for name in METHODS:
        picked = [r for r in rows if r["method"] == name]
        if not picked:
            continue
        cells = []
        for _, key, factor in columns:
            values = factor * np.array([r[key] for r in picked])
            cells.append(
                f"{values.mean():.4f} ({values.std():.4f})"
                if np.isfinite(values).all()
                else "-"
            )
        lines.append(f"{name:20s}" + "".join(f"{c:>17s}" for c in cells))
    return "\n".join(lines)


def write_demo_cohort(name: str, folder: Path, n: int = 600) -> None:
    """Write a synthetic source file and prepare it like the real data.

    The values are random, with follow-up depending on age and one laboratory
    value, so that models have something to learn. A few laboratory values are
    left blank to exercise imputation. Results say nothing about real patients.

    Args:
        name: ``"flc"`` or ``"support2"``.
        folder: Output directory for the prepared CSV.
        n: Number of synthetic patients.

    Example:
        >>> write_demo_cohort("flc", Path("."), n=5)
    """
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        age, lab = float(rng.uniform(50, 90)), float(rng.lognormal(0.0, 0.4))
        risk = 0.06 * (age - 70) + 0.8 * (lab - 1)
        days = int(rng.exponential(1000 * np.exp(-risk))) + 1
        died = rng.random() < 0.7
        blank = "" if i % 15 == 0 else f"{lab:.3f}"
        if name == "flc":
            row = {
                "age": f"{age:.0f}",
                "sex": str(rng.choice(["F", "M"])),
                "sample.yr": "1997",
                "kappa": f"{lab * 1.3:.3f}",
                "lambda": f"{rng.lognormal(0.5, 0.3):.3f}",
                "flc.grp": str(rng.integers(1, 11)),
                "creatinine": blank,
                "mgus": "no",
                "futime": str(days),
                "death": "dead" if died else "alive",
                "chapter": "",
            }
        else:
            row = {
                "age": f"{age:.2f}",
                "sex": str(rng.choice(["female", "male"])),
                "race": str(rng.choice(["white", "black", "asian"])),
                "num.co": str(rng.integers(0, 5)),
                "diabetes": str(rng.integers(0, 2)),
                "dementia": str(rng.integers(0, 2)),
                "ca": str(rng.choice(["no", "yes", "metastatic"])),
                "meanbp": f"{rng.normal(85, 15):.0f}",
                "hrt": f"{rng.normal(90, 15):.0f}",
                "resp": f"{rng.normal(22, 5):.0f}",
                "temp": f"{rng.normal(37, 0.8):.1f}",
                "wblc": f"{rng.lognormal(2.3, 0.3):.1f}",
                "sod": f"{rng.normal(138, 5):.0f}",
                "crea": blank,
                "d.time": str(days),
                "death": str(int(died)),
            }
        rows.append(row)
    if name == "support2":
        config = Path(pyhealth.datasets.__file__).parent / "configs/support2.yaml"
        tables = yaml.safe_load(config.read_text())["tables"]
        columns = tables["support2"]["attributes"]
        rows = [
            {"sno": str(i + 1), **{c: row.get(c, "") for c in columns}}
            for i, row in enumerate(rows)
        ]
    source = folder / "source.csv"
    with source.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    prepare = prepare_flc_csv if name == "flc" else prepare_support2_csv
    prepare(source, folder)


def cohort_name(args: argparse.Namespace) -> str:
    """Value of the ``dataset`` column, marking synthetic runs.

    Args:
        args: Parsed arguments with ``dataset`` and ``demo``.

    Returns:
        The dataset name.

    Example:
        >>> cohort_name(argparse.Namespace(dataset="flc", demo=True))
        'demo_flc'
    """
    return f"demo_{args.dataset}" if args.demo else args.dataset


def load_variants(args: argparse.Namespace, variants: Mapping) -> dict:
    """Build one sample dataset per task configuration.

    With ``--demo``, synthetic files go through the same preparation, dataset
    and task code as real data, inside a temporary directory.

    Args:
        args: Parsed arguments with ``dataset``, ``demo`` and ``root``.
        variants: ``{name: keyword arguments of the task}``.

    Returns:
        ``{name: (sample dataset, {patient_id: sample})}``.

    Example:
        >>> variants = load_variants(args, {"paper": {}})
    """
    options = {}
    root = args.root
    if args.demo:
        if getattr(args, "test_split", "random") == "released":
            raise SystemExit("--demo has no released split")
        # Kept on args so the files live as long as the command.
        args.demo_folder = tempfile.TemporaryDirectory()
        root = Path(args.demo_folder.name)
        write_demo_cohort(args.dataset, root)
        options = {"cache_dir": root / "cache", "num_workers": 1}
    elif root is None:
        raise SystemExit("give --root, or --demo for synthetic data")
    if args.dataset == "flc":
        base = FLCDataset(str(root), **options)
        task_class = SurvivalFairnessFLC
    else:
        base = Support2Dataset(str(root), tables=["support2"], **options)
        task_class = SurvivalFairnessSupport2
    workers = {"num_workers": 1} if args.demo else {}
    out = {}
    for name, task_options in variants.items():
        dataset = base.set_task(task_class(**task_options), **workers)
        out[name] = dataset, {str(s["patient_id"]): s for s in dataset}
    return out


def load_cohort(args: argparse.Namespace) -> tuple:
    """Return the sample dataset and ``{patient_id: sample}`` of the paper's task.

    Args:
        args: Parsed arguments with ``dataset``, ``demo`` and ``root``.

    Returns:
        The sample dataset and ``{patient_id: sample}``.

    Example:
        >>> dataset, samples = load_cohort(args)
    """
    return load_variants(args, {"paper": {}})["paper"]


def make_split(args: argparse.Namespace, samples: Mapping, repeat: int) -> dict:
    """Patient IDs of the training, validation and test sets of one repeat.

    Args:
        args: Parsed arguments with ``test_split`` and ``seed``.
        samples: Samples by patient ID.
        repeat: Repeat number.

    Returns:
        ``{"train": ids, "val": ids, "test": ids}``.

    Example:
        >>> split = make_split(args, flc_samples, 0)
    """
    if args.test_split == "released":
        return released_split_ids(samples, repeat, args.seed)
    ids = sorted(samples)
    events = [float(samples[i]["event"][0]) for i in ids]
    return survival_split_ids(ids, events, repeat, seed=args.seed)


def run(args: argparse.Namespace) -> None:
    """Train the tuning grid, appending one row per model to ``args.out``.

    Args:
        args: Parsed arguments of the ``run`` command.

    Example:
        >>> main(["run", "--demo", "--repeats", "0", "--iterations", "2",
        ...       "--out", "grid.csv"])
    """
    torch.set_num_threads(args.threads)
    dataset, samples = load_cohort(args)
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {model_key(r) for r in read_rows([out])}
    for repeat in args.repeats:
        split = make_split(args, samples, repeat)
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
                        "dataset": cohort_name(args),
                        "test_split": args.test_split,
                        "repeat": repeat,
                        "method": method,
                        "alpha": stored,
                        "lr": float(lr),
                        **scores,
                    }
                    append_row(out, row)
                    print(
                        f"repeat {repeat} {method} alpha={alpha} lr={lr} "
                        f"val c-index {scores['val_c_index']:.4f}",
                        flush=True,
                    )


def full_metrics(
    args: argparse.Namespace,
    dataset: SampleDataset,
    samples: Mapping,
    setting: Mapping,
) -> dict:
    """Retrain one setting and compute its test metrics.

    Args:
        args: Parsed arguments of the command.
        dataset: Sample dataset.
        samples: Samples by patient ID.
        setting: ``repeat``, ``method``, ``alpha`` and ``lr``.

    Returns:
        ``{metric: value}``.

    Example:
        >>> metrics = full_metrics(args, dataset, samples, setting)
    """
    split = make_split(args, samples, setting["repeat"])
    alpha = setting["alpha"] if np.isfinite(setting["alpha"]) else None
    model, stats, train = train_model(
        dataset,
        samples,
        split,
        setting["method"],
        alpha,
        setting["lr"],
        args.seed + setting["repeat"],
        args.iterations,
    )
    test = make_batch(samples, split["test"], stats)
    return evaluate(model, train, test, samples, args.smoothing)


def report(args: argparse.Namespace) -> None:
    """Compute all metrics for the settings selected from tuning results.

    Args:
        args: Parsed arguments of the ``report`` command.

    Example:
        >>> main(["report", "grid.csv", "--iterations", "2", "--out", "metrics.csv"])
    """
    torch.set_num_threads(args.threads)
    rows = read_rows(args.results)
    # Result files without the column predate --test-split and are random.
    kinds = {(r["dataset"], r.get("test_split") or "random") for r in rows}
    if len(kinds) != 1:
        raise SystemExit("report one dataset and test split at a time")
    args.dataset, args.test_split = kinds.pop()
    args.demo = args.dataset.startswith("demo_")
    args.dataset = args.dataset.removeprefix("demo_")
    dataset, samples = load_cohort(args)
    groups = sorted(k[len("val_ci_") :] for k in rows[0] if k.startswith("val_ci_"))
    chosen = {g: select(rows, g, args.tolerance) for g in groups}
    out = Path(args.out)
    done = {}
    if out.exists():
        done = {model_key(r): r for r in read_rows([out])}
    for setting in (r for g in groups for r in chosen[g]):
        key = model_key(setting)
        if key in done:
            continue
        scores = full_metrics(args, dataset, samples, setting)
        if not np.isclose(scores["c_index"], setting["test_c_index"], atol=1e-4):
            raise SystemExit(
                f"retraining {key} gave c-index {scores['c_index']:.4f}, the "
                f"results file has {setting['test_c_index']:.4f}; use the same "
                "data, --seed and --iterations as in run"
            )
        row = {
            "dataset": cohort_name(args),
            "test_split": args.test_split,
            **{k: setting[k] for k in KEY},
            **scores,
        }
        append_row(out, row)
        done[key] = row
        print(f"evaluated {' '.join(key)}", flush=True)
    for group in groups:
        print(metrics_table([done[model_key(r)] for r in chosen[group]], group))


def plot_alpha(rows: Sequence[dict], group: str, path: str | Path) -> None:
    """Plot every metric against alpha, one line per method.

    Args:
        rows: Metric rows of several ``alpha`` values.
        group: Sensitive attribute.
        path: Image file to write.

    Example:
        >>> plot_alpha(metric_rows, "age", "alpha.png")  # needs matplotlib
    """
    try:
        from matplotlib.figure import Figure
    except ImportError as error:
        raise SystemExit("--figure needs matplotlib") from error
    panels = (
        ("c-index (higher is better)", "c_index", 1),
        ("CI % (lower is better)", f"ci_{group}", 100),
        ("F_G", f"f_group_{group}", 1),
        ("F_I", "f_individual", 1),
        ("F_intersectional", "f_intersectional", 1),
        ("F_A", f"f_average_{group}", 1),
    )
    figure = Figure(figsize=(11, 6), layout="constrained")
    axes = figure.subplots(2, 3).ravel()
    methods = [m for m in METHODS if any(r["method"] == m for r in rows)]
    for axis, (title, key, factor) in zip(axes, panels):
        for name in methods:
            here = [r for r in rows if r["method"] == name]
            alphas = sorted({r["alpha"] for r in here})
            values = [
                factor * np.array([r[key] for r in here if r["alpha"] == a])
                for a in alphas
            ]
            if all(np.isfinite(v).all() for v in values):
                axis.errorbar(
                    alphas,
                    [v.mean() for v in values],
                    yerr=[v.std() for v in values],
                    marker="o",
                    capsize=3,
                    label=name,
                )
        axis.set_title(title)
        axis.set_xlabel("alpha")
    axes[0].legend()
    figure.suptitle(f"Effect of alpha ({group}); bars are std over repeats")
    figure.savefig(path, dpi=150)


def alpha_sweep(args: argparse.Namespace) -> None:
    """Evaluate each alpha at one learning rate and show the tradeoff.

    Args:
        args: Parsed arguments of the ``alpha`` command.

    Example:
        >>> main(["alpha", "--demo", "--repeats", "0", "--iterations", "2",
        ...       "--out", "a.csv"])
    """
    torch.set_num_threads(args.threads)
    dataset, samples = load_cohort(args)
    name = cohort_name(args)
    out = Path(args.out)
    done = {}
    if out.exists():
        done = {model_key(r): r for r in read_rows([out])}
    wanted = []
    for method in args.methods:
        if not METHODS[method][0]:
            raise SystemExit(f"{method} has no alpha")
        for alpha in args.alphas:
            for repeat in args.repeats:
                setting = {
                    "repeat": repeat,
                    "method": method,
                    "alpha": float(alpha),
                    "lr": float(args.lr),
                }
                key = model_key(setting)
                wanted.append(key)
                if key in done:
                    continue
                scores = full_metrics(args, dataset, samples, setting)
                row = {
                    "dataset": name,
                    "test_split": args.test_split,
                    **setting,
                    **scores,
                }
                append_row(out, row)
                done[key] = row
                print(f"evaluated {' '.join(key)}", flush=True)
    rows = [done[k] for k in wanted]
    groups = sorted(k[len("ci_") :] for k in rows[0] if k.startswith("ci_"))
    group = args.group or groups[0]
    if group not in groups:
        raise SystemExit(f"--group must be one of {', '.join(groups)}")
    for method in args.methods:
        for alpha in args.alphas:
            here = [r for r in rows if r["method"] == method and r["alpha"] == alpha]
            print(
                f"{method} alpha={alpha:g}: "
                f"c-index {np.mean([r['c_index'] for r in here]):.4f}, "
                f"CI {100 * np.mean([r[f'ci_{group}'] for r in here]):.3f}%"
            )
    if args.figure:
        plot_alpha(rows, group, args.figure)


L2_STRENGTHS = tuple(float(f"{10 ** (k / 4):.6g}") for k in range(-16, 13))
ABLATION_KEY = ("repeat", "method", "alpha", "l2")


def shrinkage_scores(
    model: torch.nn.Module,
    batches: Mapping,
    samples: Mapping,
    factor: float = 1.0,
) -> dict:
    """Validation and test scores of a Cox model for the shrinkage ablation.

    Args:
        model: Trained :class:`DROCox`.
        batches: ``{"train": ..., "val": ..., "test": ...}``.
        samples: Samples by patient ID.
        factor: Multiplies every risk score, to shrink a model after training.

    Returns:
        ``risk_sd`` (training standard deviation of the scores), validation
        c-index and concordance imparity, all test metrics, and the fairness
        measures of the standardized test scores.

    Example:
        >>> scores = shrinkage_scores(model, batches, samples)
    """
    with torch.no_grad():
        risk = {
            part: factor * model(features=b["features"])["logit"].reshape(-1).numpy()
            for part, b in batches.items()
        }
    test = batches["test"]
    ids = test["patient_id"]
    names = sorted(k for k in samples[ids[0]] if k.endswith("_group"))
    groups = {n.removesuffix("_group"): [samples[i][n] for i in ids] for n in names}
    time = {p: b["duration"].reshape(-1).numpy() for p, b in batches.items()}
    event = {p: b["event"].reshape(-1).numpy() for p, b in batches.items()}
    center, spread = float(risk["train"].mean()), float(risk["train"].std())
    out = {"risk_sd": spread}
    out["val_c_index"] = concordance_index(time["val"], event["val"], risk["val"])
    for name in names:
        out[f"val_ci_{name.removesuffix('_group')}"] = concordance_imparity(
            time["val"],
            event["val"],
            risk["val"],
            [samples[i][name] for i in batches["val"]["patient_id"]],
        )
    features = test["features"].numpy()
    full = cox_evaluation_fn(
        time["train"],
        event["train"],
        risk["train"],
        time["test"],
        event["test"],
        risk["test"],
        features,
        groups,
        smoothing=1.0,
    )
    out.update(full)
    standard = (risk["test"] - center) / (spread if spread > 0 else 1.0)
    length = np.linalg.norm(features, axis=1, keepdims=True)
    unit = features / np.where(length > 0, length, 1.0)
    out["std_f_individual"] = individual_fairness(standard, unit)
    out["std_f_intersectional"] = intersectional_fairness(
        standard, list(groups.values()), smoothing=1.0
    )
    for name, labels in groups.items():
        out[f"std_f_group_{name}"] = group_fairness(standard, labels, smoothing=1.0)
    return out


def ablation_repeat(
    args: argparse.Namespace,
    dataset: SampleDataset,
    samples: Mapping,
    repeat: int,
) -> list[dict]:
    """Train and score every model of one repeat.

    Args:
        args: Parsed arguments of the ``ablation`` command.
        dataset: Sample dataset.
        samples: Samples by patient ID.
        repeat: Repeat number.

    Returns:
        One row per model.

    Example:
        >>> rows = ablation_repeat(args, dataset, samples, 0)
    """
    seed = args.seed + repeat
    if args.test_split == "resampled":
        ids = sorted(samples)
        events = [float(samples[i]["event"][0]) for i in ids]
        split = survival_split_ids(ids, events, 0, seed=seed)
    else:
        split = make_split(args, samples, repeat)
    stats = fit_survival_preprocessing(samples.values(), split["train"])
    batches = {p: make_batch(samples, split[p], stats) for p in split}

    def fit(alpha: float | None, l2: float) -> DROCox:
        """Train one model of this repeat.

        Args:
            alpha: DRO level, or None for Cox.
            l2: Ridge penalty, used when ``alpha`` is None.

        Returns:
            The trained model.

        Example:
            >>> plain = fit(None, 0.0)  # inside ablation_repeat
        """
        torch.manual_seed(seed)
        model = DROCox(
            dataset, alpha=alpha, hidden_dim=args.hidden, l2=0.0 if alpha else l2
        )
        fit_dro_cox(model, batches["train"], lr=args.lr, iterations=args.iterations)
        return model

    rows = []

    def add(method: str, alpha: float | None, l2: float | None, scores: dict) -> None:
        """Record the scores of one model.

        Args:
            method: Name stored in the row.
            alpha: DRO level, or None.
            l2: Ridge penalty, or None.
            scores: Result of ``shrinkage_scores``.

        Example:
            >>> add("cox", None, 0.0, base)  # inside ablation_repeat
        """
        rows.append(
            {
                "dataset": cohort_name(args),
                "test_split": args.test_split,
                "hidden": args.hidden or 0,
                "lr": args.lr,
                "repeat": repeat,
                "method": method,
                "alpha": float("nan") if alpha is None else alpha,
                "l2": float("nan") if l2 is None else l2,
                **scores,
            }
        )

    plain = fit(None, 0.0)
    base = shrinkage_scores(plain, batches, samples)
    add("cox", None, 0.0, base)
    for alpha in args.alphas:
        scores = shrinkage_scores(fit(alpha, 0.0), batches, samples)
        add("dro_cox", alpha, None, scores)
        factor = scores["risk_sd"] / base["risk_sd"]
        scaled = shrinkage_scores(plain, batches, samples, factor)
        add("cox_scaled", alpha, None, scaled)
    for l2 in args.l2s:
        add("cox_l2", None, l2, shrinkage_scores(fit(None, l2), batches, samples))
    return rows


def pick_setting(
    candidates: Sequence[dict], baseline: dict, group: str, tolerance: float
) -> dict:
    """The paper's rule: lowest validation imparity within the c-index floor.

    Args:
        candidates: Rows of one method.
        baseline: Row of the unregularized model.
        group: Sensitive attribute.
        tolerance: Allowed relative loss of validation c-index.

    Returns:
        The chosen row.

    Example:
        >>> best = pick_setting(candidates, baseline, "age", 0.05)
    """
    floor = (1.0 - tolerance) * baseline["val_c_index"]
    allowed = [r for r in candidates if r["val_c_index"] >= floor]
    if not allowed:
        return max(candidates, key=lambda r: r["val_c_index"])
    return min(allowed, key=lambda r: r[f"val_ci_{group}"])


def matched_pairs(rows: Sequence[dict], group: str, tolerance: float = 0.05) -> dict:
    """Pair DRO-COX with its controls, one pair per repeat.

    Returns:
        ``{(comparison, alpha): [(dro_row, control_row), ...]}``. The
        comparisons are ``selected`` (each family tuned by the paper's rule;
        ``alpha`` is None), ``same spread`` and ``same c-index`` (the ridge
        model closest in training score spread, or in validation c-index, to
        DRO-COX at that ``alpha``) and ``scaled`` (unpenalized Cox shrunk to
        the spread of DRO-COX).

    Args:
        rows: Ablation results.
        group: Sensitive attribute.
        tolerance: Allowed relative loss of validation c-index.

    Example:
        >>> pairs = matched_pairs(ablation_rows, "age")
    """
    pairs: dict = {}
    for repeat in sorted({r["repeat"] for r in rows}):
        here = [r for r in rows if r["repeat"] == repeat]
        by = {}
        for row in here:
            by.setdefault(row["method"], []).append(row)
        base = by["cox"][0]
        ridge = by["cox_l2"] + by["cox"]
        chosen = (
            pick_setting(by["dro_cox"], base, group, tolerance),
            pick_setting(ridge, base, group, tolerance),
        )
        pairs.setdefault(("selected", None), []).append(chosen)
        for dro in by["dro_cox"]:
            alpha = dro["alpha"]
            spread = min(
                ridge,
                key=lambda r: abs(np.log(r["risk_sd"] / dro["risk_sd"])),
            )
            accuracy = min(
                ridge, key=lambda r: abs(r["val_c_index"] - dro["val_c_index"])
            )
            scaled = next(r for r in by["cox_scaled"] if r["alpha"] == alpha)
            for name, control in (
                ("same spread", spread),
                ("same c-index", accuracy),
                ("scaled", scaled),
            ):
                pairs.setdefault((name, alpha), []).append((dro, control))
    return pairs


def compare_pairs(pairs: Sequence[tuple], column: str) -> dict:
    """Means, paired difference (DRO minus control) and Wilcoxon p-value.

    Args:
        pairs: ``(dro_row, control_row)`` tuples.
        column: Metric to compare.

    Returns:
        Means, mean difference, count of lower DRO values, ``n`` and ``p``.

    Example:
        >>> compare_pairs([({"x": 1.0}, {"x": 2.0})], "x")["difference"]
        -1.0
    """
    dro = np.array([a[column] for a, _ in pairs])
    control = np.array([b[column] for _, b in pairs])
    difference = dro - control
    p_value = float("nan")
    if len(pairs) > 1 and np.any(np.abs(difference) > 1e-12):
        p_value = float(wilcoxon(difference).pvalue)
    return {
        "dro": float(dro.mean()),
        "control": float(control.mean()),
        "difference": float(difference.mean()),
        "dro_lower": int((difference < 0).sum()),
        "n": len(pairs),
        "p": p_value,
    }


def shrinkage_report(rows: Sequence[dict], tolerance: float = 0.05) -> str:
    """Text tables comparing DRO-COX with the shrinkage controls.

    Args:
        rows: Ablation results.
        tolerance: Allowed relative loss of validation c-index.

    Returns:
        The printable tables.

    Example:
        >>> print(shrinkage_report(ablation_rows))
    """
    kinds = {(r["dataset"], r["test_split"], r["hidden"], r["lr"]) for r in rows}
    if len(kinds) != 1:
        raise SystemExit("summarize one dataset, split, model and lr at a time")
    groups = sorted(k[len("val_ci_") :] for k in rows[0] if k.startswith("val_ci_"))
    lines = [
        (
            "DRO-COX against shrinkage controls; each cell is DRO / control "
            "(paired Wilcoxon p, uncorrected). Lower is better except c-index."
        )
    ]
    for group in groups:
        columns = (
            ("c-index", "c_index", 1),
            ("CI(%)", f"ci_{group}", 100),
            ("F_I", "f_individual", 1),
            ("F_G", f"f_group_{group}", 1),
            ("F_cap", "f_intersectional", 1),
            ("std F_I", "std_f_individual", 1),
            ("std F_G", f"std_f_group_{group}", 1),
            ("std F_cap", "std_f_intersectional", 1),
        )
        lines.append(f"\nSensitive attribute: {group}")
        lines.append(f"{'comparison':20s}" + "".join(f"{c[0]:>25s}" for c in columns))
        for (name, alpha), pairs in matched_pairs(rows, group, tolerance).items():
            label = name if alpha is None else f"{name} a={alpha:g}"
            cells = []
            for _, column, scale in columns:
                result = compare_pairs(pairs, column)
                cells.append(
                    f"{scale * result['dro']:.4f}/{scale * result['control']:.4f}"
                    f" ({result['p']:.2g})"
                )
            lines.append(f"{label:20s}" + "".join(f"{c:>25s}" for c in cells))
    return "\n".join(lines)


def ablation(args: argparse.Namespace) -> None:
    """Run the shrinkage ablation and print its tables.

    Args:
        args: Parsed arguments of the ``ablation`` command.

    Example:
        >>> main(["ablation", "--demo", "--repeats", "0", "--iterations", "2",
        ...       "--out", "shrink.csv"])
    """
    torch.set_num_threads(args.threads)
    if args.repeats is None:
        args.repeats = list(range(20 if args.test_split == "resampled" else 10))
    dataset, samples = load_cohort(args)
    out = Path(args.out)
    rows = read_rows([out]) if out.exists() else []
    expected = 1 + 2 * len(args.alphas) + len(args.l2s)
    for repeat in args.repeats:
        present = [r for r in rows if r["repeat"] == repeat]
        if present:
            if len(present) != expected:
                raise SystemExit(f"{out} holds a different grid; use a new --out")
            continue
        new = ablation_repeat(args, dataset, samples, repeat)
        for row in new:
            append_row(out, row)
        rows += new
        print(f"finished repeat {repeat}", flush=True)
    print(shrinkage_report(read_rows([out]), args.tolerance))


def features_repeat(
    args: argparse.Namespace, variants: Mapping, repeat: int
) -> list[dict]:
    """Train Cox and DRO-COX on every task configuration for one repeat.

    All configurations use the same patients in each part of the split.

    Args:
        args: Parsed arguments of the ``features`` command.
        variants: Result of ``load_variants``.
        repeat: Repeat number.

    Returns:
        One row per configuration and model.

    Example:
        >>> rows = features_repeat(args, variants, 0)
    """
    seed = args.seed + repeat
    paper = variants["paper"][1]
    if args.test_split == "resampled":
        ids = sorted(paper)
        events = [float(paper[i]["event"][0]) for i in ids]
        split = survival_split_ids(ids, events, 0, seed=seed)
    else:
        split = make_split(args, paper, repeat)
    rows = []
    for config, (dataset, samples) in variants.items():
        stats = fit_survival_preprocessing(samples.values(), split["train"])
        batches = {p: make_batch(samples, split[p], stats) for p in split}
        for alpha in (None, *args.alphas):
            torch.manual_seed(seed)
            model = DROCox(dataset, alpha=alpha)
            fit_dro_cox(model, batches["train"], lr=args.lr, iterations=args.iterations)
            rows.append(
                {
                    "dataset": cohort_name(args),
                    "test_split": args.test_split,
                    "lr": args.lr,
                    "repeat": repeat,
                    "config": config,
                    "n_features": batches["train"]["features"].shape[1],
                    "method": "cox" if alpha is None else "dro_cox",
                    "alpha": float("nan") if alpha is None else alpha,
                    **shrinkage_scores(model, batches, samples),
                }
            )
    return rows


def holm(p_values: Sequence[float]) -> list[float]:
    """Holm step-down adjustment; NaN entries are left out and returned as NaN.

    Args:
        p_values: Unadjusted p-values.

    Returns:
        Adjusted p-values in the same order.

    Example:
        >>> holm([0.01, 0.04])
        [0.02, 0.04]
    """
    p = np.asarray(p_values, dtype=float)
    out = np.full(p.shape, np.nan)
    order = [i for i in np.argsort(p) if np.isfinite(p[i])]
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p[i]))
        out[i] = running
    return out.tolist()


def features_report(rows: Sequence[dict], tolerance: float = 0.05) -> str:
    """Compare each task configuration with the paper's, per method.

    DRO-COX is tuned by the paper's rule within each configuration, against
    the Cox model of that configuration. Differences are paired over repeats
    (Wilcoxon), with p-values Holm corrected over all comparisons of a metric.

    Args:
        rows: Results of the ``features`` command.
        tolerance: Allowed relative loss of validation c-index.

    Returns:
        The printable table.

    Example:
        >>> print(features_report(feature_rows))
    """
    kinds = {(r["dataset"], r["test_split"], r["lr"]) for r in rows}
    if len(kinds) != 1:
        raise SystemExit("summarize one dataset, split and lr at a time")
    configs = list(dict.fromkeys(r["config"] for r in rows))
    if "paper" not in configs:
        raise SystemExit("the comparison needs the paper configuration")
    groups = sorted(k[len("val_ci_") :] for k in rows[0] if k.startswith("val_ci_"))
    repeats = sorted({r["repeat"] for r in rows})
    cells = {}
    for group in groups:
        for method in ("cox", "dro_cox"):
            for config in configs:
                picked = []
                for repeat in repeats:
                    here = [
                        r
                        for r in rows
                        if r["repeat"] == repeat and r["config"] == config
                    ]
                    base = next(r for r in here if r["method"] == "cox")
                    if method == "cox":
                        picked.append(base)
                    else:
                        options = [r for r in here if r["method"] == method]
                        picked.append(pick_setting(options, base, group, tolerance))
                cells[group, method, config] = picked
    metrics = (
        ("c-index", "c_index", 1),
        ("CI(%)", "ci_{}", 100),
        ("F_G", "f_group_{}", 1),
        ("IBS", "ibs", 1),
    )
    compared = [k for k in cells if k[2] != "paper"]
    results = {}
    for title, column, _ in metrics:
        found = [
            compare_pairs(
                list(zip(cells[g, m, c], cells[g, m, "paper"])), column.format(g)
            )
            for g, m, c in compared
        ]
        for key, result, adjusted in zip(
            compared, found, holm([f["p"] for f in found])
        ):
            results[(*key, title)] = {**result, "p_holm": adjusted}
    lines = [
        (
            f"Task configurations over {len(repeats)} repeats: mean, and for other "
            "configurations the Holm-corrected p-value against 'paper'."
        ),
        "Lower is better except c-index.",
    ]
    for group in groups:
        lines.append(f"\nSensitive attribute: {group}")
        lines.append(
            f"{'method':9s}{'configuration':17s}{'d':>3s}"
            + "".join(f"{title:>20s}" for title, _, _ in metrics)
        )
        for method in ("cox", "dro_cox"):
            for config in configs:
                picked = cells[group, method, config]
                text = f"{method:9s}{config:17s}{int(picked[0]['n_features']):3d}"
                for title, column, scale in metrics:
                    mean = scale * np.mean([r[column.format(group)] for r in picked])
                    cell = f"{mean:.4f}"
                    if config != "paper":
                        p = results[group, method, config, title]["p_holm"]
                        cell += f" ({p:.2g})"
                    text += f"{cell:>20s}"
                lines.append(text)
    return "\n".join(lines)


def feature_comparison(args: argparse.Namespace) -> None:
    """Run the task-configuration comparison and print its table.

    Args:
        args: Parsed arguments of the ``features`` command.

    Example:
        >>> main(["features", "--demo", "--repeats", "0", "--iterations", "2",
        ...       "--out", "features.csv"])
    """
    torch.set_num_threads(args.threads)
    if args.repeats is None:
        args.repeats = list(range(20 if args.test_split == "resampled" else 10))
    configs = FEATURE_CONFIGS[args.dataset]
    variants = load_variants(args, configs)
    out = Path(args.out)
    rows = read_rows([out]) if out.exists() else []
    expected = len(configs) * (1 + len(args.alphas))
    for repeat in args.repeats:
        present = [r for r in rows if r["repeat"] == repeat]
        if present:
            if len(present) != expected:
                raise SystemExit(f"{out} holds a different grid; use a new --out")
            continue
        new = features_repeat(args, variants, repeat)
        for row in new:
            append_row(out, row)
        rows += new
        print(f"finished repeat {repeat}", flush=True)
    print(features_report(read_rows([out]), args.tolerance))


def main(argv: Sequence[str] | None = None) -> None:
    """Parse the command line and run one command.

    Args:
        argv: Command line arguments; defaults to ``sys.argv``.

    Example:
        >>> main(["summarize", "grid.csv"])
    """
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    shared = argparse.ArgumentParser(add_help=False)
    shared.add_argument("--root", help="folder with the prepared CSV")
    shared.add_argument("--seed", type=int, default=7)
    shared.add_argument("--iterations", type=int, default=500)
    shared.add_argument("--threads", type=int, default=1)
    cohort = argparse.ArgumentParser(add_help=False)
    cohort.add_argument("--dataset", choices=("flc", "support2"), default="flc")
    cohort.add_argument("--demo", action="store_true", help="synthetic data")
    cohort.add_argument(
        "--test-split",
        choices=("random", "released"),
        default="random",
        help="released rebuilds the authors' test set",
    )
    cohort.add_argument("--repeats", nargs="+", type=int, default=list(range(10)))
    runner = commands.add_parser("run", parents=[shared, cohort], help="train the grid")
    runner.add_argument("--out", required=True, help="results CSV (appended)")
    runner.add_argument(
        "--methods",
        nargs="+",
        choices=list(METHODS),
        default=list(DEFAULT_METHODS),
    )
    runner.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    runner.add_argument("--lrs", nargs="+", type=float, default=list(LEARNING_RATES))
    summary = commands.add_parser("summarize", help="select settings and report")
    summary.add_argument("results", nargs="+", help="CSV files of one dataset")
    summary.add_argument("--tolerance", type=float, default=0.05)
    full = commands.add_parser(
        "report", parents=[shared], help="all metrics of the selected settings"
    )
    full.add_argument("results", nargs="+", help="CSV files of one dataset")
    full.add_argument("--out", required=True, help="metrics CSV (appended)")
    full.add_argument("--tolerance", type=float, default=0.05)
    full.add_argument("--smoothing", type=float, default=1.0)
    sweep = commands.add_parser(
        "alpha", parents=[shared, cohort], help="accuracy and fairness by alpha"
    )
    sweep.add_argument("--out", required=True, help="metrics CSV (appended)")
    sweep.add_argument(
        "--methods", nargs="+", choices=list(METHODS), default=["dro_cox"]
    )
    sweep.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    sweep.add_argument("--lr", type=float, default=0.01)
    sweep.add_argument("--smoothing", type=float, default=1.0)
    sweep.add_argument("--group", help="attribute to plot (default: first)")
    sweep.add_argument("--figure", help="save a plot to this file")
    shrink = commands.add_parser(
        "ablation", parents=[shared], help="DRO-COX against shrinkage controls"
    )
    shrink.add_argument("--dataset", choices=("flc", "support2"), default="flc")
    shrink.add_argument("--demo", action="store_true", help="synthetic data")
    shrink.add_argument(
        "--test-split",
        choices=("random", "released", "resampled"),
        default="resampled",
    )
    shrink.add_argument("--repeats", nargs="+", type=int)
    shrink.add_argument("--out", required=True, help="results CSV (appended)")
    shrink.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    shrink.add_argument("--l2s", nargs="+", type=float, default=list(L2_STRENGTHS))
    shrink.add_argument("--lr", type=float, default=0.01)
    shrink.add_argument("--hidden", type=int, help="hidden units (default: linear)")
    shrink.add_argument("--tolerance", type=float, default=0.05)
    tables = commands.add_parser("ablation-summary", help="print ablation tables")
    tables.add_argument("results", nargs="+", help="CSV files of one ablation")
    tables.add_argument("--tolerance", type=float, default=0.05)
    features = commands.add_parser(
        "features", parents=[shared], help="compare task feature configurations"
    )
    features.add_argument("--dataset", choices=("flc", "support2"), default="flc")
    features.add_argument("--demo", action="store_true", help="synthetic data")
    features.add_argument(
        "--test-split",
        choices=("random", "released", "resampled"),
        default="resampled",
    )
    features.add_argument("--repeats", nargs="+", type=int)
    features.add_argument("--out", required=True, help="results CSV (appended)")
    features.add_argument("--alphas", nargs="+", type=float, default=list(ALPHAS))
    features.add_argument("--lr", type=float, default=0.01)
    features.add_argument("--tolerance", type=float, default=0.05)
    compared = commands.add_parser(
        "features-summary", help="print the feature comparison table"
    )
    compared.add_argument("results", nargs="+", help="CSV files of one comparison")
    compared.add_argument("--tolerance", type=float, default=0.05)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args)
    elif args.command == "ablation":
        ablation(args)
    elif args.command == "ablation-summary":
        print(shrinkage_report(read_rows(args.results), args.tolerance))
    elif args.command == "features":
        feature_comparison(args)
    elif args.command == "features-summary":
        print(features_report(read_rows(args.results), args.tolerance))
    elif args.command == "report":
        report(args)
    elif args.command == "alpha":
        alpha_sweep(args)
    else:
        rows = read_rows(args.results)
        if len({(r["dataset"], r.get("test_split")) for r in rows}) != 1:
            raise SystemExit("summarize one dataset and test split at a time")
        print(summarize(rows, args.tolerance))


if __name__ == "__main__":
    main()
