"""EMDOT backtesting of logistic regression for in-ICU mortality on MIMIC-IV.

Replicates the MIMIC-IV experiment of Zhou, Chen & Lipton, "Evaluating Model
Performance in Medical Datasets Over Time" (CHIL 2023, PMLR 209) with PyHealth:

* Task: :class:`~pyhealth.tasks.InICUMortalityEMDOTMIMIC4` (first ICU stay,
  prediction 24 h after ICU admission, one sample per patient, with an
  estimated year ``est_year``).
* Model: :class:`~pyhealth.models.LogisticRegression`.
* Evaluation regimes: all-period (time-agnostic baseline), all-historical
  (every year up to the threshold year), all-historical subsampled to the
  size of the sliding window, and sliding window (the last ``window_size``
  years). Each threshold year's model is tested on its in-period test set
  and on each later year.
* Extension, sample weighting (``recency``): each in-period patient gets the
  exponential ageing weight ``0.5 ** ((D - est_year) / h)`` (D = threshold
  year, half-life ``h`` years), rescaled to average 1, so recent patients
  count more in the training loss.

Usage:
    # quick check of the weights and the weighted loss
    python examples/mimic4_in_icu_mortality_emdot_logistic_regression.py \\
        --root /path/to/mimiciv/3.1 --cache-dir /path/to/private/cache \\
        --dev --check-loss --show-weights 2018

    # full run: all regimes, with and without weighting, then the report
    python examples/mimic4_in_icu_mortality_emdot_logistic_regression.py \\
        --root /path/to/mimiciv/3.1 --cache-dir /path/to/private/cache \\
        --out results/emdot_results.csv --plots-dir results/plots

    # synthetic data, no MIMIC access needed (about a minute; files are
    # written to a temporary folder and deleted at the end)
    python examples/mimic4_in_icu_mortality_emdot_logistic_regression.py \\
        --synthetic --out synthetic/emdot_results.csv --plots-dir synthetic/plots

    # rebuild the tables and plots from a saved results CSV (no training)
    python examples/mimic4_in_icu_mortality_emdot_logistic_regression.py \\
        --report-from results/emdot_results.csv --plots-dir results/plots

``root`` must hold ``hosp/``, ``icu/`` and ``derived/`` (see
``pyhealth/datasets/configs/mimic4_emdot.yaml``). The output CSV holds AUROCs
only, no patient-level data.

Results (MIMIC-IV v3.1, settings in ``__main__``, one seed):
    Cohort of 51,581 first ICU stays (2009-2022, 6.4% died in the ICU).
    Averaged over all threshold years, all-historical AUROC falls from 0.87 at
    deployment to 0.72 after 8 years; the sliding window and subsampled regimes
    are lower (0.706 at 8 years), so more data helps, not older data. The
    all-period model (all years mixed) scores 0.79-0.93 per year, hiding this
    decline. Test year 2020 is the weakest for most models. This is noted to be
    coincident with the start of the COVID-19 pandemic which could have altered
    ICU mortality risk factors and patient case mix, but causality is unable to
    be established in this evaluation. Recency weighting (half-life 4) changes
    AUROC by under 0.003. By gender there is no AUROC gap at deployment, but
    AUROC for the women subgroup fall about 0.03 below all patients 9-11 years
    out. However, there are few models informing these further test years, so
    this remains a trend to confirm.
"""

import argparse
import os
import random
import tempfile
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from types import ModuleType
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from pyhealth.datasets import (
    MIMIC4EHRDataset,
    SampleDataset,
    create_sample_dataset,
    split_by_patient,
)
from pyhealth.datasets.utils import get_dataloader
from pyhealth.models import LogisticRegression
from pyhealth.tasks.in_icu_mortality_emdot_mimic4 import (
    EMDOT_CONFIG,
    EMDOT_TABLES,
    LAB_COLUMNS,
    RRT_COLUMNS,
    SOFA_COLUMNS,
    VITAL_COLUMNS,
    InICUMortalityEMDOTMIMIC4,
    cohort_summary,
    select_features,
    vectorize,
)
from pyhealth.trainer import Trainer


@dataclass
class EMDOTConfig:
    """Settings of one EMDOT run, passed to the experiment functions.

    Attributes:
        train_frac: Share of the in-period patients used for training.
        valid_frac: Share used for validation (early stopping).
        inperiod_test_frac: Share used for the in-period test set.
        window_size: Width in years of the sliding window (and of the
            subsampled all-historical regime).
        epochs: Maximum number of training epochs.
        patience: Epochs without validation improvement before stopping.
        batch_size: Mini-batch size for training and evaluation.
        weighting: ``"none"`` or ``"recency"`` (sample weights in the loss).
        half_life: Half-life in years of the recency weights.
        min_deaths: Deaths and survivors a subgroup needs for an AUROC.

    Examples:
        >>> EMDOTConfig(weighting="recency").half_life
        4.0
    """

    train_frac: float = 0.5
    valid_frac: float = 0.25
    inperiod_test_frac: float = 0.25
    window_size: int = 4
    epochs: int = 50
    patience: int = 10
    batch_size: int = 256
    weighting: str = "none"
    half_life: float = 4.0
    min_deaths: int = 10


# ===========================================================================
# Data preparation, splits and model training
# ===========================================================================
def flatten_records(
    sample_ds: SampleDataset,
    subgroup_as: str | None,
    subgroup_numeric_threshold: float | None,
    spec: dict[str, Any],
) -> dict[str, list[dict[str, Any]]]:
    """Further processes the SampleDataset returned by ``set_task``.

    Removes excluded samples, organizes numeric vs binary features, and
    removes the nesting level of the patient record.

    Args:
        sample_ds: SampleDataset produced by setting the task on the base
            MIMIC4EHRDataset with the EMDOT config.
        subgroup_as: Optional argument for determining subgroup plan. Should match the
            name of a feature within the dataset. None (default) will produce just the
            one entire set of samples. Otherwise will produce as many sets of samples
            as there are values for the subgroup.
        subgroup_numeric_threshold: If subgroup_as feature is numeric, threshold value
            to divide patients by. Will raise ValueError if subgroup_as feature is
            numeric and this argument is None.
        spec: Nested dictionary of feature names; output by ``select_features`` of the
            InICUMortalityEMDOTMIMIC4 task.

    Returns:
        flat_records: Further pre-processed list of samples, as a dictionary. If
            subgroup_as = None, the one sample set can be accessed via key ``_all``. If
            subgroup_as is not None (subgroup evaluation), the dictionary is of the
            form key = subgroup value, value = list of patients in this subgroup.
    """
    flat_records = {}
    cat_vals = []

    if subgroup_as is None:  # no subgrouping
        flat_records["_all"] = []
    else:
        numeric_features_dict = {f: "numeric" for f in spec["numeric"]}
        cat_features_dict = {f: "categories" for f in spec["categories"]}
        feature_type_lookup = {**numeric_features_dict, **cat_features_dict}
        if subgroup_as not in feature_type_lookup:
            raise ValueError(
                "Subgroup feature not in dataset. Please select from the "
                "following subgroup options: " + str(list(feature_type_lookup.keys()))
            )
        else:
            if feature_type_lookup[subgroup_as] == "numeric":
                if (subgroup_numeric_threshold is None) or (
                    not isinstance(subgroup_numeric_threshold, (int, float))
                ):
                    raise ValueError(
                        "Subgrouping by numeric feature. Threshold should "
                        "be provided as numeric value."
                    )
                else:
                    cat_vals.append(
                        subgroup_as + ">=" + str(subgroup_numeric_threshold)
                    )
                    cat_vals.append(subgroup_as + "<" + str(subgroup_numeric_threshold))
                    cat_vals.append("_missing")
            elif feature_type_lookup[subgroup_as] == "categories":
                cat_vals = spec["categories"][subgroup_as]
                cat_vals.append("_missing")
            # Create an empty list, one per subgroup, to sort patients into
            for val in cat_vals:
                flat_records[val] = []

    for pt in sample_ds:
        pt_rec_dict = {}
        pt_rec = pt["record"]

        pt_rec_dict["patient_id"] = pt_rec["patient_id"]
        pt_rec_dict["hadm_id"] = pt_rec["hadm_id"]
        pt_rec_dict["stay_id"] = pt_rec["stay_id"]
        pt_rec_dict["est_year"] = pt_rec["est_year"]

        if pt_rec["excluded_at"] is None:
            num, bin = vectorize(pt_rec, spec)
            pt_rec_dict["numeric"] = num
            pt_rec_dict["binary"] = bin

            pt_rec_dict["mortality"] = pt["mortality"].item()

            if subgroup_as is None:  # no subgrouping
                flat_records["_all"].append(pt_rec_dict)
            else:
                if feature_type_lookup[subgroup_as] == "numeric":
                    # Patient is missing this value, add to "missing" subgroup
                    if pt_rec["values"][subgroup_as] is None:
                        flat_records["_missing"].append(pt_rec_dict)
                    else:
                        if pt_rec["values"][subgroup_as] >= subgroup_numeric_threshold:
                            flat_records[
                                subgroup_as + ">=" + str(subgroup_numeric_threshold)
                            ].append(pt_rec_dict)
                        else:
                            flat_records[
                                subgroup_as + "<" + str(subgroup_numeric_threshold)
                            ].append(pt_rec_dict)
                elif feature_type_lookup[subgroup_as] == "categories":
                    # Patient is missing this value, add to "missing" subgroup
                    if pt_rec["categories"][subgroup_as] is None:
                        flat_records["_missing"].append(pt_rec_dict)
                    else:
                        flat_records[pt_rec["categories"][subgroup_as]].append(
                            pt_rec_dict
                        )

    return flat_records


def split_sd_aftertask(
    allperiod: list[dict[str, Any]],
    threshold_yr: int | None,
    window: int | None,
    historical_subsampling: bool | None,
    train_frac: float,
    valid_frac: float,
    inperiod_test_frac: float,
    seed: int,
) -> tuple[SampleDataset, SampleDataset, SampleDataset, dict[int, SampleDataset]]:
    """Splits in-period records into training, validation and test sets.

    Also splits out-of-period records into separate test sets by year. For
    numeric features, applies z-score normalization and zero-imputation of
    missing values fitted on the *training* set, then applies the fitted
    processors to the validation, in-period test and out-of-period test sets.

    Evaluation regimes:
        All-historical: ``window=None``, ``historical_subsampling=False``
        and ``threshold_yr`` set.
        Sliding window: ``window`` set, ``historical_subsampling=False``
        and ``threshold_yr`` set.
        All-historical subsampled: ``window`` set,
        ``historical_subsampling=True`` and ``threshold_yr`` set.
        All-period: ``window=None`` and ``threshold_yr=None``.

    Args:
        allperiod: Flattened records for patients in all years.
        threshold_yr: Cutoff year, up to which patient data is included for
            model training (the cutoff year included). If None, this becomes
            all-period model training, which Zhou et al. use as a baseline
            benchmark.
        window: Width of the sliding window, when evaluating model drift with
            the sliding window approach.
        historical_subsampling: For all-historical evaluation, whether the
            in-period set is subsampled to the size of the sliding window. If
            True, ``window`` must not be None.
        train_frac: Proportion of the in-period set used for model training.
        valid_frac: Proportion of the in-period set used for model validation.
        inperiod_test_frac: Proportion of the in-period set used for model
            test.
        seed: Random seed for splitting the in-period set.

    Returns:
        inperiod_train_proc: SampleDataset, training set. Numeric features
            z-score normalized, and missing values zero-imputed.
        inperiod_valid_proc: SampleDataset, validation set. Training set
            feature processor applied.
        inperiod_test_proc: SampleDataset, in-period test set. Training set
            feature processor applied.
        outperiod_test_proc: Dict of SampleDatasets, one per out-of-period
            year. Empty for all-period evaluation (``threshold_yr=None``) or
            when ``threshold_yr`` is the most recent year in the dataset.
            Training set feature processor applied.
    """
    yr_list = sorted({rec["est_year"] for rec in allperiod})
    min_year_extent = min(yr_list)
    max_year_extent = max(yr_list)

    ### Input checking ###
    if threshold_yr is None:
        # All-period
        if window is None:
            print("Inferring all-period evaluation.")
            inperiod = allperiod
        else:
            raise ValueError("Sliding window width provided without threshold year.")
    else:
        # All-historical
        if window is None:
            if historical_subsampling is False:
                print("Inferring all-historical evaluation of model drift.")
                inperiod = [rec for rec in allperiod if rec["est_year"] <= threshold_yr]
            else:  # historical_subsampling == True
                raise ValueError(
                    "Missing window width to be able to perform subsampling."
                )
        else:  # window != None
            if (threshold_yr > max_year_extent) or (threshold_yr < min_year_extent):
                raise ValueError("Threshold year out of timespan covered by dataset.")
            if threshold_yr == max_year_extent:
                print(
                    "Threshold year is the latest year covered by dataset - "
                    "this is equivalent to all-period evaluation."
                )
            if window <= 0:
                raise ValueError("Sliding window width must be a positive integer.")
            inperiod_sw = [
                rec
                for rec in allperiod
                if (rec["est_year"] <= threshold_yr)
                and (rec["est_year"] >= threshold_yr - window + 1)
            ]
            if historical_subsampling is False:
                # Sliding window. If dataset small, classes imbalanced, and/or
                # window small, this or the later splitting step may throw a
                # ValueError reflecting detection of 1 class label though 2
                # class labels expected.
                print(
                    "Inferring sliding window evaluation of model drift, window "
                    + str(window)
                    + " preceding threshold year "
                    + str(threshold_yr)
                    + "."
                )
                inperiod = inperiod_sw
            # All-historical subsampling
            else:
                print(
                    "Inferring all-historical subsampled evaluation of model "
                    "drift. Subsampling will create an in-period dataset of the "
                    "same size as a sliding window of width "
                    + str(window)
                    + " preceding threshold year "
                    + str(threshold_yr)
                    + "."
                )
                random.seed(seed)  # same subsample for the same seed
                inperiod = random.sample(
                    [rec for rec in allperiod if rec["est_year"] <= threshold_yr],
                    k=len(inperiod_sw),
                )

    if (train_frac + valid_frac + inperiod_test_frac) != 1:
        raise ValueError(
            "Sum of in-period training, validation, and test set proportions != 1."
        )

    ### In-period dataset ###

    # Convert inperiod to SampleDataset using create_sample_dataset, in
    # preparation for splitting into train/validation/test sets. Pass
    # RawProcessors to avoid early normalization before splitting.
    inperiod_presplit = create_sample_dataset(
        samples=inperiod,
        input_schema={"numeric": "raw", "binary": "raw"},
        output_schema={"mortality": "raw"},
        in_memory=False,
    )

    # Use split_by_patient to split inperiod into train/valid/test sets
    inperiod_train, inperiod_valid, inperiod_test = split_by_patient(
        dataset=inperiod_presplit,
        ratios=(train_frac, valid_frac, inperiod_test_frac),
        seed=seed,
    )

    # For in-period training set only: generate copy of training set but this
    # time with actual type-specific processors (e.g. TensorProcessor with
    # normalization & impute_strategy, etc.)
    INPUT_SCHEMA = {
        "numeric": ("tensor", {"normalization": "zscore", "impute_strategy": "zero"}),
        "binary": "tensor",
    }
    OUTPUT_SCHEMA = {"mortality": "binary"}

    inperiod_train_proc = create_sample_dataset(
        samples=inperiod_train,
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        in_memory=False,
    )

    # Fitted train processors
    train_input_processors = inperiod_train_proc.input_processors
    train_output_processors = inperiod_train_proc.output_processors

    # For valid, inperiod test (& outperiod test, eventually): apply fitted
    # train processors
    inperiod_valid_proc = create_sample_dataset(
        samples=inperiod_valid,
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        input_processors=train_input_processors,
        output_processors=train_output_processors,
    )

    inperiod_test_proc = create_sample_dataset(
        samples=inperiod_test,
        input_schema=INPUT_SCHEMA,
        output_schema=OUTPUT_SCHEMA,
        input_processors=train_input_processors,
        output_processors=train_output_processors,
    )

    ### Out-of-period dataset ###

    # All-period
    if ((threshold_yr is None) and (window is None)) or (
        threshold_yr == max_year_extent
    ):
        outperiod_test_proc = {}
    # All-historical +/- subsampling, sliding window
    else:
        outperiod = [rec for rec in allperiod if rec["est_year"] > threshold_yr]
        out_yrs = sorted({rec["est_year"] for rec in outperiod})
        outperiod_test_sets = {yr: [] for yr in out_yrs}
        outperiod_test_proc = {}

        for pt in outperiod:
            outperiod_test_sets[pt["est_year"]].append(pt)

        for yr in sorted(outperiod_test_sets.keys()):
            yr_set = create_sample_dataset(
                samples=outperiod_test_sets[yr],
                input_schema=INPUT_SCHEMA,
                output_schema=OUTPUT_SCHEMA,
                input_processors=train_input_processors,
                output_processors=train_output_processors,
            )
            outperiod_test_proc[yr] = yr_set

    return (
        inperiod_train_proc,
        inperiod_valid_proc,
        inperiod_test_proc,
        outperiod_test_proc,
    )


def auroc_by_subgroup(
    trainer: Trainer,
    dataset: SampleDataset,
    subgroup_of: dict[str, str] | None,
    config: EMDOTConfig | None = None,
) -> dict[str, float]:
    """Test AUROC of all patients (``_all``) and of each subgroup.

    The model predicts once on ``dataset``; the AUROC of each subgroup is
    computed from those predictions, so subgroups add no training. Uses
    ``config.batch_size`` and ``config.min_deaths``: a subgroup needs at least
    ``min_deaths`` deaths and as many survivors, otherwise its AUROC is NaN
    (all patients need one of each).

    Args:
        trainer: Trainer holding the trained model.
        dataset: Test set (processed with the training set's processors).
        subgroup_of: Subgroup of each ``patient_id``; None for no subgroups.

        config: Experiment settings (defaults if None).

    Returns:
        ``{"_all": AUROC, <subgroup>: AUROC, ...}``.
    """
    config = config or EMDOTConfig()
    loader = get_dataloader(dataset, batch_size=config.batch_size, shuffle=False)
    y_true, y_prob, _, pids = trainer.inference(loader, return_patient_ids=True)
    df = pd.DataFrame(
        {
            "pid": [str(p) for p in pids],
            "y": np.asarray(y_true).ravel(),
            "p": np.asarray(y_prob).ravel(),
        }
    )
    groups = [("_all", df)]
    if subgroup_of:
        df["group"] = df["pid"].map(subgroup_of)
        groups += list(df.groupby("group"))
    aurocs = {}
    for name, part in groups:
        need = 1 if name == "_all" else config.min_deaths  # all patients: both labels
        deaths = int(part["y"].sum())
        enough = deaths >= need and len(part) - deaths >= need
        aurocs[name] = (
            float(roc_auc_score(part["y"], part["p"])) if enough else float("nan")
        )
    return aurocs


def subgroup_view(aurocs: dict[str, Any], group: str) -> dict[str, Any]:
    """The AUROCs of one subgroup, in the format of :func:`emdot_lr_modeling`."""
    return {
        part: {k: v.get(group, float("nan")) for k, v in values.items()}
        for part, values in aurocs.items()
    }


def emdot_lr_modeling(
    inperiod_train: SampleDataset,
    inperiod_valid: SampleDataset,
    inperiod_test: SampleDataset,
    outperiod_test_proc: dict[int, SampleDataset] | None,
    num_epochs: int = 50,
    patience: int = 10,
    seed: int | None = None,
    subgroup_of: dict[str, str] | None = None,
    config: EMDOTConfig | None = None,
) -> dict[str, Any]:
    """Trains one logistic regression model and returns its test AUROCs.

    Uses :class:`WeightedLogisticRegression`, which equals PyHealth's
    LogisticRegression when the samples carry no ``weight``. Uses
    ``config.batch_size``; the training batches are shuffled.

    Args:
        inperiod_train: Training set from :func:`split_sd_aftertask`.
        inperiod_valid: Validation set.
        inperiod_test: In-period test set.
        outperiod_test_proc: Out-of-period test sets by year (empty for
            all-period evaluation).
        num_epochs: Maximum number of training epochs.
        patience: Epochs without validation improvement before stopping.
        seed: Seed of the model's starting coefficients and of the order of
            the training batches; None leaves them random.
        subgroup_of: Subgroup of each ``patient_id``, to also score each
            subgroup (see :func:`auroc_by_subgroup`); None for no subgroups.

        config: Experiment settings (defaults if None).

    Returns:
        AUROC results from EMDOT workflow, in the format ``{"inperiod": {...},
        "outperiod": {...}}``. For all-period evaluation, ``inperiod`` maps
        each year of the in-period test set to its AUROC; otherwise ``inperiod``
        is ``{"test_auroc": AUROC}`` and ``outperiod`` maps each later year to
        its AUROC. Each AUROC is a dict ``{"_all": ..., <subgroup>: ...}``
        from :func:`auroc_by_subgroup`.
    """
    config = config or EMDOTConfig()

    num_features = len(inperiod_train[0]["numeric"]) + len(inperiod_train[0]["binary"])
    aurocs = {"inperiod": {}, "outperiod": {}}
    if seed is not None:
        torch.manual_seed(seed)  # same starting coefficients for the same seed
    inperiod_train_dl = get_dataloader(
        inperiod_train, batch_size=config.batch_size, shuffle=True, seed=seed
    )
    inperiod_valid_dl = get_dataloader(inperiod_valid, batch_size=config.batch_size)

    # All-period would not have any out-of-period test sets
    if not outperiod_test_proc:
        allperiod_phlr_model = WeightedLogisticRegression(
            dataset=inperiod_train, embedding_dim=num_features
        )

        allperiod_ph_trainer = Trainer(
            model=allperiod_phlr_model, device="cpu", metrics=["roc_auc"]
        )

        allperiod_ph_trainer.train(
            train_dataloader=inperiod_train_dl,
            val_dataloader=inperiod_valid_dl,
            epochs=num_epochs,
            patience=patience,
            load_best_model_at_last=True,
        )

        # Partition "in-period" test set by year, then report by-year test set
        # AUROC for plotting
        test_set_yrs = sorted({rec["est_year"] for rec in inperiod_test})
        test_set_partitioned = {yr: [] for yr in test_set_yrs}

        for pt in inperiod_test:
            test_set_partitioned[pt["est_year"]].append(pt)

        for yr, yr_test_set in test_set_partitioned.items():
            aurocs["inperiod"][yr] = auroc_by_subgroup(
                allperiod_ph_trainer, yr_test_set, subgroup_of, config
            )

    else:
        phlr_model = WeightedLogisticRegression(
            dataset=inperiod_train, embedding_dim=num_features
        )

        ph_trainer = Trainer(model=phlr_model, device="cpu", metrics=["roc_auc"])

        ph_trainer.train(
            train_dataloader=inperiod_train_dl,
            val_dataloader=inperiod_valid_dl,
            epochs=num_epochs,
            patience=patience,
            load_best_model_at_last=True,
        )

        # In-period test performance
        aurocs["inperiod"]["test_auroc"] = auroc_by_subgroup(
            ph_trainer, inperiod_test, subgroup_of, config
        )

        # Out-of-period test performance
        for yr, testset in outperiod_test_proc.items():
            aurocs["outperiod"][yr] = auroc_by_subgroup(
                ph_trainer, testset, subgroup_of, config
            )

    return aurocs


def compute_results_by_yr(
    flat_records: list[dict[str, Any]],
    window: int | None,
    historical_subsampling: bool,
    seed: int,
    subgroup_of: dict[str, str] | None = None,
    config: EMDOTConfig | None = None,
) -> dict[int, Any]:
    """Trains and evaluates one model per threshold year.

    Every year in the data is used as the threshold year in turn. A year
    whose training set has only deaths or only survivors (possible with small
    data, e.g. ``--dev``) is skipped and has no results. Uses the split
    fractions, ``epochs`` and ``patience`` of ``config``, and its
    ``weighting`` / ``half_life`` for the sample weights of the in-period
    records.

    This function is not called for all-period evaluation, as there is no concept
    of an ``out-of-period`` year. Instead, the model evaluation results for all-
    period can be obtained directly from the output of :func:`emdot_lr_modeling`.

    Args:
        flat_records: Output of :func:`flatten_records`.
        window: Sliding window width, or None for all-historical.
        historical_subsampling: Whether to subsample all-historical data to
            the size of the sliding window.
        seed: Random seed for splitting the in-period set.
        subgroup_of: Subgroup of each ``patient_id``; None for no subgroups.

        config: Experiment settings (defaults if None).

    Returns:
        results_by_yr: A dictionary of key = threshold year, and value = AUROCs,
        organized by in-period vs out-of-period.
    """
    config = config or EMDOTConfig()
    results_by_yr = {}
    yr_list = sorted({rec["est_year"] for rec in flat_records})

    for yr in yr_list:
        try:
            train, valid, test, outperiod_test = split_sd_aftertask(
                allperiod=add_inperiod_weights(
                    flat_records, yr, config.weighting, config.half_life
                ),
                threshold_yr=yr,
                window=window,
                historical_subsampling=historical_subsampling,
                train_frac=config.train_frac,
                valid_frac=config.valid_frac,
                inperiod_test_frac=config.inperiod_test_frac,
                seed=seed,
            )
        except ValueError as err:
            if "unique labels" not in str(err):
                raise  # any other problem still stops the run
            print(f"Threshold year {yr} skipped: only one label in its training set")
            continue
        yr_aurocs = emdot_lr_modeling(
            inperiod_train=train,
            inperiod_valid=valid,
            inperiod_test=test,
            outperiod_test_proc=outperiod_test,
            num_epochs=config.epochs,
            patience=config.patience,
            seed=seed,
            subgroup_of=subgroup_of,
            config=config,
        )
        results_by_yr[yr] = yr_aurocs

    return results_by_yr


def get_emdot_results(
    sd_posttask: SampleDataset,
    subgroup_as: str | None,
    subgroup_numeric_threshold: float | None,
    spec: dict[str, Any],
    seed: int,
    config: EMDOTConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Runs the four EMDOT regimes.

    Uses the settings in ``config``. The all-period model has no
    threshold year, so it gets no recency weight; it is only trained when
    ``weighting == "none"`` and is left empty otherwise, so no weighted pass
    reports unweighted all-period AUROCs.

    Args:
        sd_posttask: SampleDataset returned by ``set_task``.
        subgroup_as: If performing subgroup analysis, the feature name the
            patients are subgrouped into. Supports categorical and numeric
            features, but must be present in the dataset. If numeric feature
            is used, subgroups are formed by having values greater than vs less
            than a given threshold value ``subgroup_numeric_threshold``.
        subgroup_numeric_threshold: Threshold to define subgroups, if numeric
            feature type is selected for subgrouping. Raises ValueError if
            numeric feature type selected but this argument is not provided.
        spec: Feature specification produced by :func:`select_features` in the
            InICUMortalityEMDOTMIMIC4 task.
        seed: Random seed for splitting the in-period sets.

        config: Experiment settings (defaults if None).

    Returns:
        results: A dictionary of key = subgroup value, and value = AUROCs by regime
            type (all-period, all-historical, all-historical with subsampling, sliding
            window). If there was no subgrouping, the dictionary contains one item,
            with key = ``_all``. With subgrouping, ``_all`` holds the AUROC of all
            test patients and each other key one subgroup's AUROC, from the same
            models. Patients with the subgroup feature missing form their own
            subgroup.
    """
    config = config or EMDOTConfig()

    flattened_records = flatten_records(
        sd_posttask, subgroup_as, subgroup_numeric_threshold, spec
    )

    # Train on all patients once (same records, same order as without
    # subgroups); subgroups only split the test predictions
    if subgroup_as is None:
        flat_recs = flattened_records["_all"]
    else:
        flat_recs = flatten_records(sd_posttask, None, None, spec)["_all"]
    if subgroup_as is None:
        subgroup_of = None
    else:
        subgroup_of = {
            str(r["patient_id"]): group
            for group, recs in flattened_records.items()
            for r in recs
        }

    # All-period - no need to call compute_results_by_yr; the
    # emdot_lr_modeling function will output the AUROCs for all-period if
    # input arguments correct. It has no threshold year, so its patients get
    # no recency weight: it is only run in the pass without weighting.
    allperiod_res = {"inperiod": {}, "outperiod": {}}
    if config.weighting == "none":
        allperiod_train, allperiod_valid, allperiod_test, outperiod_test = (
            split_sd_aftertask(
                allperiod=flat_recs,
                threshold_yr=None,
                window=None,
                historical_subsampling=False,
                train_frac=config.train_frac,
                valid_frac=config.valid_frac,
                inperiod_test_frac=config.inperiod_test_frac,
                seed=seed,
            )
        )
        allperiod_res = emdot_lr_modeling(
            inperiod_train=allperiod_train,
            inperiod_valid=allperiod_valid,
            inperiod_test=allperiod_test,
            outperiod_test_proc=outperiod_test,  # should be {}
            num_epochs=config.epochs,
            patience=config.patience,
            seed=seed,
            subgroup_of=subgroup_of,
            config=config,
        )

    # All-historical
    allhist_res = compute_results_by_yr(
        flat_records=flat_recs,
        window=None,
        historical_subsampling=False,
        seed=seed,
        subgroup_of=subgroup_of,
        config=config,
    )

    # All-historical, subsampling
    allhistsub_res = compute_results_by_yr(
        flat_records=flat_recs,
        window=config.window_size,
        historical_subsampling=True,
        seed=seed,
        subgroup_of=subgroup_of,
        config=config,
    )

    # Sliding window
    sw_res = compute_results_by_yr(
        flat_records=flat_recs,
        window=config.window_size,
        historical_subsampling=False,
        seed=seed,
        subgroup_of=subgroup_of,
        config=config,
    )

    # One entry per subgroup (plus ``_all``), in the same format as before
    groups = ["_all"] + [
        g for g, recs in flattened_records.items() if recs and g != "_all"
    ]
    results = {}
    for group in groups:
        results[group] = {
            "allperiod_res": subgroup_view(allperiod_res, group),
            "allhist_res": {
                yr: subgroup_view(a, group) for yr, a in allhist_res.items()
            },
            "allhistsub_res": {
                yr: subgroup_view(a, group) for yr, a in allhistsub_res.items()
            },
            "sw_res": {yr: subgroup_view(a, group) for yr, a in sw_res.items()},
        }

    return results


# ===========================================================================
# Sample weighting
# ===========================================================================
def add_weights(
    train: list[dict[str, Any]], deploy: int, weighting: str, half_life: float
) -> list[dict[str, Any]]:
    """Samples with a ``weight``, or unchanged for ``weighting="none"``.

    ``recency``: ``0.5 ** ((deploy - est_year) / half_life)``, i.e. the
    exponential ageing function ``exp(-lambda * age)`` with
    ``lambda = ln 2 / half_life``, rescaled to average 1 so the loss keeps its
    usual size.
    """
    if weighting == "none":
        return train
    if weighting == "recency":
        years = np.array([s["est_year"] for s in train], dtype=float)
        w = 0.5 ** ((deploy - years) / half_life)
        w = w / w.mean()
        return [{**s, "weight": float(x)} for s, x in zip(train, w)]
    raise ValueError(f"unknown weighting: {weighting}")


def add_inperiod_weights(
    records: list[dict[str, Any]],
    threshold_yr: int | None,
    weighting: str,
    half_life: float,
) -> list[dict[str, Any]]:
    """Weights the records up to the threshold year; later records unchanged.

    Only in-period records (``est_year <= threshold_yr``) can be trained on,
    so only they get a weight. The weight only enters the training loss;
    validation and test AUROC do not use it.
    """
    if weighting == "none":
        return records
    if threshold_yr is None:
        raise ValueError("recency weighting needs a threshold year")
    inperiod = [r for r in records if r["est_year"] <= threshold_yr]
    later = [r for r in records if r["est_year"] > threshold_yr]
    return add_weights(inperiod, threshold_yr, weighting, half_life) + later


class WeightedLogisticRegression(LogisticRegression):
    """PyHealth's LogisticRegression with an optional weight per patient.

    If a batch has a ``weight`` key, the loss is the weighted mean of the
    per-patient binary cross-entropy; otherwise it is the usual loss. The
    weight is not in the input schema, so it is never used as a feature.
    """

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        """Runs the model and, when ``weight`` is given, re-weights the loss.

        Args:
            **kwargs: The batch from the dataloader: the feature keys, the
                label key and, optionally, ``weight`` (one value per patient).

        Returns:
            The outputs of LogisticRegression.forward (``loss``, ``y_prob``,
            ``y_true``, ``logit``). With ``weight``, ``loss`` is
            sum(w * BCE) / sum(w) over the patients in the batch.
        """
        results = super().forward(**kwargs)
        weight = kwargs.get("weight")
        if weight is not None and "y_true" in results:
            w = torch.as_tensor(weight, dtype=torch.float32, device=self.device)
            per_patient = F.binary_cross_entropy_with_logits(
                results["logit"].view(-1),
                results["y_true"].float().view(-1),
                reduction="none",
            )
            results["loss"] = (per_patient * w.view(-1)).sum() / w.sum()
        return results


def weight_report(train: list[dict[str, Any]]) -> pd.DataFrame:
    """Patients and weight per training year.

    ``share_patients`` vs ``share_weight`` shows how much each year counts in
    the loss compared with how many patients it has: equal without weights,
    larger for recent years with recency weighting.
    """
    df = pd.DataFrame(
        {
            "est_year": [int(s["est_year"]) for s in train],
            "weight": [float(s.get("weight", 1.0)) for s in train],
        }
    )
    table = df.groupby("est_year").agg(
        patients=("weight", "size"), weight=("weight", "mean"), total=("weight", "sum")
    )
    table["share_patients"] = table["patients"] / table["patients"].sum()
    table["share_weight"] = table["total"] / table["total"].sum()
    return table.drop(columns="total").round(3)


def check_weighted_loss(
    samples: list[dict[str, Any]], deploy: int, half_life: float
) -> None:
    """Checks the weighted model on one batch of samples.

    1. All weights 1: same loss as PyHealth's LogisticRegression.
    2. Recency weights: the loss equals the hand-computed weighted mean of
       the per-patient losses.
    3. ``weight`` is not a model input.
    """
    input_schema = {
        "numeric": ("tensor", {"normalization": "zscore", "impute_strategy": "zero"}),
        "binary": "tensor",
    }
    output_schema = {"mortality": "binary"}
    batch_samples = [s for s in samples if s["est_year"] <= deploy][:512]
    if len({s["mortality"] for s in batch_samples}) < 2:
        print("check_weighted_loss: needs deaths and survivors; skipped")
        return
    weighted = add_weights(batch_samples, deploy, "recency", half_life)
    ones = [{**s, "weight": 1.0} for s in batch_samples]

    ds_w = create_sample_dataset(
        samples=weighted,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name="check_weighted",
    )
    ds_1 = create_sample_dataset(
        samples=ones,
        input_schema=input_schema,
        output_schema=output_schema,
        dataset_name="check_ones",
        input_processors=ds_w.input_processors,
        output_processors=ds_w.output_processors,
    )
    torch.manual_seed(0)
    model = WeightedLogisticRegression(dataset=ds_w)
    model.eval()
    n = len(batch_samples)
    batch_w = next(iter(get_dataloader(ds_w, batch_size=n, shuffle=False)))
    batch_1 = next(iter(get_dataloader(ds_1, batch_size=n, shuffle=False)))
    with torch.no_grad():
        plain = LogisticRegression.forward(
            model, **{k: v for k, v in batch_1.items() if k != "weight"}
        )["loss"].item()
        ones_loss = model(**batch_1)["loss"].item()
        out_w = model(**batch_w)
        per_patient = F.binary_cross_entropy_with_logits(
            out_w["logit"].view(-1), out_w["y_true"].float().view(-1), reduction="none"
        )
        w = torch.tensor(batch_w["weight"], dtype=torch.float32)
        by_hand = ((per_patient * w).sum() / w.sum()).item()
    weighted_loss = out_w["loss"].item()

    print(f"\ncheck_weighted_loss (deployment {deploy}, {n} samples):")
    print(
        f"  PyHealth loss {plain:.6f} | weights = 1: {ones_loss:.6f} "
        f"-> same: {abs(plain - ones_loss) < 1e-6}"
    )
    print(
        f"  recency loss {weighted_loss:.6f} | by hand: {by_hand:.6f} "
        f"-> same: {abs(weighted_loss - by_hand) < 1e-6}"
    )
    print(f"  weight is a model input: {'weight' in model.feature_keys}")


# ===========================================================================
# Report: tables and plots
# ===========================================================================
WEIGHTING_COLORS = {"none": "#257de0", "recency": "#f47230"}
REFERENCE_COLOR = "#191919"
SUBGROUP_COLORS = ["#1f6fb4", "#d9622b", "#2a9d8f", "#8e6bbf"]


def results_table(
    results_by_yr: dict[int, Any], regime: str, weighting: str, seed: int
) -> pd.DataFrame:
    """One row per model and test set, from :func:`compute_results_by_yr`.

    For each threshold year D, the in-period test AUROC becomes the row with
    ``years_ahead = 0`` (``test_year = D``), and each later year's AUROC a
    row with ``years_ahead = test_year - D``. For the last threshold year,
    which has no later years, the in-period AUROC by year is kept with
    ``years_ahead = test_year - D`` (0 or below). For all-period results pass
    ``{None: result}``; their ``years_ahead`` is empty.
    """
    rows = []
    run = {"regime": regime, "weighting": weighting, "seed": seed}
    for deploy, aurocs in results_by_yr.items():
        inperiod = aurocs["inperiod"]
        if "test_auroc" in inperiod:
            rows.append(
                {
                    **run,
                    "deploy_year": deploy,
                    "test_year": deploy,
                    "years_ahead": 0,
                    "test_set": "in-period",
                    "auroc": inperiod["test_auroc"],
                }
            )
        else:
            for year, auroc in inperiod.items():
                rows.append(
                    {
                        **run,
                        "deploy_year": deploy,
                        "test_year": year,
                        "years_ahead": None if deploy is None else year - deploy,
                        "test_set": "in-period by year",
                        "auroc": auroc,
                    }
                )
        for year, auroc in aurocs["outperiod"].items():
            rows.append(
                {
                    **run,
                    "deploy_year": deploy,
                    "test_year": year,
                    "years_ahead": year - deploy,
                    "test_set": "out-of-period",
                    "auroc": auroc,
                }
            )
    return pd.DataFrame(rows)


def overall_summary(results: pd.DataFrame) -> pd.DataFrame:
    """Mean, std and number of AUROCs by weighting and years ahead.

    Averages over seeds and threshold years; NaN AUROCs (test years with no
    deaths or no survivors) are left out and not counted in ``runs``.
    """
    return (
        results.groupby(["weighting", "years_ahead"])["auroc"]
        .agg(mean="mean", std="std", runs="count")
        .round(3)
        .reset_index()
    )


def weighting_difference(
    results: pd.DataFrame, base: str = "none", other: str = "recency"
) -> pd.DataFrame:
    """Paired AUROC difference ``other - base`` by years after deployment.

    Each pair is the same seed, threshold year and test year, so both models
    are trained on the same patients and tested on the same patients: only
    the weighting differs. ``ci95`` is 1.96 standard errors of the mean
    difference. Empty when one of the two weightings was not run.
    """
    keys = ["seed", "deploy_year", "test_year", "years_ahead"]
    a = results[results["weighting"] == base].set_index(keys)["auroc"]
    b = results[results["weighting"] == other].set_index(keys)["auroc"]
    diff = (b - a).dropna().rename("diff").reset_index()
    if diff.empty:
        return pd.DataFrame()
    table = diff.groupby("years_ahead")["diff"].agg(
        mean="mean", std="std", runs="count"
    )
    table["ci95"] = 1.96 * table["std"] / np.sqrt(table["runs"])
    return table.round(4).reset_index()


def subgroup_summary(results: pd.DataFrame, weighting: str = "none") -> pd.DataFrame:
    """AUROC by subgroup and years after deployment, with the gap to all patients.

    Uses the all-historical rows with ``years_ahead >= 0`` for one weighting.
    ``gap`` is the subgroup's AUROC minus the AUROC of all patients for the
    same model and test year (paired), averaged over those pairs; ``ci95`` is
    1.96 standard errors of that mean. Subgroup cells without an AUROC (too
    few deaths or survivors) are left out and not counted in ``runs``.
    Empty when the results have no subgroups.
    """
    if "subgroup" not in results.columns:
        return pd.DataFrame()
    rows = results[
        (results["regime"] == "all_historical")
        & (results["weighting"] == weighting)
        & (pd.to_numeric(results["years_ahead"]) >= 0)
    ]
    if set(rows["subgroup"].dropna()) <= {"_all"}:
        return pd.DataFrame()
    keys = ["deploy_year", "test_year", "years_ahead"]
    overall = rows[rows["subgroup"] == "_all"].set_index(keys)["auroc"]
    tables = []
    for group, part in rows[rows["subgroup"] != "_all"].groupby("subgroup"):
        auroc = part.set_index(keys)["auroc"].dropna()
        gap = (auroc - overall).dropna().rename("gap").reset_index()
        table = auroc.groupby(level="years_ahead").agg(
            mean="mean", std="std", runs="count"
        )
        stats = gap.groupby("years_ahead")["gap"].agg(["mean", "std", "count"])
        table["gap"] = stats["mean"]
        table["ci95"] = 1.96 * stats["std"] / np.sqrt(stats["count"])
        tables.append(table.reset_index().assign(subgroup=group))
    overall_table = (
        overall.groupby(level="years_ahead")
        .agg(mean="mean", std="std", runs="count")
        .reset_index()
        .assign(subgroup="_all", gap=0.0)
    )
    columns = ["subgroup", "years_ahead", "mean", "std", "runs", "gap", "ci95"]
    return pd.concat([overall_table, *tables], ignore_index=True)[columns].round(4)


def _pyplot() -> ModuleType | None:
    """matplotlib.pyplot without a display, or None if not installed."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is not installed: skipping plots (pip install matplotlib)")
        return None
    plt.rcParams.update(
        {
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": "#e6e6e6",
            "grid.linewidth": 0.8,
        }
    )
    return plt


def _save(plt: ModuleType, fig: Any, path: str) -> str:
    """Saves a figure to ``path``, closes it and returns the path."""
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def plot_overall(plt: ModuleType, summary: pd.DataFrame, path: str) -> str:
    """Mean AUROC by years after deployment, one line per weighting (± 1 std)."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for weighting, part in summary.dropna(subset=["mean"]).groupby("weighting"):
        color = WEIGHTING_COLORS.get(weighting, REFERENCE_COLOR)
        x, m, sd = part["years_ahead"], part["mean"], part["std"].fillna(0)
        ax.fill_between(x, m - sd, m + sd, color=color, alpha=0.12, linewidth=0)
        ax.plot(x, m, color=color, lw=2, marker="o", ms=8, label=weighting)
    ax.set(
        title="AUROC over time (all-historical)",
        xlabel="Years after deployment",
        ylabel="Mean test AUROC (± 1 std)",
    )
    ax.legend(title="weighting", frameon=False)
    return _save(plt, fig, path)


def plot_difference(plt: ModuleType, diff: pd.DataFrame, path: str) -> str:
    """Paired recency − none AUROC difference by years ahead, with 95% CI."""
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.axhline(0, color=REFERENCE_COLOR, lw=1.5, ls="--")
    ax.errorbar(
        diff["years_ahead"],
        diff["mean"],
        yerr=diff["ci95"].fillna(0),
        color=WEIGHTING_COLORS["recency"],
        lw=2,
        marker="o",
        ms=8,
        capsize=4,
    )
    ax.set(
        title="Effect of recency weighting (recency − none, paired)",
        xlabel="Years after deployment",
        ylabel="AUROC difference (95% CI)",
    )
    return _save(plt, fig, path)


def plot_heatmap(
    plt: ModuleType,
    results: pd.DataFrame,
    weighting: str,
    path: str,
    regime: str = "all-historical",
) -> str:
    """Mean AUROC for each threshold year (rows) and test year (columns).

    ``results`` holds the rows of one regime; ``regime`` names it in the title.
    """
    grid = results[results["weighting"] == weighting].pivot_table(
        index="deploy_year", columns="test_year", values="auroc", aggfunc="mean"
    )
    grid.index = grid.index.astype(int)
    grid.columns = grid.columns.astype(int)
    fig, ax = plt.subplots(
        figsize=(1.2 + 0.6 * grid.shape[1], 1.2 + 0.5 * grid.shape[0])
    )
    image = ax.imshow(grid.values, cmap="Blues", aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(grid.shape[1]), grid.columns, rotation=45)
    ax.set_yticks(range(grid.shape[0]), grid.index)
    for i in range(grid.shape[0]):
        for j in range(grid.shape[1]):
            value = grid.values[i, j]
            if not np.isnan(value):
                dark = value > np.nanmean(grid.values)
                ax.text(
                    j,
                    i,
                    f"{value:.2f}",
                    ha="center",
                    va="center",
                    fontsize=8,
                    color="white" if dark else REFERENCE_COLOR,
                )
    ax.set(
        title=f"Mean AUROC, {weighting} weighting ({regime})",
        xlabel="Test year",
        ylabel="Threshold (deployment) year",
    )
    fig.colorbar(image, ax=ax, label="AUROC")
    return _save(plt, fig, path)


def plot_by_test_year(
    plt: ModuleType, results: pd.DataFrame, path: str, n_lines: int = 4
) -> str:
    """AUROC by calendar test year: the all-period model and a few deployments.

    The dashed line is the all-period model on each year's test patients (its
    in-period AUROC by year). Each solid line is one all-historical model (no
    weighting), from its deployment year (in-period test) through every later
    year; ``n_lines`` deployment years are picked evenly, light to dark from
    oldest to newest.
    """
    rows = results[results["weighting"] == "none"]
    all_period = (
        rows[rows["regime"] == "all_period"].groupby("test_year")["auroc"].mean()
    )
    deployed = rows[rows["regime"] == "all_historical"]
    deployed = deployed[pd.to_numeric(deployed["years_ahead"]) >= 0]
    years = sorted(int(y) for y in deployed["deploy_year"].dropna().unique())
    picks = sorted(
        {
            years[round(float(i))]
            for i in np.linspace(
                min(2, len(years) - 1), max(len(years) - 3, 0), n_lines
            )
        }
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(
        all_period.index,
        all_period.values,
        "--",
        color=REFERENCE_COLOR,
        lw=2.5,
        marker="o",
        ms=7,
        label="All-period model (conventional)",
    )
    shades = plt.get_cmap("Blues")(np.linspace(0.45, 0.95, len(picks)))
    for color, deploy in zip(shades, picks):
        line = deployed[deployed["deploy_year"] == deploy].sort_values("test_year")
        ax.plot(
            line["test_year"],
            line["auroc"],
            color=color,
            lw=2,
            marker="o",
            ms=7,
            label=f"Deployed {deploy}",
        )
    ax.set(
        title="AUROC by test year: all-period vs. models deployed over time",
        xlabel="Test year",
        ylabel="Test AUROC",
    )
    ax.legend(frameon=False, fontsize=10, ncol=2)
    return _save(plt, fig, path)


def plot_subgroups(plt: ModuleType, summary: pd.DataFrame, path: str) -> str:
    """AUROC by years after deployment per subgroup (left) and gap (right).

    Left: mean AUROC of all patients (dashed) and of each subgroup. Right:
    each subgroup's paired gap to all patients, with its 95% CI.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.8))
    groups = [g for g in summary["subgroup"].unique() if g != "_all"]
    overall = summary[summary["subgroup"] == "_all"]
    left.plot(
        overall["years_ahead"],
        overall["mean"],
        "--",
        color=REFERENCE_COLOR,
        lw=2.5,
        marker="o",
        ms=7,
        label="All patients",
    )
    right.axhline(0, color=REFERENCE_COLOR, lw=1.5, ls="--")
    for i, group in enumerate(groups):
        part = summary[summary["subgroup"] == group]
        color = SUBGROUP_COLORS[i % len(SUBGROUP_COLORS)]
        left.plot(
            part["years_ahead"],
            part["mean"],
            color=color,
            lw=2,
            marker="o",
            ms=7,
            label=str(group),
        )
        right.errorbar(
            part["years_ahead"] + 0.12 * (i - (len(groups) - 1) / 2),
            part["gap"],
            yerr=part["ci95"].fillna(0),
            color=color,
            lw=2,
            marker="o",
            ms=7,
            capsize=4,
            label=str(group),
        )
    left.set(
        title="AUROC over time by subgroup",
        xlabel="Years after deployment",
        ylabel="Mean test AUROC",
    )
    right.set(
        title="Gap to all patients (paired)",
        xlabel="Years after deployment",
        ylabel="Subgroup − all AUROC (95% CI)",
    )
    left.legend(frameon=False)
    right.legend(frameon=False)
    return _save(plt, fig, path)


def report(results: pd.DataFrame, out: str, plots_dir: str) -> None:
    """Saves and prints the summary tables, then saves the plots.

    Uses the all-historical rows with ``years_ahead >= 0`` of all patients
    (``subgroup == "_all"`` when the results have a ``subgroup`` column).

    Tables, next to ``out``:
        ``<out>_summary.csv``: mean AUROC by weighting and years ahead.
        ``<out>_weighting_difference.csv``: paired recency − none difference
        (when both weightings ran).
        ``<out>_subgroups.csv``: AUROC and gap to all patients by subgroup,
        no weighting (when the results have subgroups).

    Plots, in ``plots_dir``:
        ``auroc_over_time.png``, ``weighting_difference.png``,
        ``heatmap_<weighting>.png`` (all-historical), ``heatmap_sliding_window.png``
        and ``heatmap_all_historical_subsampled.png`` (no weighting, when those
        regimes ran), ``auroc_by_test_year.png`` (when the
        all-period model ran) and ``auroc_by_subgroup.png`` (with subgroups).
    """
    by_subgroup = subgroup_summary(results)
    if "subgroup" in results.columns:  # tables and plots of all patients
        results = results[results["subgroup"].fillna("_all") == "_all"]
    all_results = results
    results = results[results["regime"] == "all_historical"]
    results = results[pd.to_numeric(results["years_ahead"]) >= 0]
    base = os.path.splitext(out)[0]
    saved = []

    summary = overall_summary(results)
    summary.to_csv(base + "_summary.csv", index=False)
    saved.append(base + "_summary.csv")
    print(
        "\nMean AUROC by years after deployment (all-historical):\n"
        + summary.to_string(index=False)
    )

    diff = weighting_difference(results)
    if not diff.empty:
        diff.to_csv(base + "_weighting_difference.csv", index=False)
        saved.append(base + "_weighting_difference.csv")
        print(
            "\nRecency − none AUROC (paired), by years after deployment:\n"
            + diff.to_string(index=False)
        )

    if not by_subgroup.empty:
        by_subgroup.to_csv(base + "_subgroups.csv", index=False)
        saved.append(base + "_subgroups.csv")
        print(
            "\nAUROC by subgroup and years after deployment (all-historical):\n"
            + by_subgroup.to_string(index=False)
        )

    plt = _pyplot()
    if plt is not None and summary["mean"].notna().any():
        os.makedirs(plots_dir, exist_ok=True)
        path = os.path.join(plots_dir, "{}.png").format
        saved.append(plot_overall(plt, summary, path("auroc_over_time")))
        if not diff.empty:
            saved.append(plot_difference(plt, diff, path("weighting_difference")))
        for weighting in sorted(results["weighting"].unique()):
            saved.append(
                plot_heatmap(plt, results, weighting, path(f"heatmap_{weighting}"))
            )
        for regime, name in (
            ("sliding_window", "sliding window"),
            ("all_historical_subsampled", "subsampled"),
        ):
            rows = all_results[
                (all_results["regime"] == regime)
                & (pd.to_numeric(all_results["years_ahead"]) >= 0)
            ]
            if (rows["weighting"] == "none").any():
                saved.append(
                    plot_heatmap(
                        plt, rows, "none", path(f"heatmap_{regime}"), regime=name
                    )
                )
        no_weighting = all_results[all_results["weighting"] == "none"]
        if (no_weighting["regime"] == "all_period").any():
            saved.append(
                plot_by_test_year(plt, all_results, path("auroc_by_test_year"))
            )
        if not by_subgroup.empty:
            saved.append(plot_subgroups(plt, by_subgroup, path("auroc_by_subgroup")))
    for item in saved:
        print(f"Saved {item}")


# ===========================================================================
# Synthetic data
# ===========================================================================
def write_synthetic_mimic(root: str, n_patients: int = 1500, seed: int = 0) -> str:
    """Writes a small fake MIMIC-IV folder with the tables of ``EMDOT_CONFIG``.

    For running the example without MIMIC access; no real patient data. Each
    patient has one admission and one ICU stay. Stays are spread over the
    anchor year groups 2008-2010 to 2020-2022, so ``est_year`` covers ten
    years. Death depends on the SOFA score and the lactate level, and the
    effect of the heart rate changes sign over the years, so models get
    worse as they age, as in the real data.

    Args:
        root: Folder to write ``hosp/``, ``icu/`` and ``derived/`` into.
        n_patients: Number of fake patients.
        seed: Random seed.

    Returns:
        ``root``.
    """
    rng = np.random.default_rng(seed)
    fmt = "%Y-%m-%d %H:%M:%S"
    groups = [f"{y} - {y + 2}" for y in (2008, 2011, 2014, 2017, 2020)]
    tables: dict[str, list[dict[str, Any]]] = {
        name: []
        for name in (
            "patients",
            "admissions",
            "icustays",
            "services",
            "diagnoses_icd",
            "procedures_icd",
            "prescriptions",
            "emar",
            "first_day_vitalsign",
            "first_day_lab",
            "first_day_sofa",
            "first_day_rrt",
        )
    }
    for i in range(n_patients):
        sid, hadm, stay = 10000 + i, 20000 + i, 30000 + i
        group = groups[i % len(groups)]
        anchor_year = 2150 + int(rng.integers(0, 30))
        offset = int(rng.integers(0, 2))  # est_year = group start + 1 + offset
        drift = (i % len(groups) + offset / 2) / (len(groups) - 0.5)  # 0 -> 1
        intime = datetime(anchor_year + offset, int(rng.integers(1, 13)), 5, 10)
        hours = float(rng.uniform(12, 150))
        outtime = intime + timedelta(hours=hours)
        sofa = int(rng.integers(0, 15))
        lactate = float(rng.lognormal(0.5, 0.5))
        heart_rate = float(rng.normal(90, 15))
        logit = (
            -3.2
            + 0.25 * (sofa - 6)
            + 0.8 * (lactate - 1.8)
            + 0.06 * (1 - 2 * drift) * (heart_rate - 90)
        )
        died = rng.random() < 1 / (1 + np.exp(-logit))
        deathtime = outtime - timedelta(minutes=30) if died else None
        admittime = intime - timedelta(hours=4)
        tables["patients"].append(
            {
                "subject_id": sid,
                "gender": rng.choice(["F", "M"]),
                "anchor_age": int(rng.integers(20, 90)),
                "anchor_year": anchor_year,
                "anchor_year_group": group,
                "dod": deathtime.strftime("%Y-%m-%d") if died else None,
            }
        )
        tables["admissions"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "admittime": admittime.strftime(fmt),
                "dischtime": (deathtime or outtime + timedelta(days=3)).strftime(fmt),
                "deathtime": deathtime.strftime(fmt) if died else None,
                "admission_type": rng.choice(["EW EMER.", "URGENT", "ELECTIVE"]),
                "admission_location": "EMERGENCY ROOM",
                "discharge_location": None if died else "HOME",
                "insurance": rng.choice(["Medicare", "Medicaid", "Other"]),
                "language": "English",
                "marital_status": rng.choice(["MARRIED", "SINGLE"]),
                "race": rng.choice(["WHITE", "BLACK", "OTHER"]),
                "edregtime": admittime.strftime(fmt),
                "edouttime": (admittime + timedelta(hours=3)).strftime(fmt),
                "hospital_expire_flag": int(died),
            }
        )
        tables["icustays"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "stay_id": stay,
                "first_careunit": rng.choice(["MICU", "SICU", "CVICU"]),
                "last_careunit": "MICU",
                "intime": intime.strftime(fmt),
                "outtime": outtime.strftime(fmt),
                "los": hours / 24,
            }
        )
        tables["services"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "transfertime": (intime - timedelta(hours=2)).strftime(fmt),
                "prev_service": None,
                "curr_service": rng.choice(["MED", "SURG", "CSURG"]),
            }
        )
        tables["diagnoses_icd"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "seq_num": 1,
                "icd_code": rng.choice(["4280", "I509", "5849"]),
                "icd_version": 9,
            }
        )
        tables["procedures_icd"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "seq_num": 1,
                "chartdate": intime.strftime("%Y-%m-%d"),
                "icd_code": rng.choice(["5491", "3893", "9604"]),
                "icd_version": 9,
            }
        )
        drug = rng.choice(["Heparin", "Insulin", "Propofol"])
        tables["prescriptions"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "pharmacy_id": 900000 + i,
                "drug": drug,
                "gsn": "006522",
                "ndc": 0,
                "starttime": intime.strftime(fmt),
            }
        )
        tables["emar"].append(
            {
                "subject_id": sid,
                "hadm_id": hadm,
                "emar_id": f"e{i}",
                "pharmacy_id": 900000 + i,
                "charttime": (intime + timedelta(hours=2)).strftime(fmt),
                "medication": drug,
                "event_txt": "Administered",
            }
        )
        ids = {"subject_id": sid, "stay_id": stay}
        vitals = {c: heart_rate + rng.normal(0, 5) for c in VITAL_COLUMNS}
        labs = {
            c: float(rng.lognormal(0.3, 0.4)) if rng.random() < 0.6 else None
            for c in LAB_COLUMNS
        }
        labs.update({"bun_min": 10 + 3 * lactate, "bun_max": 12 + 4 * lactate})
        sofa_parts = {c: int(rng.integers(0, 4)) for c in SOFA_COLUMNS}
        sofa_parts["sofa"] = sofa
        tables["first_day_vitalsign"].append({**ids, **vitals})
        tables["first_day_lab"].append({**ids, **labs})
        tables["first_day_sofa"].append({**ids, **sofa_parts})
        tables["first_day_rrt"].append(
            {**ids, **{c: int(rng.random() < 0.05) for c in RRT_COLUMNS}}
        )
    folders = {"icustays": "icu", "first_day_": "derived"}
    for name, rows in tables.items():
        folder = next((f for k, f in folders.items() if name.startswith(k)), "hosp")
        os.makedirs(os.path.join(root, folder), exist_ok=True)
        if folder == "derived":
            pd.DataFrame(rows).to_parquet(
                os.path.join(root, folder, f"{name}.parquet"), index=False
            )
        else:
            pd.DataFrame(rows).to_csv(
                os.path.join(root, folder, f"{name}.csv.gz"), index=False
            )
    return root


# ===========================================================================
# Main
# ===========================================================================
def parse_args() -> argparse.Namespace:
    """Reads the command-line options (see the module docstring for usage)."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--root", default=None, help="folder with hosp/, icu/ and derived/"
    )
    parser.add_argument(
        "--cache-dir",
        default=None,
        help="PyHealth cache, inside storage approved for MIMIC data",
    )
    parser.add_argument(
        "--dev", action="store_true", help="small sample first; remove for the full run"
    )
    parser.add_argument(
        "--synthetic",
        action="store_true",
        help="run on fake data in a temporary folder (no MIMIC access needed)",
    )
    parser.add_argument("--out", default="emdot_results.csv")
    parser.add_argument("--plots-dir", default="emdot_plots")
    parser.add_argument(
        "--report-from",
        default=None,
        metavar="CSV",
        help="rebuild the report from a saved results CSV, then stop",
    )
    parser.add_argument(
        "--check-loss",
        action="store_true",
        help="check the weighted loss on one batch, then stop",
    )
    parser.add_argument(
        "--show-weights",
        type=int,
        default=None,
        metavar="YEAR",
        help="print patients and weight per year up to YEAR, then stop",
    )
    args = parser.parse_args()
    if args.root is None and args.report_from is None and not args.synthetic:
        parser.error("--root is required (or use --synthetic or --report-from)")
    return args


if __name__ == "__main__":
    args = parse_args()

    # Report only: tables and plots from a saved results CSV, no training
    if args.report_from is not None:
        report(pd.read_csv(args.report_from), args.report_from, args.plots_dir)
        raise SystemExit(0)

    # Synthetic data: write fake MIMIC-IV tables and the PyHealth cache to a
    # temporary folder, deleted when the script ends
    synthetic_dir = None
    if args.synthetic:
        synthetic_dir = tempfile.TemporaryDirectory(prefix="emdot_synthetic_")
        args.root = write_synthetic_mimic(os.path.join(synthetic_dir.name, "mimic"))
        args.cache_dir = os.path.join(synthetic_dir.name, "cache")
        print(f"Synthetic MIMIC-IV data written to {args.root}")

    # Experiment settings, passed to the experiment functions (EMDOTConfig)
    config = EMDOTConfig(
        train_frac=0.5,  # in-period split: training / validation / test
        valid_frac=0.25,
        inperiod_test_frac=0.25,
        window_size=4,  # years in the sliding window
        epochs=50,
        patience=10,
        batch_size=256,  # mini-batches: many model updates per epoch
        half_life=4.0,  # recency weights halve every 4 years
        min_deaths=1 if args.dev else 10,  # per group, for a subgroup AUROC
    )
    if args.synthetic:  # small data: fewer epochs, smaller groups allowed
        config = replace(config, epochs=10, patience=3, min_deaths=1)
    weightings = ["none", "recency"]  # each one runs the whole pipeline once
    subgroup = "gender"  # e.g. "gender" to also score the models per subgroup
    subgroup_num_threshold = None
    run_seed = 6250

    dataset = MIMIC4EHRDataset(
        root=args.root,
        tables=EMDOT_TABLES,
        config_path=EMDOT_CONFIG,
        cache_dir=args.cache_dir,
        dev=args.dev,  # small sample first; remove for the full run
    )

    # First set_task: To get feature_spec and select_features dictionary
    ds_sd = dataset.set_task(InICUMortalityEMDOTMIMIC4())
    records = [s["record"] for s in ds_sd]
    spec, sel_dict = select_features(records)

    # Dataset summary
    selection, by_year = cohort_summary(records)
    print(selection)
    print(by_year)

    # Checks of the sample weighting only
    if args.check_loss or args.show_weights is not None:
        flat = flatten_records(ds_sd, None, None, spec)["_all"]
        if args.check_loss:
            check_weighted_loss(
                flat, max(r["est_year"] for r in flat), config.half_life
            )
        if args.show_weights is not None:
            year = args.show_weights
            weighted = add_inperiod_weights(flat, year, "recency", config.half_life)
            print(f"\nRecency weights of in-period patients, threshold year {year}:")
            print(weight_report([r for r in weighted if r["est_year"] <= year]))
        raise SystemExit(0)

    # Run the EMDOT pipeline, once per weighting
    tables = []
    for weighting in weightings:
        print(f"\n===== weighting: {weighting} =====")
        res = get_emdot_results(
            sd_posttask=ds_sd,
            subgroup_as=subgroup,
            subgroup_numeric_threshold=subgroup_num_threshold,
            spec=spec,
            seed=run_seed,
            config=replace(config, weighting=weighting),
        )
        for group, group_res in res.items():
            # res is a dictionary of key = subgroup, value = AUROC values
            # organized by regime type.
            allperiod_res = group_res["allperiod_res"]
            allhist_res = group_res["allhist_res"]
            allhistsub_res = group_res["allhistsub_res"]
            sw_res = group_res["sw_res"]
            group_tables = [
                results_table(regime_res, regime, weighting, run_seed)
                for regime, regime_res in (
                    ("all_historical", allhist_res),
                    ("all_historical_subsampled", allhistsub_res),
                    ("sliding_window", sw_res),
                )
            ]
            group_tables.append(
                results_table({None: allperiod_res}, "all_period", weighting, run_seed)
            )
            tables += [t.assign(subgroup=group) for t in group_tables]

    results = pd.concat(tables, ignore_index=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    results.to_csv(args.out, index=False)
    print(f"\nSaved {len(results)} rows to {args.out}")
    report(results, args.out, args.plots_dir)

    if synthetic_dir is not None:
        synthetic_dir.cleanup()  # remove the fake data and its cache