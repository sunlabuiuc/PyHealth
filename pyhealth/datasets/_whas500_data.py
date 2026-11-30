# Contributors: Ojan Salemi (osalemi3), Zixuan Chai (zchai36)
# Paper: Distributionally Robust Learning in Survival Analysis (CHIL 2025)
# Paper URL: https://arxiv.org/abs/2506.01348

"""CSV preparation and validation for the WHAS500 survival benchmark."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

# Continuous features first, then the binary features, each in alphabetical
# order. This matches the ordering used by the paper's WHAS500 experiments.
CONTINUOUS_FEATURES = ("age", "bmi", "diasbp", "hr", "los", "sysbp")
BINARY_FEATURES = ("afb", "av3", "chf", "cvd", "gender", "miord", "mitype", "sho")
FEATURE_NAMES = CONTINUOUS_FEATURES + BINARY_FEATURES
REQUIRED_COLUMNS = ("patient_id", "index_date", *FEATURE_NAMES, "duration", "event")
CSV_FILENAME = "whas500.csv"
INDEX_DATE = "2000-01-01 00:00:00"


def validate_whas500_frame(frame: pd.DataFrame) -> None:
    """Check the canonical one-row-per-patient CSV before PyHealth ingestion.

    Args:
        frame: DataFrame with columns defined by REQUIRED_COLUMNS. Time is
            measured in days; event=1 denotes observed death and event=0
            denotes right censoring. Binary predictors use the codes 0/1.

    Raises:
        ValueError: For missing columns, invalid IDs, or invalid numeric data.
    """
    missing = set(REQUIRED_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"WHAS500 CSV is missing columns: {sorted(missing)}")
    ids = frame["patient_id"]
    if frame.empty or ids.isna().any():
        raise ValueError("WHAS500 CSV must contain nonempty patient identifiers")
    ids = ids.astype(str)
    if ids.duplicated().any() or ids.str.strip().eq("").any():
        raise ValueError("patient_id must be nonempty and unique")
    try:
        stamps = pd.to_datetime(frame["index_date"], format="%Y-%m-%d %H:%M:%S")
        values = frame.loc[:, [*FEATURE_NAMES, "duration", "event"]].to_numpy(
            dtype=np.float64
        )
    except (TypeError, ValueError) as exc:
        raise ValueError("invalid WHAS500 numeric field or index timestamp") from exc
    if stamps.isna().any() or not np.isfinite(values).all():
        raise ValueError("WHAS500 fields must be finite and timestamps nonmissing")
    if not (values[:, -2] > 0).all():
        raise ValueError("duration must be strictly positive")
    binary = frame.loc[:, [*BINARY_FEATURES, "event"]].to_numpy(dtype=np.float64)
    if not np.isin(binary, (0.0, 1.0)).all():
        raise ValueError("the binary covariates and event must be coded as 0 or 1")


def validate_whas500_csv(path: str | Path) -> pd.DataFrame:
    """Read a canonical WHAS500 CSV and validate its rows and schema."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(
            f"Missing {file_path}. Run prepare_whas500_csv(root) or provide "
            "a canonical whas500.csv."
        )
    frame = pd.read_csv(file_path, dtype={"patient_id": str})
    validate_whas500_frame(frame)
    return frame


def write_whas500_csv(
    root: str | Path,
    features: pd.DataFrame,
    duration: Any,
    event: Any,
) -> Path:
    """Create the canonical on-disk table without overwriting an existing file.

    Args:
        root: Output directory (created if needed).
        features: DataFrame with the 14 WHAS500 covariates, by name.
        duration: Follow-up time in days, one per row.
        event: Binary event indicator, one per row.

    Returns:
        Path to whas500.csv, ready for WHAS500Dataset.

    The identifier and index timestamp are synthetic structural fields; the
    source data do not expose actual admission dates or identity in this API.
    """
    root = Path(root)
    path = root / CSV_FILENAME
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite {path}")
    df = features.copy()
    df.columns = [str(name).lower() for name in df.columns]
    if df.columns.duplicated().any():
        raise ValueError("feature names must be unique")
    missing = set(FEATURE_NAMES) - set(df.columns)
    if missing:
        raise ValueError(f"Missing WHAS500 covariates: {sorted(missing)}")
    df = df.loc[:, list(FEATURE_NAMES)].astype(np.float64).reset_index(drop=True)
    times = np.asarray(duration, dtype=np.float64).reshape(-1)
    events = np.asarray(event, dtype=np.float64).reshape(-1)
    if len(df) != len(times) or len(df) != len(events):
        raise ValueError("covariates, duration, and event must have equal lengths")
    df.insert(0, "index_date", INDEX_DATE)
    df.insert(0, "patient_id", [f"whas-{i:04d}" for i in range(len(df))])
    df["duration"] = times
    df["event"] = events
    validate_whas500_frame(df)
    for name in (*BINARY_FEATURES, "event"):
        df[name] = df[name].astype(int)
    root.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against a concurrent writer.
    df.to_csv(path, index=False, mode="x")
    return path


def prepare_whas500_csv(root: str | Path) -> Path:
    """Prepare WHAS500 from the public data bundled with scikit-survival.

    Args:
        root: Directory in which to create whas500.csv.

    Returns:
        Path to the validated existing or newly created CSV. The optional
        scikit-survival dependency is needed only for initial preparation.
    """
    path = Path(root) / CSV_FILENAME
    if path.exists():
        validate_whas500_csv(path)
        return path
    try:
        from sksurv.datasets import load_whas500
    except ImportError as exc:
        raise ImportError(
            "Install scikit-survival to prepare the public WHAS500 data."
        ) from exc
    x, y = load_whas500()
    return write_whas500_csv(root, x, y["lenfol"], y["fstat"])


def synthetic_whas500(
    n: int = 120, seed: int = 2026
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Generate entirely synthetic covariates and right-censored outcomes.

    This is a deterministic software demonstration, not simulated evidence
    about the real WHAS500 study or patients.

    Args:
        n: Number of artificial patients (at least two).
        seed: Random generator seed.

    Returns:
        Covariate DataFrame, strictly positive times in days, and event flags.
    """
    if n < 2:
        raise ValueError("synthetic data need at least two patients")
    rng = np.random.default_rng(seed)
    values: dict[str, np.ndarray] = {
        "age": rng.normal(68, 13, n).clip(30, 100),
        "bmi": rng.normal(27, 5, n).clip(14, 50),
        "diasbp": rng.normal(79, 18, n).clip(35, 150),
        "hr": rng.normal(85, 18, n).clip(35, 180),
        "los": rng.lognormal(1.4, 0.55, n).clip(1, 40),
        "sysbp": rng.normal(143, 28, n).clip(65, 230),
    }
    probabilities = (0.25, 0.3, 0.35, 0.4, 0.5, 0.4, 0.6, 0.25)
    for name, probability in zip(BINARY_FEATURES, probabilities):
        values[name] = rng.binomial(1, probability, n).astype(float)
    x = pd.DataFrame(values, columns=list(FEATURE_NAMES))
    # Independent censoring with an underlying log-linear event hazard.
    log_risk = (
        0.6 * (x["age"].to_numpy() - 68) / 13
        + 0.35 * (x["hr"].to_numpy() - 85) / 18
        - 0.3 * (x["sysbp"].to_numpy() - 143) / 28
        + 0.55 * x["chf"].to_numpy()
    )
    event_time = rng.exponential(1100 * np.exp(-log_risk))
    censor_time = rng.uniform(180, 2200, n)
    duration = np.maximum(1, np.ceil(np.minimum(event_time, censor_time)))
    event = event_time <= censor_time
    return x, duration, event
