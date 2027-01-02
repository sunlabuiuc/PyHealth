"""MMASH wearable dataset (PhysioNet, ODbL v1.0)."""

from pathlib import Path

import pandas as pd

from .base_dataset import BaseDataset

# MMASH has no calendar dates, so day 1 is anchored to a placeholder.
BASE_DATE = pd.Timestamp("2000-01-01")
# user_8 and user_9 record the second day as -29.
DAY_OFFSETS = {1: 0, 2: 1, -29: 1}


def build_timestamps(day: pd.Series, time: pd.Series) -> pd.Series:
    """Combines MMASH day numbers and clock times into timestamps.

    Examples:
        >>> build_timestamps(df["day"], df["time"])  # doctest: +SKIP
    """
    offsets = day.map(DAY_OFFSETS)
    if offsets.isna().any():
        bad = day[offsets.isna()].unique().tolist()
        raise ValueError(f"Unexpected day values: {bad}")
    return (
        BASE_DATE
        + pd.to_timedelta(offsets, unit="D")
        + pd.to_timedelta(time)
    )


# Heart rates outside this range are treated as sensor errors.
HR_MIN, HR_MAX = 30, 220


def load_actigraph(path) -> pd.DataFrame:
    """Loads and cleans one participant's Actigraph.csv.

    Examples:
        >>> load_actigraph("user_1/Actigraph.csv")  # doctest: +SKIP
    """
    df = pd.read_csv(path)
    heart_rate = df["HR"].where(df["HR"].between(HR_MIN, HR_MAX))
    result = pd.DataFrame(
        {
            "timestamp": build_timestamps(df["day"], df["time"]),
            "heart_rate": heart_rate,
            "steps": df["Steps"],
            "vector_magnitude": df["Vector Magnitude"],
        }
    )
    return result.sort_values("timestamp").reset_index(drop=True)


def load_sleep(path) -> dict:
    """Summarizes one participant's sleep.csv into a single record.

    Returns None if the file has no sleep rows.

    Examples:
        >>> load_sleep("user_1/sleep.csv")  # doctest: +SKIP
    """
    df = pd.read_csv(path)
    if df.empty:
        return None
    # Onset times are HH:MM, so add seconds before parsing.
    onset = build_timestamps(df["Onset Date"], df["Onset Time"] + ":00")
    in_bed = df["Total Minutes in Bed"].sum()
    asleep = df["Total Sleep Time (TST)"].sum()
    return {
        "onset": onset.min(),
        "sleep_minutes": int(asleep),
        "efficiency": float(100 * asleep / in_bed),
    }



class MMASHDataset(BaseDataset):
    """MMASH: 24 hours of wearable data for 22 healthy young men.

    Data: https://physionet.org/content/mmash/
    (ODbL v1.0, open access, no account needed).
    Paper: Rossi et al. (2020), https://doi.org/10.3390/data5040091

    Note:
        Every load rewrites ``mmash-actigraph.csv`` and
        ``mmash-sleep.csv`` in ``root``, so ``root`` must be writable.

    Args:
        root: The ``DataPaper`` folder that holds ``user_1`` ... ``user_22``.
        **kwargs: Passed on to BaseDataset.

    Examples:
        >>> dataset = MMASHDataset(root="DataPaper")  # doctest: +SKIP
    """

    def __init__(self, root: str, **kwargs) -> None:
        self.prepare_metadata(root)
        config_path = Path(__file__).parent / "configs" / "mmash.yaml"
        super().__init__(
            root=root,
            tables=["actigraph", "sleep"],
            dataset_name="mmash",
            config_path=str(config_path),
            **kwargs,
        )

    @staticmethod
    def prepare_metadata(root: str) -> None:
        """Combines the per-participant files into one CSV per table."""
        users = sorted(p for p in Path(root).glob("user_*") if p.is_dir())
        if not users:
            raise FileNotFoundError(f"No user_* folders found in {root}")
        actigraph, sleep = [], []
        for user in users:
            frame = load_actigraph(user / "Actigraph.csv")
            frame.insert(0, "patient_id", user.name)
            actigraph.append(frame)
            record = load_sleep(user / "sleep.csv")
            if record is not None:
                sleep.append({"patient_id": user.name, **record})
        columns = ["patient_id", "onset", "sleep_minutes", "efficiency"]
        pd.concat(actigraph).to_csv(
            Path(root) / "mmash-actigraph.csv",
            index=False,
            date_format="%Y-%m-%d %H:%M:%S",
        )
        pd.DataFrame(sleep, columns=columns).to_csv(
            Path(root) / "mmash-sleep.csv",
            index=False,
            date_format="%Y-%m-%d %H:%M:%S",
        )
