"""MMASH wearable dataset (PhysioNet, ODbL v1.0)."""

import pandas as pd

# MMASH has no calendar dates, so day 1 is anchored to a placeholder.
BASE_DATE = pd.Timestamp("2000-01-01")
# user_8 and user_9 record the second day as -29.
DAY_OFFSETS = {1: 0, 2: 1, -29: 1}


def build_timestamps(day: pd.Series, time: pd.Series) -> pd.Series:
    """Combines MMASH day numbers and clock times into timestamps."""
    offsets = day.map(DAY_OFFSETS)
    if offsets.isna().any():
        bad = day[offsets.isna()].unique().tolist()
        raise ValueError(f"Unexpected day values: {bad}")
    return (
        BASE_DATE
        + pd.to_timedelta(offsets, unit="D")
        + pd.to_timedelta(time)
    )
