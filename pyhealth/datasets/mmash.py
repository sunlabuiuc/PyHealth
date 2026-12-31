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


# Heart rates outside this range are treated as sensor errors.
HR_MIN, HR_MAX = 30, 220


def load_actigraph(path) -> pd.DataFrame:
    """Loads and cleans one participant's Actigraph.csv."""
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
