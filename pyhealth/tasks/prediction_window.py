# Contributor: KrysT4L75
"""Landmark prediction with separate observation, lead and outcome intervals."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, ClassVar

import numpy as np
import polars as pl

from .base_task import BaseTask


@dataclass(frozen=True)
class PredictionWindow:
    """Timing and eligibility for predicting a first recorded event.

    Observe [t - lookback, t), wait for a lead interval, then predict in
    (t + lead, t + lead + horizon]. An earlier event, including one at t,
    removes the patient from the risk set. A negative needs full follow-up.

    Args:
        lookback: Amount of history available at the landmark.
        horizon: Width of the outcome interval.
        lead: Minimum time from prediction to the outcome.

    Examples:
        >>> from datetime import datetime, timedelta
        >>> hour = timedelta(hours=1)
        >>> w = PredictionWindow(6 * hour, 4 * hour, lead=hour)
        >>> t = datetime(2000, 1, 1, 12)
        >>> w.label(t, t + 2 * hour, t + 3 * hour)
        1
        >>> w.label(t, None, t + 3 * hour) is None
        True
    """

    lookback: timedelta
    horizon: timedelta
    lead: timedelta = timedelta(0)

    def __post_init__(self) -> None:
        if min(self.lookback, self.horizon) <= timedelta(0) or self.lead < timedelta(0):
            raise ValueError("lookback and horizon must be positive, lead nonnegative")

    def observes(
        self, index: datetime, measured: datetime, available: datetime | None
    ) -> bool:
        """Both measurement and availability must precede prediction."""
        return (
            index - self.lookback <= measured < index
            and available is not None
            and available < index
        )

    def label(
        self, index: datetime, first_event: datetime | None, observed_until: datetime
    ) -> int | None:
        """Return one for an incident event, zero for a control or None to omit."""
        start = index + self.lead
        end = start + self.horizon
        if first_event is not None:
            if first_event <= start:
                return None
            if first_event <= min(end, observed_until):
                return 1
        return 0 if observed_until >= end else None


def _date(value: Any) -> datetime | None:
    """MIMIC attributes can be strings (CSV) or typed timestamps."""
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        try:
            return datetime.fromisoformat(value)
        except ValueError:
            return None
    return None


def _views(names: tuple[str, ...]) -> dict[str, dict[str, Any]]:
    """All layouts process the same time bins. Fit statistics on training only."""
    level = {
        "ordering": "series",
        "values": [len(names)],
        "impute": [
            {"method": "forward_fill"},
            {"method": "mean", "by_dims": ()},
            {"method": "zero"},
        ],
        "normalize": {"method": "zscore"},
        "missing_indicator": True,
    }
    return {
        "jagged": {"dynamic": ("jagged", {"levels": [level]})},
        "dense": {"dynamic": ("dense_series", {"forward_fill": True})},
        "tabular": {"dynamic": ("tabular_series", {"forward_fill": True})},
        "events": {
            "dynamic": (
                "event_stream",
                {"names": list(names), "codes": {k: f"RQ7/{k}" for k in names}},
            )
        },
    }


class _WindowTask(BaseTask):
    """Shared numeric series for first-event tasks. Time is in hours."""

    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}
    features: tuple[str, ...]
    history_tables: tuple[str, ...]
    measurement_items: ClassVar[dict[str, tuple[str, ...]]]

    def pre_filter(self, df: pl.LazyFrame) -> pl.LazyFrame:
        """Discard unrelated ICU chart and lab rows before building patients."""
        columns = df.collect_schema().names()
        keep = pl.col("event_type").is_in(self.history_tables)
        for table, items in self.measurement_items.items():
            item = f"{table}/itemid"
            if item in columns:
                keep |= (pl.col("event_type") == table) & pl.col(item).cast(
                    pl.String
                ).is_in(items)
        return df.filter(keep)

    def __init__(
        self,
        window: PredictionWindow,
        bins: int,
        *,
        view=None,
        model=None,
        view_overrides=None,
    ):
        if not isinstance(bins, int) or bins <= 0:
            raise ValueError("bins must be a positive integer")
        self.window = window
        self.bins = bins
        # Use native view selection once #1590 lands. On earlier PyHealth
        # versions only the jagged processor is available.
        if hasattr(BaseTask, "views"):
            super().__init__(view=view, model=model, view_overrides=view_overrides)
        else:
            if view not in (None, "jagged") or model is not None or view_overrides:
                raise ValueError("This PyHealth version only supports view='jagged'")
            super().__init__()
            self.input_schema = self.views["jagged"]
            self.view = "jagged"

    def _sample(self, patient_id, record_id, index, label, measurements):
        """Bin by measurement time, after checking when results became available."""
        shape = self.bins, len(self.features)
        sums = np.zeros(shape)
        counts = np.zeros(shape, dtype=int)
        start = index - self.window.lookback
        for when, available, key, value in measurements:
            if not self.window.observes(index, when, available):
                continue
            row = (when - start) * self.bins // self.window.lookback
            col = self.features.index(key)
            sums[row, col] += value
            counts[row, col] += 1
        if not counts.any():
            return None

        values = np.full(shape, np.nan)
        np.divide(sums, counts, out=values, where=counts > 0)
        hours = self.window.lookback.total_seconds() / 3600
        return {
            "patient_id": patient_id,
            "record_id": str(record_id),
            "index_time": index.isoformat(),
            "dynamic": {
                "time": (np.arange(self.bins) * hours / self.bins).tolist(),
                "values": values,
            },
            "label": label,
        }


def _measurements(
    patient, table, items, *, admission=None, stay=None, admission_starts=None
):
    """Read only the requested items and drop results with unknown times."""
    frame = patient.get_events(event_type=table, return_df=True)
    if frame.is_empty():
        return
    cols = ["itemid", "valuenum", "storetime", "hadm_id"]
    if f"{table}/storetime" not in frame.columns:
        raise ValueError(f"Include storetime in the {table} table configuration")
    condition = pl.col(f"{table}/itemid").cast(pl.String).is_in(list(items))
    for field, key in (("hadm_id", admission), ("stay_id", stay)):
        if key is not None:
            condition &= pl.col(f"{table}/{field}").cast(pl.String) == str(key)
    rows = frame.filter(condition).select("timestamp", *[f"{table}/{c}" for c in cols])
    for when, item, raw, stored, hadm in rows.iter_rows():
        if when is None:
            continue
        # Outpatient labs can lack a hospital admission. For linked labs
        # also check the admission clock, even when charttime was backdated.
        if admission_starts is not None and hadm is not None:
            start = admission_starts.get(str(hadm))
            if start is None or when < start:
                continue
        try:
            value = float(raw)
        except (ValueError, TypeError):
            continue
        if np.isfinite(value):
            yield when, _date(stored), items[str(item)], value
