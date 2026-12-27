"""Life-sustaining therapy periods on eICU-CRD, for ICU acuity prediction.

The eICU side of the APRICOT-M prediction setting (Contreras et al.,
"Real-time prediction of intensive care unit patient acuity and therapy
requirements using state-space modelling", Nature Communications 16, 7315
(2025), https://doi.org/10.1038/s41467-025-62121-1), following
:class:`~pyhealth.tasks.ICUAcuityMIMIC4`. eICU has no table of therapy start
and end times, so the periods are derived from charted observations.

This is a clean reimplementation. The authors' code
(https://github.com/iheallab/apricotM) is GPL-3.0, so no code was copied; it
was only read to confirm which eICU records mark each therapy.
"""

from __future__ import annotations

from collections.abc import Iterable

# A gap of a day or more between vasopressor records starts a new period.
VASOPRESSOR_GAP_MINUTES = 24 * 60


def observation_periods(
    offsets: Iterable[float], max_gap: float
) -> list[tuple[float, float]]:
    """Groups charted times into periods of use.

    Consecutive observations belong to one period when they are less than
    ``max_gap`` apart; a period runs from its first to its last observation.

    Args:
        offsets: Times of the observations, in minutes since ICU admission.
        max_gap: Smallest gap, in minutes, that separates two periods.

    Returns:
        ``(start, end)`` per period, in time order. A lone observation gives
        a period with ``start == end``.

    Examples:
        >>> observation_periods([0, 60, 3000, 120], max_gap=1440)
        [(0, 120), (3000, 3000)]
    """
    periods: list[tuple[float, float]] = []
    for offset in sorted(offsets):
        if periods and offset - periods[-1][1] < max_gap:
            periods[-1] = (periods[-1][0], offset)
        else:
            periods.append((offset, offset))
    return periods


def state_periods(
    observations: Iterable[tuple[float, bool]],
) -> list[tuple[float, float]]:
    """Periods in which a charted on/off state is on.

    A period starts at the first "on" observation and ends at the next "off"
    one, or at the last observation when the state is never charted off.
    Where both are charted at the same time, "on" wins.

    Args:
        observations: ``(offset, on)`` pairs, offsets in minutes since ICU
            admission.

    Returns:
        ``(start, end)`` per period, in time order.

    Examples:
        Ventilator settings at 0 and 60, extubated at 90, settings at 300:

        >>> state_periods([(0, True), (60, True), (90, False), (300, True)])
        [(0, 90), (300, 300)]
    """
    states: dict[float, bool] = {}
    for offset, on in observations:
        states[offset] = states.get(offset, False) or on
    periods: list[tuple[float, float]] = []
    start = None
    for offset in sorted(states):
        if states[offset] and start is None:
            start = offset
        elif not states[offset] and start is not None:
            periods.append((start, offset))
            start = None
    if start is not None:
        periods.append((start, max(states)))
    return periods
