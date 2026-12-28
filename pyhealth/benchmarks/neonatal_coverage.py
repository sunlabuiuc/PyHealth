"""Local coverage audit for RQ6 neonatal phototherapy. Zhaojie Chai (@ZhaojieC).

Chang et al., Pediatrics 2017, doi:10.1542/peds.2016-2896 evaluated rebound
within 72 hours of stopping phototherapy. Here we only count measurement
availability. A repeat test cannot establish a clinical outcome.
"""

from collections import defaultdict
from collections.abc import Iterable
from math import isfinite
from numbers import Real
from typing import NamedTuple


class NeonatalStay(NamedTuple):
    """One prespecified index NICU stay per infant, in admission-relative seconds.

    The caller verifies the neonatal population before selecting the first stay.
    Keep the admission discharge time separate from the end of the ICU stay.

    Examples:
        >>> NeonatalStay("infant", "admission", 0, 900, 1800).discharge
        1800
    """

    infant: str
    admission: str
    icu_start: int
    icu_end: int
    discharge: int


def _time(t):
    if type(t) is not int or t < 0:
        raise ValueError("Use nonnegative integer seconds from admission")
    return t


def _key(infant, admission):
    if not all(isinstance(s, str) and s.strip() for s in (infant, admission)):
        raise ValueError("Missing infant or admission key")
    return infant, admission


def neonatal_coverage(
    stays: Iterable[NeonatalStay],
    courses: Iterable[tuple[str, str, int, int | None]],
    serum: Iterable[tuple[str, str, int, float]],
) -> dict[str, int]:
    """Count infants with timed phototherapy and total serum bilirubin (TSB).

    Pass locally validated courses as (infant, admission, start, stop), with
    None for unknown stop. Supply TSB only as (infant, admission, time, mg/dL).
    Use seconds from admission for all times. Resolve item codes and units
    upstream. Exclude non-serum and non-total analytes before this call.

    The first recorded course must start in the index ICU stay and end by ICU
    exit. Exact duplicates collapse. Ambiguous stop times and overlapping
    courses cannot define an index. Follow-up can extend past ICU exit, but
    ends at discharge and excludes the next course's start and later times.
    Only the first admission supplied for each infant is allowed.

    Counts stay local pending disclosure review. No outcomes, clinical cutoffs,
    minimum sample size or score eligibility are inferred here.

    Examples:
        >>> cohort = [NeonatalStay("a", "h", 0, 1200, 2400)]
        >>> therapy = [("a", "h", 10, 900)]
        >>> tests = [("a", "h", 900, 1.0), ("a", "h", 1800, 2.0)]
        >>> neonatal_coverage(cohort, therapy, tests)["both_windows"]
        1
    """
    index = {}
    seen = set()
    for stay in stays:
        key = _key(stay.infant, stay.admission)
        if stay.infant in seen:
            raise ValueError("Supply one index stay per infant")
        seen.add(stay.infant)
        if not (_time(stay.icu_start) < _time(stay.icu_end) <= _time(stay.discharge)):
            raise ValueError("Invalid ICU or discharge interval")
        index[key] = stay
    therapy = defaultdict(set)
    for infant, adm, start, stop in courses:
        key = _key(infant, adm)
        if key not in index:
            continue
        if _time(start) >= index[key].discharge:
            raise ValueError("Course starts outside admission")
        if stop is not None and not (start < _time(stop) <= index[key].discharge):
            raise ValueError("Invalid course stop")
        therapy[key].add((start, stop))
    labs = defaultdict(set)
    for infant, adm, t, value in serum:
        key = _key(infant, adm)
        if key not in index:
            continue
        if (
            not isinstance(value, Real)
            or isinstance(value, bool)
            or not isfinite(value)
            or value <= 0
        ):
            raise ValueError("Expected a finite positive TSB measurement")
        if _time(t) <= index[key].discharge:
            labs[key].add(t)
    counts = {
        "infants": len(index),
        "recorded_course": len(therapy),
        "index_course": 0,
        "on_therapy": 0,
        "follow_up": 0,
        "both_windows": 0,
    }
    for key, events in therapy.items():
        stay = index[key]
        first, *later = sorted(events, key=lambda event: event[0])
        start, stop = first
        if stop is None or not (stay.icu_start <= start < stop <= stay.icu_end):
            continue
        if later and later[0][0] <= stop:
            continue
        counts["index_course"] += 1
        before = any(start <= t <= stop for t in labs[key])
        after = any(
            stop < t <= stop + 72 * 3600 and (not later or t < later[0][0])
            for t in labs[key]
        )
        counts["on_therapy"] += int(before)
        counts["follow_up"] += int(after)
        counts["both_windows"] += int(before and after)
    return counts
