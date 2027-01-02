"""Rolling underfeeding targets for the NutriSighT research benchmark.

Reference: https://doi.org/10.1038/s41467-025-66200-1
Paper: Jangda, Patel, Vaid, et al. "NutriSighT: Interpretable Transformer
Model for Dynamic Prediction of Underfeeding Enteral Nutrition in
Mechanically Ventilated Patients." Nature Communications 16, 11189 (2025).
Upstream code: https://github.com/mjangda3/NutriSighT

Note: this module currently provides the rolling underfeeding target
helper only. It does not yet include the NutriSighT transformer model or
the MIMIC-IV and AmsterdamUMCdb task wiring described in the paper.
"""

from collections.abc import Mapping
from math import isfinite


def rolling_targets(
    daily_intake_kcal: Mapping[int, float],
    daily_requirement_kcal: float,
    *,
    last_complete_day: int,
    observed_bins: int,
) -> list[tuple[int | None, ...]]:
    """Return targets for days 3–7 in 36 rows of four-hour input bins.

    Each daily intake is the combined energy from enteral feeding and propofol.
    Days are relative to the start of mechanical ventilation. The caller
    provides a precomputed daily requirement, the last uncensored outcome day
    (the day before extubation, death, or ICU exit, capped at day 7), and the
    number of consecutive available input bins from bin zero.
    A missing daily total is unknown. An explicit zero is a known outcome.
    ``None`` masks unknown, censored, and non-future outcomes.

    Examples:
        >>> targets = rolling_targets(
        ...     {3: 600, 4: 700}, 1000, last_complete_day=4, observed_bins=24
        ... )
        >>> targets[0]
        (1, 0, None, None, None)
        >>> targets[12]
        (None, 0, None, None, None)
    """
    if not isfinite(daily_requirement_kcal) or daily_requirement_kcal <= 0:
        raise ValueError("Daily caloric requirement must be positive and finite")
    if not 0 <= observed_bins <= 36 or not 0 <= last_complete_day <= 7:
        raise ValueError("Invalid observation or outcome limit")

    daily_targets = {}
    for day in range(3, last_complete_day + 1):
        intake = daily_intake_kcal.get(day)
        if intake is None:
            continue
        if not isfinite(intake) or intake < 0:
            raise ValueError(f"Invalid caloric intake for day {day}")
        daily_targets[day] = int(10 * intake < 7 * daily_requirement_kcal)

    return [
        tuple(
            daily_targets.get(day)
            if index < observed_bins and day > index // 6 + 1
            else None
            for day in range(3, 8)
        )
        for index in range(36)
    ]
