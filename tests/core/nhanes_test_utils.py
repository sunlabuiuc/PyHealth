"""Shared codes and builders for synthetic NHANES test data."""

from datetime import time
from typing import Final

ELIGIBLE: Final[int] = 1
INELIGIBLE: Final[int] = 2

DECEASED: Final[int] = 1
ALIVE_AT_FOLLOW_UP: Final[int] = 0

MALE: Final[int] = 1
FEMALE: Final[int] = 2


VALID_READING: Final[int] = 1
INVALID_READING: Final[int] = 2

CALIBRATED: Final[int] = 1
UNCALIBRATED: Final[int] = 2

INCOME_REFUSED: Final[int] = 77
MISSING_CATEGORY: Final[int] = 0


def mortality_row(seqn: int, *, status: int, follow_up_months: int) -> str:
    """Build an eligible participant's row in the fixed-width mortality file."""
    row = [" "] * 48
    row[:6] = f"{seqn:06d}"  # Columns 1–6: SEQN
    row[14] = str(ELIGIBLE)  # Column 15: ELIGSTAT
    row[15] = str(status)  # Column 16: MORTSTAT
    row[42:45] = f"{follow_up_months:3d}"  # Columns 43–45: PERMTH_INT
    return "".join(row) + "\n"


class ActivityMinute:
    """Build the activity fields shared by raw and prepared minute records."""

    @staticmethod
    def row(
        *,
        minute_number: int = 1,
        day: int = 1,
        t: time = time.min,
        counts: int = 0,
        status: int = VALID_READING,
        calibration: int = CALIBRATED,
    ) -> dict[str, int]:
        return {
            "PAXN": minute_number,
            "PAXDAY": day,
            "PAXHOUR": t.hour,
            "PAXMINUT": t.minute,
            "PAXINTEN": counts,
            "PAXSTAT": status,
            "PAXCAL": calibration,
        }
