"""Synthetic SEER*Stat case listing shared by the SEER dataset and task tests.

Five made-up patients, one of them with two tumor records.
"""

from pathlib import Path

import pandas as pd

CANCER_DEATH = "Dead (attributable to this cancer dx)"
NO_CANCER_DEATH = "Alive or dead of other cause"

HEADER = [
    "Patient ID",
    "Year of diagnosis",
    "Age recode with single ages and 85+",
    "Sex",
    "Site recode ICD-O-3/WHO 2008",
    "Summary stage 2000 (1998-2017)",
    "CS tumor size (2004-2015)",
    "Survival months",
    "SEER cause-specific death classification",
    "Vital status recode (study cutoff used)",
]

# Labels at a 12-month horizon, in row order:
#   1001 (2004): 12 months, alive            -> survived (exactly the horizon)
#   1001 (2008): 30 months, cancer death     -> survived
#   1002 (2005): 11 months, cancer death     -> did not survive
#   1003 (2006):  5 months, other-cause death -> no cancer-specific label
#   1004 (2008):  3 months, alive (censored) -> no label
#   1005 (2009): unknown survival time       -> no label
ROWS = [
    [
        "1001",
        "2004",
        "64 years",
        "Female",
        "Lung and Bronchus",
        "Localized",
        "025",
        "0012",
        NO_CANCER_DEATH,
        "Alive",
    ],
    [
        "1001",
        "2008",
        "68 years",
        "Female",
        "Breast",
        "Regional",
        "999",
        "0030",
        CANCER_DEATH,
        "Dead",
    ],
    [
        "1002",
        "2005",
        "85+ years",
        "Male",
        "Lung and Bronchus",
        "Distant",
        "060",
        "0011",
        CANCER_DEATH,
        "Dead",
    ],
    [
        "1003",
        "2006",
        "71 years",
        "Male",
        "Lung and Bronchus",
        "Regional",
        "990",
        "0005",
        NO_CANCER_DEATH,
        "Dead",
    ],
    [
        "1004",
        "2008",
        "59 years",
        "Female",
        "Lung and Bronchus",
        "Localized",
        "018",
        "0003",
        NO_CANCER_DEATH,
        "Alive",
    ],
    [
        "1005",
        "2009",
        "77 years",
        "Male",
        "Lung and Bronchus",
        "Blank(s)",
        "040",
        "Unknown",
        NO_CANCER_DEATH,
        "Alive",
    ],
]


def write_export(
    directory: Path,
    name: str = "case_listing.csv",
    sep: str = ",",
    header: list[str] | None = None,
    rows: list[list[str]] | None = None,
) -> Path:
    """Writes the synthetic case listing and returns its path."""
    table = pd.DataFrame(rows or ROWS, columns=header or HEADER)
    path = directory / name
    table.to_csv(path, index=False, sep=sep)
    return path
