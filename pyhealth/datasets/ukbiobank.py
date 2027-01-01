"""UK Biobank participant table as dated events.

Contributor: Vedansh Shukla (GitHub: VedanshShuklaa)

Data: Bycroft et al., The UK Biobank resource with deep phenotyping and genomic
data, Nature 2018. https://doi.org/10.1038/s41586-018-0579-z

The choice of fields and the token names follow the UK Biobank conversion of
Delphi-2M (Shmatko et al., Nature 2025,
https://doi.org/10.1038/s41586-025-09529-3).
"""

import re
from datetime import date
from pathlib import Path

import narwhals as nw
import polars as pl

from .base_dataset import SOURCE_ROW, BaseDataset

# Date fields of the "First occurrences" category. A line holds the number of its
# first field, the ICD-10 letter, and the codes; field numbers go up by two. Taken
# from data/ukb_simulated_data/icd10_codes_mod.tsv in
# https://github.com/gerstung-lab/Delphi (MIT License, Copyright (c) 2024
# Gerstung Lab). UK Biobank has 36 more of these fields. In December 2026 its
# showcase had data on one participant each for E40 and P77 and none for the rest.
_FIRST_OCCURRENCE_TABLE = """
130000 A 00 01 02 03 04 05 06 07 08 09 15 16 17 18 19 20
130034 A 22 23 24 25 26 27 28 30 31 32 33
130058 A 35 36 37 38 39 40 41 42 43 44 46 48 49 50 51 52 53 54 55 56
130100 A 58 59 60 63 64
130112 A 66 67 68 69 70 71 74 75 77 78 79 80 81 82 83 84 85 86 87 88
130152 A 89 90 91 92 93 94 95
130168 A 97 98
130174 B 00 01 02 03
130184 B 05 06 07 08 09 15 16 17 18 19 20 21 22 23 24 25 26 27 30 33
130224 B 34 35 36 37 38 39 40
130240 B 42 43 44 45 46 47 48 49 50 51 52 53 54 55
130270 B 57 58 59 60
130280 B 65 66 67 68 69
130292 B 71
130296 B 73 74 75 76 77 78 79 80 81 82 83 85 86 87 88 89 90 91
130334 B 94 95 96 97 98 99
130622 D 50 51 52 53 55 56 57 58 59 60 61 62 63 64 65 66 67 68 69 70
130662 D 71 72 73 74 75 76 77 80 81 82 83 84 86 89
130692 E 01 02 03 04 05 06 07 10 11 12 13 14 15 16 20 21 22 23 24 25
130732 E 26 27 28 29 30 31 32 34 35
130752 E 41
130756 E 43 44 45 46 50 51 52 53 54 55 56 58 59 60 61 63 64 65 66 67
130796 E 68 70 71 72 73 74 75 76 77 78 79 80 83 84 85 86 87 88 89
130836 F 00 01 02 03 04 05 06 07 09 10 11 12 13 14 15 16 17 18 19 20
130876 F 21 22 23 24 25 28 29 30 31 32 33 34 38 39 40 41 42 43 44 45
130916 F 48 50 51 52 53 54 55 59 60 61 62 63 64 65 66 68 69 70 71 72
130958 F 78 79 80 81 82 83 84 88 89 90 91 92 93 94 95 98 99
130992 G 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 20 21 22 23 24
131032 G 25
131036 G 30 31 32 35 36 37 40 41 43 44 45 46 47 50 51 52 53 54 55 56
131076 G 57 58 59 60 61 62 63 64 70 71 72 73 80 81 82 83 90 91 92 93
131116 G 94 95 96 97 98 99
131128 H 00 01 02 03 04 05 06 10 11 13 15 16 17 18 19 20 21 22 25 26
131168 H 27 28 30 31 32 33 34 35 36 40 42 43 44 45 46 47 48 49 50 51
131208 H 52 53 54 55 57 58 59 60 61 62 65 66 67 68 69 70 71 72 73 74
131248 H 75 80 81 82 83 90 91 92 93 94 95
131270 I 00 01 02 05 06 07 08 09 10 11 12 13 15 20 21 22 23 24 25 26
131310 I 27 28 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47
131350 I 48 49 50 51 52 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74
131390 I 77 78 79 80 81 82 83 84 85 86 87 88 89 95 97 98 99
131424 J 00 01 02 03 04 05 06 09 10 11 12 13 14 15 16 17 18 20 21 22
131464 J 30 31 32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 60 61
131504 J 62 63 64
131512 J 66 67 68 69 70 80 81 82 84 85 86 90 91 92 93 94 95 96 98 99
131552 K 00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 20 21 22 23 25
131592 K 26 27 28 29 30 31 35 36 37 38 40 41 42 43 44 45 46 50 51 52
131632 K 55 56 57 58 59 60 61 62 63 64 65 66 67 70 71 72 73 74 75 76
131672 K 77 80 81 82 83 85 86 87 90 91 92 93
131696 L 00 01 02 03 04 05 08 10 11 12 13 14 20 21 22 23 24 25 26 27
131736 L 28 29 30 40 41 42 43 44
131754 L 50 51 52 53 54 55 56 57 58 59 60 62 63 64 65 66 67 68 70 71
131794 L 72 73 74 75 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95
131834 L 97 98 99
131840 M 00 01 02 03 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19 20
131880 M 21 22 23 24 25 30 31 32 33 34 35 36 40 41 42 43 45 46 47 48
131920 M 49 50 51 53 54 60 61 62 63 65 66 67 68 70 71 72 73 75 76 77
131960 M 79 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 99
131998 N 00 01 02 03 04 05 06 07 08 10 11 12 13 14 15 16 17 18 19 20
132038 N 21 22 23 25 26 27 28 29 30 31 32 33 34 35 36 37 39 40 41 42
132078 N 43 44 45 46 47 48 49 50 51 60 61 62 63 64 70 71 72 73 74 75
132118 N 76 77 80 81 82 83 84 85 86 87 88 89 90 91 92 93 94 95 96 97
132158 N 98 99
132162 O 00 01 02 03 04 05 06 07 08 10 11 12 13 14 15 16 20 21 22 23
132202 O 24 25 26 28 29 30 31 32 33 34 35 36 40 41 42 43 44 45 46 47
132242 O 48 60 61 62 63 64 65 66 67 68 69 70 71 72 73 74 75 80 81 82
132282 O 83 84 85 86 87 88 89 90 91 92 94
132306 O 96
132310 O 98 99
132314 P 00
132318 P 02 03 04 05 07 08 10 11 12 13 14 15 20 21 22 23 24 25 26 27
132358 P 28 29 35 36 37 38 39 50 51 52 53 54 55
132388 P 58 59
132394 P 61 70 71
132410 P 78
132416 P 83
132420 P 91 92
132426 P 94 95 96
132432 Q 00 01 02 03 04 05 06 07 10 11 12 13 14 15 16 17 18 20 21 22
132472 Q 23 24 25 26 27 28 30 31 32 33 34 35 36 37 38 39 40 41 42 43
132512 Q 44 45 50 51 52 53 54 55 56 60 61 62 63 64 65 66 67 68 69 70
132552 Q 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 89 90 91
132592 Q 92 93 95 96 97 98 99
"""


def _first_occurrence_codes() -> dict[str, str]:
    """Map each first-occurrence field number to its ICD-10 code."""
    codes = {}
    for line in _FIRST_OCCURRENCE_TABLE.split("\n"):
        if line:
            first, letter, *digits = line.split()
            for step, number in enumerate(digits):
                codes[str(int(first) + 2 * step)] = letter + number
    return codes


_FIRST_OCCURRENCE = _first_occurrence_codes()

_SEX, _BIRTH_YEAR, _BIRTH_MONTH = "31", "34", "52"
_ASSESSMENT, _BMI, _SMOKING, _ALCOHOL = "53", "21001", "1239", "1558"
_DEATH, _CANCER_DATE, _CANCER_TYPE = "40000", "40005", "40006"

# Raw answer codes. -3, "prefer not to answer", gives no event.
_SEX_CODES = {"0": "Female", "1": "Male"}
_SMOKING_CODES = {"0": "Smoking_low", "1": "Smoking_high", "2": "Smoking_mid"}
_ALCOHOL_CODES = {
    "1": "Alcohol_high",
    "2": "Alcohol_mid",
    "3": "Alcohol_mid",
    "4": "Alcohol_low",
    "5": "Alcohol_low",
    "6": "Alcohol_low",
}

# Dates that stand for an unknown, sensitive or impossible date.
# https://biobank.ndph.ox.ac.uk/showcase/coding.cgi?id=819
_PLACEHOLDER_DATES = (
    date(1900, 1, 1),
    date(1901, 1, 1),
    date(1902, 2, 2),
    date(1903, 3, 3),
    date(1909, 9, 9),
    date(2037, 7, 7),
)

_ID_HEADERS = ("eid", "f.eid", "participant.eid")
_FIELD_HEADERS = (
    # Research Analysis Platform: p31, p53_i0, participant.p40005_i1
    re.compile(r"(?:participant\.)?p(\d+)(?:_i(\d+))?(?:_a(\d+))?"),
    # Data portal downloads: f.40005.1.0 (.tab) and 40005-1.0 (.csv)
    re.compile(r"f\.(\d+)\.(\d+)\.(\d+)"),
    re.compile(r"(\d+)-(\d+)\.(\d+)"),
)


def _field_columns(names: list[str]) -> dict[str, dict[int, str]]:
    """Map each field number to its columns, keyed by instance."""
    fields: dict[str, dict[int, str]] = {}
    for name in names:
        for pattern in _FIELD_HEADERS:
            match = pattern.fullmatch(name)
            if match is None:
                continue
            field, instance, index = match.groups()
            if int(index or 0) == 0:
                fields.setdefault(field, {})[int(instance or 0)] = name
            break
    return fields


class UKBiobankDataset(BaseDataset):
    """UK Biobank diagnoses, cancers, deaths and lifestyle as dated events.

    UK Biobank (https://www.ukbiobank.ac.uk) follows about 500,000 people who
    were aged 40 to 69 when they joined in 2006 to 2010. This loader reads one
    wide participant table, with a row per person and a column per field, and
    turns it into ``ukb`` events with a date and a ``code``. They are the input
    of :class:`~pyhealth.tasks.DelphiTrajectoryUKB`.

    ============================  ====================================  =========
    Codes                         Fields                                Date
    ============================  ====================================  =========
    ``UKB_BIRTH``                 34, 52 (year and month of birth)      15th of the month
    ``Female``, ``Male``          31                                    birth
    ``A00`` to ``Q99``            130000 to 132604 (first occurrences)  field value
    three-character cancer code   40006                                 40005
    ``BMI_low/mid/high``          21001 (up to 22, up to 28, above)     53
    ``Smoking_low/mid/high``      1239 (no, occasionally, most days)    53
    ``Alcohol_low/mid/high``      1558 (rarer, weekly, daily)           53
    ``Death``                     40000                                 field value
    ============================  ====================================  =========

    The three lifestyle codes come from the first assessment. Fields 34 and 52
    are required, along with at least one diagnosis, cancer or death field.
    Any other missing column only leaves out its events. The loader skips 36
    first-occurrence fields that hold data on one participant or none.

    A code is kept once per person, at its earliest date. Events before birth or
    after death are dropped, and so are the placeholder dates of `Data-Coding 819
    <https://biobank.ndph.ox.ac.uk/showcase/coding.cgi?id=819>`_. Delphi's
    current conversion notebook differs in three ways: it keeps the first listed
    date of a repeated cancer code, skips cancer codes outside its fixed
    vocabulary, and loses the sex of people who have no assessment date or were
    assessed after their recorded death.

    Getting the data:
        Access needs an approved UK Biobank application. On the Research
        Analysis Platform, export the fields above from the ``participant``
        entity with Table Exporter, using raw coding values and field names as
        headers, and save the result as ``participant.csv``. Work inside the
        platform if your data may not leave it. Column names from older
        downloads (``f.31.0.0`` and ``31-0.0``) work too. A made-up table of
        500,000 people with all of these fields loaded in about 4 GB of memory
        on a laptop with 16 threads.

    Args:
        root: Folder holding ``participant.csv`` or ``participant.csv.gz``.
        dataset_name: Name of the dataset. Defaults to ``"ukb"``.
        config_path: YAML config. Defaults to the bundled
            ``configs/ukbiobank.yaml``.
        **kwargs: Passed to :class:`~pyhealth.datasets.BaseDataset`.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> from pyhealth.datasets import UKBiobankDataset
        >>> root = tempfile.mkdtemp()
        >>> table = "eid,p31,p34,p52,p131286\\n1,0,1950,6,2001-03-04\\n"
        >>> _ = Path(root, "participant.csv").write_text(table)
        >>> dataset = UKBiobankDataset(root=root, cache_dir=root)
        >>> events = dataset.get_patient("1").get_events(event_type="ukb")
        >>> sorted((str(e.timestamp.date()), e.code) for e in events)
        [('1950-06-15', 'Female'), ('1950-06-15', 'UKB_BIRTH'), ('2001-03-04', 'I10')]
    """

    def __init__(
        self,
        root: str | Path,
        dataset_name: str | None = None,
        config_path: str | Path | None = None,
        **kwargs,
    ) -> None:
        if config_path is None:
            config_path = Path(__file__).parent / "configs" / "ukbiobank.yaml"
        super().__init__(
            root=str(root),
            tables=["ukb"],
            dataset_name=dataset_name or "ukb",
            config_path=str(config_path),
            **kwargs,
        )

    def preprocess_ukb(self, df: nw.LazyFrame) -> nw.LazyFrame:
        """Turn the wide participant table into one row per event.

        Args:
            df: Participant table with lowercase column names, all text.

        Returns:
            Frame with the columns ``eid``, ``date`` and ``code``.

        Raises:
            ValueError: If the participant ID, the year or month of birth, or
                every diagnosis, cancer and death field is missing.
        """
        wide = df.to_native()
        names = wide.collect_schema().names()
        fields = _field_columns(names)
        # Each field's column for the first assessment, or its only column.
        first = {field: columns[0] for field, columns in fields.items() if 0 in columns}
        eid = next((name for name in _ID_HEADERS if name in names), None)
        missing = [
            label
            for label, found in (
                ("eid", eid),
                ("field 34 (year of birth)", _BIRTH_YEAR in first),
                ("field 52 (month of birth)", _BIRTH_MONTH in first),
            )
            if not found
        ]
        if missing:
            raise ValueError(f"UK Biobank table has no {', '.join(missing)}.")

        wide = wide.rename({eid: "eid"}).with_columns(
            birth=pl.date(
                pl.col(first[_BIRTH_YEAR]).cast(pl.Int32),
                pl.col(first[_BIRTH_MONTH]).cast(pl.Int32),
                15,
            )
        )
        wide = wide.filter(pl.col("birth").is_not_null())
        keys = ["eid", SOURCE_ROW, "birth"]

        def day(name: str) -> pl.Expr:
            return pl.col(name).str.slice(0, 10).str.to_date("%Y-%m-%d")

        dated = {
            first[field]: code
            for field, code in _FIRST_OCCURRENCE.items()
            if field in first
        }
        dated.update((name, "Death") for name in fields.get(_DEATH, {}).values())
        cancer_types = fields.get(_CANCER_TYPE, {})
        cancers = [
            (name, cancer_types[instance])
            for instance, name in fields.get(_CANCER_DATE, {}).items()
            if instance in cancer_types
        ]
        if not dated and not cancers:
            raise ValueError(
                "UK Biobank table has no diagnosis, cancer or death field."
            )

        frames = []
        if dated:
            frames.append(
                wide.unpivot(
                    on=list(dated), index=keys, variable_name="name", value_name="date"
                )
                .drop_nulls("date")
                .select(
                    *keys,
                    day("date"),
                    code=pl.col("name").replace_strict(dated, return_dtype=pl.String),
                )
            )
        events = [(day(when), pl.col(kind).str.slice(0, 3)) for when, kind in cancers]
        if _ASSESSMENT in first:
            visit = day(first[_ASSESSMENT])
            if _BMI in first:
                bmi = pl.col(first[_BMI]).cast(pl.Float64)
                level = (
                    pl.when(bmi > 28)
                    .then(pl.lit("BMI_high"))
                    .when(bmi > 22)
                    .then(pl.lit("BMI_mid"))
                    .when(bmi.is_not_null())
                    .then(pl.lit("BMI_low"))
                )
                events.append((visit, level))
            for field, answers in (
                (_SMOKING, _SMOKING_CODES),
                (_ALCOHOL, _ALCOHOL_CODES),
            ):
                if field in first:
                    events.append((visit, _decode(pl.col(first[field]), answers)))
        if events:
            # One frame for all of these, because each frame scans the whole table.
            pairs = pl.concat_list(pl.struct(date=d, code=c) for d, c in events)
            frames.append(
                wide.select(*keys, event=pairs).explode("event").unnest("event")
            )

        rows = (
            pl.concat(frames)
            .drop_nulls(["date", "code"])
            .filter(
                ~pl.col("date").is_in(_PLACEHOLDER_DATES),
                pl.col("date") >= pl.col("birth"),
            )
            .group_by("eid", "code")
            .agg(pl.col("date").min(), pl.col(SOURCE_ROW).min())
        )
        death = rows.filter(pl.col("code") == "Death").select("eid", death="date")
        rows = (
            rows.join(death, on="eid", how="left")
            .filter(pl.col("death").is_null() | (pl.col("date") <= pl.col("death")))
            .select("eid", "date", "code", SOURCE_ROW)
        )

        at_birth = [pl.lit("UKB_BIRTH")]
        if _SEX in first:
            at_birth.append(_decode(pl.col(first[_SEX]), _SEX_CODES))
        births = [
            wide.select("eid", date="birth", code=code, **{SOURCE_ROW: SOURCE_ROW})
            for code in at_birth
        ]
        return nw.from_native(pl.concat([rows, *births]).drop_nulls("code"))


def _decode(column: pl.Expr, answers: dict[str, str]) -> pl.Expr:
    """Map raw answers to codes; -3 and blanks become null, others raise."""
    return column.replace_strict({**answers, "-3": None}, return_dtype=pl.String)
