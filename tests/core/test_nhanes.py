"""Tests for NHANES dataset conversion and participant loading."""

import json
from pathlib import Path
from shutil import copyfile
from typing import Final, Literal
from zipfile import ZIP_DEFLATED, ZipFile

import pandas as pd
import pytest
import yaml

from pyhealth.datasets import NHANESDataset

_CSV_PARTICIPANT_WITH_EXAMS: Final[int] = 1

_MALE: Final[int] = 1
_FEMALE: Final[int] = 2
_INCOME_REFUSED: Final[int] = 77
_MORTALITY_ELIGIBLE: Final[int] = 1
_DECEASED: Final[int] = 1
_ALIVE_AT_FOLLOW_UP: Final[int] = 0
_FIRST_FOLLOW_UP_MONTHS: Final[int] = 60
_MORTALITY_ONLY_FOLLOW_UP_MONTHS: Final[int] = 61

_DEMOGRAPHICS_WITH_EXAMS: Final[dict[str, int]] = {
    "RIDAGEYR": 32,
    "RIAGENDR": _MALE,
    "INDHHINC": _INCOME_REFUSED,
}
_DEMOGRAPHICS_ONLY: Final[dict[str, int]] = {
    "RIDAGEYR": 21,
    "RIAGENDR": _FEMALE,
    "INDHHINC": 12,
}
_BODY_MEASUREMENTS: Final[dict[str, float]] = {
    "BMXBMI": 27.8,
    "BMXWAIST": 101.2,  # cm
}
_BLOOD_PRESSURE: Final[dict[str, int | None]] = {
    "BPXSY1": 112,
    "BPXSY2": 128,
    "BPXSY3": None,
    "BPXSY4": 123,
    "BPXDI1": 66,
    "BPXDI2": 65,
    "BPXDI3": None,
    "BPXDI4": 67,
}


def _mortality_row(seqn: int, *, status: int, months: int) -> str:
    """Build a row for the NHANES fixed-width public mortality file."""

    row: list[str] = [" "] * 48
    # The NHANES file layout uses 1-based column numbers
    row[0:6] = f"{seqn:06d}"  # Columns 1-6: SEQN
    row[14] = str(_MORTALITY_ELIGIBLE)  # Column 15: ELIGSTAT
    row[15] = str(status)  # Column 16: MORTSTAT
    row[42:45] = f"{months:3d}"  # Columns 43-45: PERMTH_INT
    return "".join(row) + "\n"


def _write_nhanes_metadata(
    raw: Path,
    *,
    with_exams: int,
    demographics_only: int,
    mortality_only: int,
    without_recording: int,
) -> None:
    """Write complete metadata, partial linkage, and metadata without activity."""

    cycle_dir: Path = raw / "2003-2004"
    mortality_dir: Path = raw / "mortality"

    cycle_dir.mkdir(parents=True)
    mortality_dir.mkdir()

    (mortality_dir / "NHANES_2003_2004_MORT_2019_PUBLIC.dat").write_text(
        _mortality_row(with_exams, status=_DECEASED, months=_FIRST_FOLLOW_UP_MONTHS)
        + _mortality_row(
            mortality_only,
            status=_ALIVE_AT_FOLLOW_UP,
            months=_MORTALITY_ONLY_FOLLOW_UP_MONTHS,
        )
        + _mortality_row(without_recording, status=_ALIVE_AT_FOLLOW_UP, months=60)
    )
    demographics: list[dict[str, int]] = [
        {"SEQN": with_exams, **_DEMOGRAPHICS_WITH_EXAMS},
        {"SEQN": demographics_only, **_DEMOGRAPHICS_ONLY},
        {
            "SEQN": without_recording,
            "RIDAGEYR": 53,
            "RIAGENDR": _MALE,
            "INDHHINC": 2,
        },
    ]
    pd.DataFrame(demographics).to_csv(cycle_dir / "DEMO_C.csv", index=False)
    pd.DataFrame([{"SEQN": with_exams, **_BODY_MEASUREMENTS}]).to_csv(
        cycle_dir / "BMX_C.csv", index=False
    )
    pd.DataFrame([{"SEQN": with_exams, **_BLOOD_PRESSURE}]).to_csv(
        cycle_dir / "BPX_C.csv", index=False
    )


@pytest.fixture
def raw_nhanes(tmp_path: Path) -> Path:
    raw: Path = tmp_path / "raw"
    _write_nhanes_metadata(
        raw,
        with_exams=_CSV_PARTICIPANT_WITH_EXAMS,
        demographics_only=2,
        mortality_only=3,
        without_recording=4,
    )
    return raw


@pytest.mark.parametrize(
    ("extension", "chunk_size"), [("xpt", 1), ("zip", 2), ("xpt", 100)]
)
def test_loads_xport_and_preserves_source_values(
    tmp_path: Path, extension: Literal["xpt", "zip"], chunk_size: int
) -> None:
    xport: Path = (
        Path(__file__).parents[2] / "test-resources/core/nhanes/accelerometer_data.xpt"
    )
    source_minutes = pd.read_sas(xport, format="xport")
    assert isinstance(source_minutes, pd.DataFrame)

    recording_ids: list[int] = [
        int(seqn) for seqn in source_minutes["SEQN"].drop_duplicates()
    ]
    with_exams, demographics_only, mortality_only, without_metadata = recording_ids

    raw: Path = tmp_path / "raw"
    _write_nhanes_metadata(
        raw,
        with_exams=with_exams,
        demographics_only=demographics_only,
        mortality_only=mortality_only,
        without_recording=max(recording_ids) + 1,
    )

    dest: Path = raw / "2003-2004" / f"PAXRAW_C.{extension}"
    if extension == "zip":
        with ZipFile(dest, "w", compression=ZIP_DEFLATED) as archive:
            archive.write(xport, arcname="PAXRAW_C.XPT")
    else:
        copyfile(xport, dest)

    output: Path = NHANESDataset.prepare(
        raw,
        tmp_path / "prepared",
        cycles=("2003-2004",),
        include_exams=True,
        chunk_size=chunk_size,
    )
    output_file = output / "participants.parquet"
    participants: pd.DataFrame = pd.read_parquet(output_file).set_index("seqn")
    assert participants.index.tolist() == sorted(recording_ids)

    row = participants.loc[with_exams]
    assert isinstance(row, pd.Series)
    assert (row.eligstat, row.mortstat, row.permth_int) == (
        _MORTALITY_ELIGIBLE,
        _DECEASED,
        _FIRST_FOLLOW_UP_MONTHS,
    )

    for fields in (_DEMOGRAPHICS_WITH_EXAMS, _BODY_MEASUREMENTS, _BLOOD_PRESSURE):
        for column, expected in fields.items():
            actual: object = row.at[column.lower()]
            if expected is None:
                assert bool(pd.isna(actual)), column
            else:
                assert actual == expected, column

    expected_demographics = {
        column.lower(): value for column, value in _DEMOGRAPHICS_ONLY.items()
    }
    demographic_columns = list(expected_demographics)
    mortality_columns = ["eligstat", "mortstat", "permth_int"]

    demographic_row = participants.loc[demographics_only]
    assert isinstance(demographic_row, pd.Series)
    assert demographic_row[demographic_columns].to_dict() == expected_demographics
    assert demographic_row[mortality_columns].isna().all()

    mortality_row = participants.loc[mortality_only]
    assert isinstance(mortality_row, pd.Series)
    assert mortality_row[demographic_columns].isna().all()
    assert mortality_row[mortality_columns].tolist() == [
        _MORTALITY_ELIGIBLE,
        _ALIVE_AT_FOLLOW_UP,
        _MORTALITY_ONLY_FOLLOW_UP_MONTHS,
    ]

    missing_metadata = participants.loc[
        without_metadata, demographic_columns + mortality_columns
    ]
    assert isinstance(missing_metadata, pd.Series)
    assert missing_metadata.isna().all()

    for participant_id in recording_ids:
        source = source_minutes.loc[source_minutes["SEQN"] == participant_id]
        assert isinstance(source, pd.DataFrame)

        activity_file = participants.at[participant_id, "activity_file"]
        assert isinstance(activity_file, str)
        assert activity_file == f"activity/{participant_id}.parquet"

        minute_records: pd.DataFrame = pd.read_parquet(output / activity_file)
        assert minute_records["PAXN"].dtype == "int32"

        # Pandas can decode an XPORT zero as a tiny nonzero float.
        pd.testing.assert_frame_equal(
            minute_records.reset_index(drop=True),
            source.reset_index(drop=True),
            check_dtype=False,
            check_exact=False,
            rtol=0,
            atol=1e-12,
        )

    summary: object = json.loads((output / "preparation_summary.json").read_text())
    assert summary == {
        "participants": 4,
        "include_exams": True,
        "cycles": {
            "2003-2004": {
                "demographics": 3,
                "recordings": 4,
                "recordings_with_demographics": 2,
                "recordings_with_mortality_record": 2,
                "minute_rows": len(source_minutes),
            }
        },
    }


def test_combines_two_cycles(raw_nhanes: Path, tmp_path: Path) -> None:
    cycle_c_name = "2003-2004"
    cycle_d_name = "2005-2006"
    participant_id2 = 200
    follow_up_months2 = 80

    activity1 = {
        "SEQN": _CSV_PARTICIPANT_WITH_EXAMS,
        "PAXN": 1,
        "PAXDAY": 1,
        "PAXHOUR": 0,
        "PAXMINUT": 0,
        "PAXINTEN": 10,
        "PAXSTAT": 1,
        "PAXCAL": 1,
    }
    pd.DataFrame([activity1]).to_csv(
        raw_nhanes / cycle_c_name / "PAXRAW_C.csv", index=False
    )

    cycle_d_dir: Path = raw_nhanes / cycle_d_name
    cycle_d_dir.mkdir()
    pd.DataFrame(
        [{"SEQN": participant_id2, "RIDAGEYR": 55, "RIAGENDR": _FEMALE}]
    ).to_csv(cycle_d_dir / "DEMO_D.csv", index=False)

    activity2 = {
        **activity1,
        "SEQN": participant_id2,
        "PAXDAY": 2,
        "PAXINTEN": 20,
    }
    pd.DataFrame([activity2]).to_csv(cycle_d_dir / "PAXRAW_D.csv", index=False)

    (raw_nhanes / "mortality" / "NHANES_2005_2006_MORT_2019_PUBLIC.dat").write_text(
        _mortality_row(
            participant_id2,
            status=_ALIVE_AT_FOLLOW_UP,
            months=follow_up_months2,
        )
    )

    prepared: Path = NHANESDataset.prepare(raw_nhanes, tmp_path / "prepared")
    table: pd.DataFrame = pd.read_parquet(prepared / "participants.parquet")
    assert table[["seqn", "cycle", "permth_int"]].values.tolist() == [
        [_CSV_PARTICIPANT_WITH_EXAMS, cycle_c_name, _FIRST_FOLLOW_UP_MONTHS],
        [participant_id2, cycle_d_name, follow_up_months2],
    ]
    assert table["bmxbmi"].isna().tolist() == [True, True]


def test_loader_uses_configured_participant_index(tmp_path: Path) -> None:
    root_path: Path = tmp_path / "prepared"
    index_path: Path = root_path / "metadata" / "index.parquet"
    index_path.parent.mkdir(parents=True)
    pd.DataFrame({"seqn": [20], "activity_file": ["activity/20.parquet"]}).to_parquet(
        index_path
    )

    config_path: Path = tmp_path / "nhanes.yaml"
    config_path.write_text(
        yaml.safe_dump(
            {
                "version": "1.0",
                "tables": {
                    "participants": {
                        "file_path": "metadata/index.parquet",
                        "patient_id": "seqn",
                        "attributes": ["activity_file"],
                    }
                },
            }
        )
    )

    dataset: NHANESDataset = NHANESDataset(
        root_path, config_path=config_path, cache_dir=tmp_path / "cache"
    )
    frame = dataset.load_table("participants").compute(scheduler="synchronous")
    assert isinstance(frame, pd.DataFrame)
    assert frame["patient_id"].tolist() == ["20"]
    assert frame["participants/activity_file"].tolist() == [
        str(root_path / "activity/20.parquet")
    ]


def _activity_row(
    *, participant_id: float, minute_number: int = 1, activity_count: int = 0
) -> dict[str, int | float]:
    """Build an accelerometer row with defaults for fields not under test."""

    return {
        "SEQN": participant_id,
        "PAXN": minute_number,
        "PAXDAY": 1,
        "PAXHOUR": 0,
        "PAXMINUT": 0,
        "PAXINTEN": activity_count,
        "PAXSTAT": 1,
        "PAXCAL": 1,
    }


@pytest.mark.parametrize(
    ("rows", "error"),
    [
        pytest.param(
            [
                _activity_row(participant_id=100, minute_number=1),
                _activity_row(participant_id=100, minute_number=1, activity_count=1),
            ],
            "Invalid or duplicate PAXN",
            id="duplicate minute",
        ),
        pytest.param(
            [_activity_row(participant_id=100), _activity_row(participant_id=100.5)],
            "Invalid SEQN",
            id="fractional participant id",
        ),
        pytest.param(
            [
                _activity_row(participant_id=100),
                _activity_row(participant_id=102),
                _activity_row(participant_id=101),
            ],
            "ordered by SEQN",
            id="out of order participants",
        ),
    ],
)
def test_preparation_error_cleans_staged_files(
    raw_nhanes: Path,
    tmp_path: Path,
    rows: list[dict[str, int | float]],
    error: str,
) -> None:
    pd.DataFrame(rows).to_csv(raw_nhanes / "2003-2004" / "PAXRAW_C.csv", index=False)
    with pytest.raises(ValueError, match=error):
        NHANESDataset.prepare(
            raw_nhanes,
            tmp_path / "prepared",
            cycles=["2003-2004"],
            chunk_size=1,  # Check participant ordering across chunk boundaries
        )
    assert list(tmp_path.iterdir()) == [raw_nhanes]
