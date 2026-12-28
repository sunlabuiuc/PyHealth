"""Tests for PhysioNet 2019 sepsis dataset (synthetic data only)."""

from __future__ import annotations

import csv
import math
from collections.abc import Callable
from pathlib import Path

import pytest

from pyhealth.datasets import PhysioNet2019Dataset
from pyhealth.datasets.physionet2019 import (
    DYNAMIC_VARIABLES,
    EVENTS_CSV,
    LABELS_CSV,
    PATIENTS_CSV,
    STATIC_VARIABLES,
    download_physionet2019,
    parse_wide_hourly_record,
    prepare_physionet2019,
)

PSV_COLUMNS = (
    *DYNAMIC_VARIABLES,
    *STATIC_VARIABLES,
    "ICULOS",
    "SepsisLabel",
)


def _write_psv(path: Path, rows: list[dict[str, object]]) -> Path:
    """Write a synthetic pipe-separated PhysioNet 2019 record."""
    lines = ["|".join(PSV_COLUMNS)]
    for row in rows:
        vals = [str(row.get(col, "NaN")) for col in PSV_COLUMNS]
        lines.append("|".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


class TestParseWideHourlyRecord:
    """Seam 1: pure wide-to-long hourly record parser."""

    def test_parses_non_null_observations_and_preserves_all_nan_hour_labels(
        self, tmp_path: Path
    ) -> None:
        psv = _write_psv(
            tmp_path / "p000001.psv",
            [
                # Hour 1: all 34 dynamic variables are NaN (real p000001 pattern)
                {
                    "Age": 83.14,
                    "Gender": 0,
                    "HospAdmTime": -0.03,
                    "ICULOS": 1,
                    "SepsisLabel": 0,
                },
                # Hour 2: HR and Lactate observed, everything else NaN
                {
                    "HR": 97,
                    "Lactate": 2.4,
                    "Age": 83.14,
                    "Gender": 0,
                    "HospAdmTime": -0.03,
                    "ICULOS": 2,
                    "SepsisLabel": 0,
                },
                # Hour 3: HR observed, SepsisLabel turns 1
                {
                    "HR": 112.5,
                    "Age": 83.14,
                    "Gender": 0,
                    "HospAdmTime": -0.03,
                    "ICULOS": 3,
                    "SepsisLabel": 1,
                },
            ],
        )

        patient, observations, hourly_labels = parse_wide_hourly_record(psv)

        assert patient["patient_id"] == "p000001"
        assert patient["age"] == pytest.approx(83.14)
        assert patient["gender"] == pytest.approx(0.0)
        assert math.isnan(patient["unit1"])
        assert math.isnan(patient["unit2"])
        assert patient["hosp_adm_time"] == pytest.approx(-0.03)
        assert patient["num_hours"] == 3
        assert patient["sepsis"] == 1
        assert patient["first_sepsis_hour"] == 3

        assert observations == [
            (2, "HR", 97.0),
            (2, "Lactate", 2.4),
            (3, "HR", 112.5),
        ]
        assert hourly_labels == [(1, 0), (2, 0), (3, 1)]

    def test_negative_patient_and_iculos_starting_gt_1(self, tmp_path: Path) -> None:
        psv = _write_psv(
            tmp_path / "p100002.psv",
            [
                {
                    "HR": 72,
                    "Age": 55,
                    "Gender": 1,
                    "Unit1": 1,
                    "Unit2": 0,
                    "HospAdmTime": -12.5,
                    "ICULOS": 4,
                    "SepsisLabel": 0,
                },
                {
                    "Temp": 36.8,
                    "Age": 55,
                    "Gender": 1,
                    "Unit1": 1,
                    "Unit2": 0,
                    "HospAdmTime": -12.5,
                    "ICULOS": 5,
                    "SepsisLabel": 0,
                },
            ],
        )

        patient, observations, hourly_labels = parse_wide_hourly_record(psv)

        assert patient["num_hours"] == 2
        assert patient["sepsis"] == 0
        assert math.isnan(patient["first_sepsis_hour"])
        assert patient["unit1"] == pytest.approx(1.0)
        assert observations == [(4, "HR", 72.0), (5, "Temp", 36.8)]
        assert hourly_labels == [(4, 0), (5, 0)]

    def test_positive_from_first_row(self, tmp_path: Path) -> None:
        psv = _write_psv(
            tmp_path / "p000009.psv",
            [
                {"HR": 120, "Age": 70, "Gender": 1, "ICULOS": 5, "SepsisLabel": 1},
                {"HR": 118, "Age": 70, "Gender": 1, "ICULOS": 6, "SepsisLabel": 1},
            ],
        )

        patient, _, hourly_labels = parse_wide_hourly_record(psv)

        assert patient["sepsis"] == 1
        assert patient["first_sepsis_hour"] == pytest.approx(5.0)
        assert hourly_labels == [(5, 1), (6, 1)]

    def test_generic_wide_csv_without_label_column(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "custom_stay.csv"
        csv_path.write_text(
            "hour,Age,Pulse,Spo2\n1,64,88,NaN\n2,64,NaN,97\n",
            encoding="utf-8",
        )

        patient, observations, hourly_labels = parse_wide_hourly_record(
            csv_path,
            patient_id="stay_42",
            time_col="hour",
            static_cols=("Age",),
            dynamic_cols=("Pulse", "Spo2"),
            label_col=None,
            sep=",",
        )

        assert patient == {"patient_id": "stay_42", "age": 64.0, "num_hours": 2}
        assert observations == [(1, "Pulse", 88.0), (2, "Spo2", 97.0)]
        assert hourly_labels == []

    def test_rejects_empty_or_missing_columns(self, tmp_path: Path) -> None:
        empty = tmp_path / "empty.psv"
        empty.write_text("", encoding="utf-8")
        with pytest.raises(ValueError, match="empty"):
            parse_wide_hourly_record(empty)

        header_only = tmp_path / "header_only.psv"
        header_only.write_text("|".join(PSV_COLUMNS) + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match="no data rows"):
            parse_wide_hourly_record(header_only)

        bad_cols = tmp_path / "bad_cols.psv"
        bad_cols.write_text("HR|ICULOS\n80|1\n", encoding="utf-8")
        with pytest.raises(ValueError, match="missing columns"):
            parse_wide_hourly_record(bad_cols)


def _write_synthetic_hospitals(root: Path) -> None:
    """Create two synthetic hospital folders (A: 2 stays, B: 1 stay)."""
    set_a = root / "training_setA"
    set_b = root / "training_setB"
    set_a.mkdir(parents=True)
    set_b.mkdir(parents=True)

    # Hospital A, septic stay with all-NaN hour 1
    _write_psv(
        set_a / "p000001.psv",
        [
            {"Age": 68, "Gender": 1, "HospAdmTime": -2.0, "ICULOS": 1, "SepsisLabel": 0},
            {
                "HR": 105,
                "Lactate": 3.2,
                "Age": 68,
                "Gender": 1,
                "HospAdmTime": -2.0,
                "ICULOS": 2,
                "SepsisLabel": 1,
            },
        ],
    )
    # Hospital A, non-septic stay starting at ICULOS=3
    _write_psv(
        set_a / "p000002.psv",
        [
            {
                "HR": 74,
                "O2Sat": 98,
                "Age": 45,
                "Gender": 0,
                "Unit1": 1,
                "Unit2": 0,
                "HospAdmTime": -0.5,
                "ICULOS": 3,
                "SepsisLabel": 0,
            }
        ],
    )
    # Hospital B, non-septic stay
    _write_psv(
        set_b / "p100001.psv",
        [
            {
                "HR": 80,
                "Temp": 37.1,
                "Age": 52,
                "Gender": 1,
                "Unit1": 0,
                "Unit2": 1,
                "HospAdmTime": -10.0,
                "ICULOS": 1,
                "SepsisLabel": 0,
            }
        ],
    )


class TestPreparePhysioNet2019:
    """Streaming 3-table builder tests."""

    def test_writes_three_separated_tables_with_hospital_tags(
        self, tmp_path: Path
    ) -> None:
        _write_synthetic_hospitals(tmp_path)
        prepare_physionet2019(tmp_path)

        events_rows = list(csv.DictReader((tmp_path / EVENTS_CSV).open()))
        labels_rows = list(csv.DictReader((tmp_path / LABELS_CSV).open()))
        patients_rows = list(csv.DictReader((tmp_path / PATIENTS_CSV).open()))

        # 3 patients: p000001 (A), p000002 (A), p100001 (B)
        assert [(r["patient_id"], r["hospital"], r["sepsis"]) for r in patients_rows] == [
            ("p000001", "A", "1"),
            ("p000002", "A", "0"),
            ("p100001", "B", "0"),
        ]
        # Events contain ONLY dynamic observations (never SepsisLabel)
        assert all(r["parameter"] != "SepsisLabel" for r in events_rows)
        assert [(r["patient_id"], r["hour"], r["parameter"]) for r in events_rows] == [
            ("p000001", "2", "HR"),
            ("p000001", "2", "Lactate"),
            ("p000002", "3", "HR"),
            ("p000002", "3", "O2Sat"),
            ("p100001", "1", "HR"),
            ("p100001", "1", "Temp"),
        ]
        # Labels preserve EVERY hourly row including p000001's all-NaN hour 1
        assert [
            (r["patient_id"], r["hour"], r["sepsis_label"], r["time"])
            for r in labels_rows
        ] == [
            ("p000001", "1", "0", "2019-01-01 01:00:00"),
            ("p000001", "2", "1", "2019-01-01 02:00:00"),
            ("p000002", "3", "0", "2019-01-01 03:00:00"),
            ("p100001", "1", "0", "2019-01-01 01:00:00"),
        ]

    def test_respects_hospital_subset_and_raises_when_missing(
        self, tmp_path: Path
    ) -> None:
        with pytest.raises(FileNotFoundError):
            prepare_physionet2019(tmp_path)

        _write_synthetic_hospitals(tmp_path)
        prepare_physionet2019(tmp_path, sets=("B",))
        patients_rows = list(csv.DictReader((tmp_path / PATIENTS_CSV).open()))
        assert [(r["patient_id"], r["hospital"]) for r in patients_rows] == [
            ("p100001", "B")
        ]


class TestPhysioNet2019Dataset:
    """Seam 2: end-to-end PhysioNet2019Dataset via BaseDataset."""

    def test_loads_three_tables_end_to_end(self, tmp_path: Path) -> None:
        _write_synthetic_hospitals(tmp_path)
        ds = PhysioNet2019Dataset(root=str(tmp_path))

        assert set(ds.unique_patient_ids) == {"p000001", "p000002", "p100001"}

        p1 = ds.get_patient("p000001")
        ev = p1.get_events(event_type="events")
        lb = p1.get_events(event_type="labels")
        pt = p1.get_events(event_type="patients")

        assert [(int(float(e.hour)), e.parameter, float(e.value)) for e in ev] == [
            (2, "HR", 105.0),
            (2, "Lactate", 3.2),
        ]
        assert [(int(float(row.hour)), int(float(row.sepsis_label))) for row in lb] == [
            (1, 0),
            (2, 1),
        ]
        assert len(pt) == 1
        assert pt[0].hospital == "A"
        assert int(float(pt[0].sepsis)) == 1
        assert int(float(pt[0].first_sepsis_hour)) == 2

    def test_reuses_cached_tables_and_filters_sets(self, tmp_path: Path) -> None:
        root_all = tmp_path / "all"
        _write_synthetic_hospitals(root_all)
        PhysioNet2019Dataset(root=str(root_all))
        mtime_before = (root_all / EVENTS_CSV).stat().st_mtime_ns

        # Second init reuses already-built CSVs without rewriting them
        ds_again = PhysioNet2019Dataset(root=str(root_all))
        assert (root_all / EVENTS_CSV).stat().st_mtime_ns == mtime_before
        assert len(ds_again.unique_patient_ids) == 3

        root_b = tmp_path / "only_b"
        _write_synthetic_hospitals(root_b)
        ds_b = PhysioNet2019Dataset(root=str(root_b), sets=("B",))
        assert ds_b.unique_patient_ids == ["p100001"]


def _directory_listing(names: list[str]) -> str:
    """Return an HTML file listing in the format physionet.org serves."""
    rows = "".join(
        f'<a href="{name}">{name}</a>                    27-Mar-2019 18:57    9062\n'
        for name in names
    )
    return (
        "<html>\n<head><title>Index of /training/</title></head>\n<body>\n"
        '<h1>Index of /training/</h1><hr><pre><a href="../">../</a>\n'
        f"{rows}</pre><hr></body>\n</html>\n"
    )


def _fake_fetcher(
    pages: dict[str, str], fetched_urls: list[str]
) -> Callable[[str, Path], None]:
    """Return a fetcher that serves ``pages`` and any ``.psv`` record."""

    def fetch(url: str, dest: Path) -> None:
        fetched_urls.append(url)
        if url.endswith(".psv"):
            _write_psv(
                dest,
                [{"HR": 80, "Age": 50, "Gender": 1, "ICULOS": 1, "SepsisLabel": 0}],
            )
        elif url in pages:
            dest.write_text(pages[url], encoding="utf-8")
        else:
            raise FileNotFoundError(url)

    return fetch


class TestDownloadPhysioNet2019:
    """Offline tests for listing-driven download with injected fetcher."""

    BASE_URL = "https://example.test/p19/"

    # The top-level checksum file as physionet.org served it in December 2026.
    # It names no training records, so a downloader that lists records from it
    # fetches nothing.
    TOP_LEVEL_SHA256SUMS = (
        "bcdfcd4f31c790e30fb645dc36414907172405897adff329ad379eed85d12017 "
        "LICENSE.txt\n"
        "c85f48a42a86fbf96fca38ff29f0f22fca4e79a4cda78aaac55cdc895032c83e "
        "utility_nonsepsis_diagram.svg\n"
        "17aea1892266e7ce3c7003e3678952fcc4e2fb61e36c42745294a6cfb8f36bef "
        "utility_sepsis_diagram.svg\n"
    )

    def test_fetches_selected_sets_and_skips_existing_files(
        self, tmp_path: Path
    ) -> None:
        base = self.BASE_URL
        pages = {
            base + "SHA256SUMS.txt": self.TOP_LEVEL_SHA256SUMS,
            # Set A skips p000002 because the real record numbers have gaps,
            # so record names cannot be generated from a numeric range.
            base + "training/training_setA/": _directory_listing(
                ["p000001.psv", "p000003.psv"]
            ),
            base + "training/training_setB/": _directory_listing(["p100001.psv"]),
        }
        fetched_urls: list[str] = []

        # Pre-populate p000001.psv so it must be skipped
        pre = tmp_path / "training_setA" / "p000001.psv"
        pre.parent.mkdir(parents=True)
        pre.write_text("existing", encoding="utf-8")

        download_physionet2019(
            tmp_path,
            sets=("A", "B"),
            base_url=base,
            fetcher=_fake_fetcher(pages, fetched_urls),
            max_workers=2,
        )

        assert pre.read_text(encoding="utf-8") == "existing"
        assert (tmp_path / "training_setA" / "p000003.psv").is_file()
        assert (tmp_path / "training_setB" / "p100001.psv").is_file()
        assert sorted(url for url in fetched_urls if url.endswith(".psv")) == [
            base + "training/training_setA/p000003.psv",
            base + "training/training_setB/p100001.psv",
        ]

    def test_second_call_reuses_cached_listing(self, tmp_path: Path) -> None:
        base = self.BASE_URL
        pages = {base + "training/training_setA/": _directory_listing(["p000001.psv"])}
        fetched_urls: list[str] = []
        fetcher = _fake_fetcher(pages, fetched_urls)

        download_physionet2019(tmp_path, sets=("A",), base_url=base, fetcher=fetcher)
        fetched_urls.clear()
        download_physionet2019(tmp_path, sets=("A",), base_url=base, fetcher=fetcher)

        # PhysioNet2019Dataset(download=True) calls the downloader on every
        # load, so a call with the data in place must not request anything.
        assert fetched_urls == []

    def test_raises_when_a_set_listing_names_no_records(self, tmp_path: Path) -> None:
        base = self.BASE_URL
        pages = {base + "training/training_setA/": _directory_listing([])}

        with pytest.raises(RuntimeError, match="training_setA"):
            download_physionet2019(
                tmp_path,
                sets=("A",),
                base_url=base,
                fetcher=_fake_fetcher(pages, []),
            )
        # The empty listing is not kept, so the next call requests it again.
        assert not (tmp_path / "training_setA_index.html").exists()
