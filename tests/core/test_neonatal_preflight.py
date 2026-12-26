"""Test the BTY-115 neonatal coverage preflight with invented CSVs only.

Zhaojie Chai (@ZhaojieC).
"""

import csv
import hashlib
import json
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from runpy import run_path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "examples/neonatal_preflight.py"
audit = run_path(str(SCRIPT))["audit"]
H = 3600


def stamp(t):
    return str(datetime(2100, 1, 1) + timedelta(seconds=t))


def fixture(root, extra=(), labs=None, omit=(), other=(), unit="NICU"):
    # Deliberately uninformative raw chart values and STOPPED flags.
    edges = [
        ("1", "3570", 2 * H, "on"),
        ("2", "3569", 3 * H, "on"),
        ("3", "3570", 4 * H, "off"),
        ("4", "3569", 6 * H, "off"),
    ]
    edges = [e for e in edges if e[0] not in omit] + list(extra)
    if labs is None:
        labs = [
            (5 * H, "total_serum", "mg/dL", "2"),
            (7 * H, "total_serum", "mg/dL", "3"),
        ]
    review = {
        "verified_index_stays": ["11"],
        "complete_device_history": True,
        "sha256": {},
        "CHARTEVENTS": {i: d for i, _, _, d in edges},
        "LABEVENTS": {str(i): lab[1] for i, lab in enumerate(labs, 1)},
    }

    def write(table, fields, rows):
        file = root / (table + ".csv")
        with file.open("w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(fields.split())
            w.writerows(rows)
        review["sha256"][table] = hashlib.sha256(file.read_bytes()).hexdigest()

    write(
        "ADMISSIONS",
        "SUBJECT_ID HADM_ID ADMITTIME DISCHTIME",
        [
            ["1", "10", stamp(0), stamp(96 * H)],
            ["1", "20", stamp(100 * H), stamp(200 * H)],
        ],
    )
    write(
        "ICUSTAYS",
        "SUBJECT_ID HADM_ID ICUSTAY_ID DBSOURCE FIRST_CAREUNIT "
        "LAST_CAREUNIT INTIME OUTTIME",
        [["1", "10", "11", "carevue", unit, unit, stamp(H), stamp(12 * H)]],
    )
    write(
        "CHARTEVENTS",
        "ROW_ID SUBJECT_ID HADM_ID ICUSTAY_ID ITEMID CHARTTIME VALUE STOPPED",
        [
            [i, "1", "10", "11", device, stamp(t), "observation", "Y"]
            for i, device, t, _ in reversed(edges)
        ],
    )
    write(
        "LABEVENTS",
        "ROW_ID SUBJECT_ID HADM_ID ITEMID CHARTTIME VALUE VALUENUM VALUEUOM",
        [
            [i, "1", "10", "50885", stamp(t), x, x, u]
            for i, (t, _, u, x) in enumerate(labs, 1)
        ]
        + list(other),
    )
    return review


def lab(t):
    return (t, "total_serum", "mg/dL", "3")


def test_default_and_cli(tmp_path):
    review = fixture(tmp_path)
    args = [sys.executable, "-B", str(SCRIPT), str(tmp_path)]
    r = subprocess.run(args, check=False, capture_output=True, text=True)
    assert r.returncode == 1 and not r.stderr
    result = json.loads(r.stdout)
    assert result["coverage"] is None and result["stop"] == "no_local_review"
    assert result["candidate_rows_and_stays"]["blanket"] == 2
    file = tmp_path / "review.json"
    file.write_text(json.dumps(review))
    r = subprocess.run(
        [*args, "--review", str(file)], check=False, capture_output=True, text=True
    )
    assert r.returncode == 0 and not r.stderr
    assert json.loads(r.stdout)["coverage"]["both_windows"] == 1
    file.write_text('{"sha256":{}, "sha256":{}}')
    r = subprocess.run(
        [*args, "--review", str(file)], check=False, capture_output=True, text=True
    )
    assert r.returncode == 2 and "invalid_extract" in r.stdout and not r.stderr


@pytest.mark.parametrize(
    "tick,during,after",
    [
        (5 * H, 1, 0),
        (6 * H, 1, 0),
        (6 * H + 1, 0, 1),
        (78 * H, 0, 1),
        (78 * H + 1, 0, 0),
    ],
)
def test_device_union_and_boundaries(tmp_path, tick, during, after):
    counts = audit(tmp_path, fixture(tmp_path, labs=[lab(tick)]))["coverage"]
    assert (counts["on_therapy"], counts["follow_up"]) == (during, after)


@pytest.mark.parametrize("dt,expected", [(-1, 1), (0, 0), (1, 0)])
def test_restart_without_second_stop(tmp_path, dt, expected):
    review = fixture(
        tmp_path, extra=[("5", "3570", 8 * H, "on")], labs=[lab(6 * H), lab(8 * H + dt)]
    )
    assert audit(tmp_path, review)["coverage"]["both_windows"] == expected


def test_stopped_flag_is_not_a_stop(tmp_path):
    result = audit(tmp_path, fixture(tmp_path, omit=("4",)))
    assert result["coverage"]["recorded_course"] == 1
    assert result["coverage"]["index_course"] == 0
    assert result["exclusions"]["missing_first_stop_stays"] == 1


@pytest.mark.parametrize(
    "edge",
    [
        ("0", "3570", H, "on"),
        ("0", "3570", H, "unknown"),
        ("0", "3570", 6 * H, "on"),
        ("0", "3569", H, "off"),
        ("0", "3569", 0, "on"),
    ],
)
def test_do_not_promote_later_course(tmp_path, edge):
    result = audit(tmp_path, fixture(tmp_path, extra=[edge]))
    assert result["stop"] == "no_resolved_stays"
    assert result["coverage"] is None


@pytest.mark.parametrize(
    "mark,unit,value",
    [
        ("unknown", "mg/dL", "3"),
        ("total_serum", "umol/L", "3"),
        ("total_serum", "mg/dL", "<3"),
        ("total_serum", "mg/dL", "nan"),
    ],
)
def test_uncertain_specimen_or_measurement(tmp_path, mark, unit, value):
    review = fixture(tmp_path, labs=[lab(5 * H), (7 * H, mark, unit, value)])
    assert audit(tmp_path, review)["stop"] == "no_paired_tsb"


def test_different_admission_and_infant(tmp_path):
    other = ["9", "1", "20", "50885", stamp(7 * H), "3", "3", "mg/dL"]
    result = audit(tmp_path, fixture(tmp_path, labs=[lab(5 * H)], other=[other]))
    assert result["coverage"]["follow_up"] == 0
    other[1:3] = ["2", "10"]
    with pytest.raises(ValueError):
        audit(tmp_path, fixture(tmp_path, other=[other]))


def test_conflict_and_duplicate(tmp_path):
    labs = [lab(5 * H), lab(7 * H), lab(7 * H)]
    assert audit(tmp_path, fixture(tmp_path, labs=labs))["reviewed"]["serum_times"] == 2
    labs.append((7 * H, "total_serum", "mg/dL", "4"))
    assert audit(tmp_path, fixture(tmp_path, labs=labs))["coverage"]["follow_up"] == 0


def test_review_is_bound_to_inputs(tmp_path):
    with pytest.raises(ValueError):
        audit(tmp_path, fixture(tmp_path, unit="NWARD"))
    review = fixture(tmp_path)
    del review["CHARTEVENTS"]["1"]
    with pytest.raises(ValueError):
        audit(tmp_path, review)
    review = fixture(tmp_path)
    fixture(tmp_path, omit=("4",))
    with pytest.raises(ValueError):
        audit(tmp_path, review)


def test_missing_device_history_and_unverified_stay(tmp_path):
    review = fixture(tmp_path)
    for key, value in [
        ("complete_device_history", False),
        ("verified_index_stays", []),
    ]:
        with pytest.raises(ValueError):
            audit(tmp_path, {**review, key: value})


def test_stratified_denominator(tmp_path):
    review = fixture(tmp_path)
    additions = {
        "ADMISSIONS": ["2", "30", stamp(0), stamp(96 * H)],
        "ICUSTAYS": [
            "2",
            "30",
            "31",
            "carevue",
            "NICU",
            "NICU",
            stamp(H),
            stamp(12 * H),
        ],
        "CHARTEVENTS": ["10", "2", "30", "31", "3569", stamp(2 * H), "anything", "Y"],
    }
    for name, row in additions.items():
        path = tmp_path / (name + ".csv")
        with path.open("a", newline="") as out:
            csv.writer(out).writerow(row)
        review["sha256"][name] = hashlib.sha256(path.read_bytes()).hexdigest()
    review["verified_index_stays"].append("31")
    review["CHARTEVENTS"]["10"] = "unknown"
    result = audit(tmp_path, review)
    assert result["candidate_rows_and_stays"]["prespecified_stays"] == 2
    assert result["exclusions"]["unresolved_device_stays"] == 1
    assert result["coverage"]["infants"] == result["coverage"]["both_windows"] == 1


def test_wrong_stay_early_candidate_blocks_later_course(tmp_path):
    review = fixture(tmp_path, extra=[("9", "3569", H, "on")])
    path = tmp_path / "CHARTEVENTS.csv"
    text = path.read_text().replace("9,1,10,11,3569", "9,1,10,22,3569")
    path.write_text(text)
    review["sha256"]["CHARTEVENTS"] = hashlib.sha256(path.read_bytes()).hexdigest()
    assert audit(tmp_path, review)["stop"] == "no_resolved_stays"


def test_review_checks_the_stream_read_by_the_parser(tmp_path, monkeypatch):
    review = fixture(tmp_path, labs=[lab(5 * H), lab(4 * H)])
    path = tmp_path / "LABEVENTS.csv"
    approved = path.read_bytes()
    changed = approved.replace(b"04:00:00", b"07:00:00")
    assert changed != approved and len(changed) == len(approved)
    alternate = tmp_path / "alternate.csv"
    alternate.write_bytes(changed)
    assert audit(tmp_path, review)["coverage"]["both_windows"] == 0

    # Only the parser gets the alternate stream. Both path checks see the original.
    original_open = Path.open
    reads = 0

    def substitute(file, *args, **kwargs):
        nonlocal reads
        if file == path:
            reads += 1
            if reads == 2:
                file = alternate
        return original_open(file, *args, **kwargs)

    monkeypatch.setattr(Path, "open", substitute)
    with pytest.raises(ValueError, match="Invalid extract or review"):
        audit(tmp_path, review)
    assert reads >= 2


@pytest.mark.parametrize("ending", [b"\n", b"\r\n", b"\r"])
def test_review_hashes_original_bytes(tmp_path, monkeypatch, ending):
    review = fixture(tmp_path)
    path = tmp_path / "LABEVENTS.csv"
    lines = path.read_bytes().splitlines()
    # Exercise quoted newlines and a field spanning several decoder buffers.
    lines[0] += b",NOTE"
    lines[1] += b',"' + b"x" * 40000 + ending + b'continued"'
    lines[2] += b",plain"
    raw = b"\xef\xbb\xbf" + ending.join(lines) + ending
    path.write_bytes(raw)
    review["sha256"]["LABEVENTS"] = hashlib.sha256(raw).hexdigest()

    def no_full_read(*args, **kwargs):
        pytest.fail("CSV hashing must not materialize the entire file")

    monkeypatch.setattr(Path, "read_bytes", no_full_read)
    assert audit(tmp_path, review)["coverage"]["both_windows"] == 1
