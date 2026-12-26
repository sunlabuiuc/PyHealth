"""Audit reviewed MIMIC-III neonatal phototherapy and bilirubin CSVs locally.

Zhaojie Chai (@ZhaojieC).
"""

import argparse
import csv
import hashlib
import io
import json
from collections import Counter, defaultdict
from datetime import datetime
from math import isfinite
from pathlib import Path
from runpy import run_path

MODULE = (
    Path(__file__).resolve().parents[1] / "pyhealth/benchmarks/neonatal_coverage.py"
)
API = run_path(str(MODULE))
STAY = API["NeonatalStay"]
COVER = API["neonatal_coverage"]
TABLES = {
    "ADMISSIONS": "SUBJECT_ID HADM_ID ADMITTIME DISCHTIME",
    "ICUSTAYS": (
        "SUBJECT_ID HADM_ID ICUSTAY_ID DBSOURCE "
        "FIRST_CAREUNIT LAST_CAREUNIT INTIME OUTTIME"
    ),
    "CHARTEVENTS": "ROW_ID SUBJECT_ID HADM_ID ICUSTAY_ID ITEMID CHARTTIME",
    "LABEVENTS": "ROW_ID SUBJECT_ID HADM_ID ITEMID CHARTTIME VALUE VALUENUM VALUEUOM",
}
DEVICES = {"3569": "blanket", "3570": "light"}


def require(ok):
    if not ok:
        raise ValueError("Invalid extract or review")


def unique(pairs):
    out = {}
    for key, value in pairs:
        require(key not in out)
        out[key] = value
    return out


def time(value):
    return datetime.strptime(value, "%Y-%m-%d %H:%M:%S")


def seconds(value, origin):
    return int((time(value) - origin).total_seconds())


class DigestReader(io.RawIOBase):
    """Hash the raw bytes delivered to the CSV decoder, including any BOM."""

    def __init__(self, source):
        self.source = source
        self.digest = hashlib.sha256()

    def readable(self):
        return True

    def readinto(self, buffer):
        size = self.source.readinto(buffer)
        if size:
            self.digest.update(memoryview(buffer)[:size])
        return size


def body(root, table, review):
    path = root / (table + ".csv")
    with (
        path.open("rb") as source,
        DigestReader(source) as stream,
        io.TextIOWrapper(
            io.BufferedReader(stream), encoding="utf-8-sig", newline=""
        ) as f,
    ):
        reader = csv.DictReader(f, strict=True)
        keys = reader.fieldnames or []
        require(len(keys) == len(set(keys)) and set(TABLES[table].split()) <= set(keys))
        for row in reader:
            require(None not in row and None not in row.values())
            yield row
        if review is not None:
            require(stream.digest.hexdigest() == review["sha256"][table])


def hashes(root):
    result = {}
    for table in TABLES:
        with (root / (table + ".csv")).open("rb") as source:
            result[table] = hashlib.file_digest(source, "sha256").hexdigest()
    return result


def key(row):
    return row["SUBJECT_ID"], row["HADM_ID"]


def courses(edges):
    """Use the union of verified device intervals. Reject ambiguous transitions."""
    active = set()
    result = []
    for tick, changes in sorted(edges.items()):
        kinds = {kind for _, kind in changes}
        if len(kinds) != 1:
            return None
        devices = {device for device, _ in changes}
        if kinds == {"on"}:
            if active & devices:
                return None
            if not active:
                start = tick
            active.update(devices)
        else:
            if not devices <= active:
                return None
            active.difference_update(devices)
            if not active:
                result.append((start, tick))
    if active:
        result.append((start, None))
    return result


def audit(root, review=None):
    if review is not None:
        require(review["sha256"] == hashes(root))
    raw, rejected = Counter(), Counter()
    origins, owners, stays = {}, {}, {}
    for r in body(root, "ADMISSIONS", review):
        p, a = key(r)
        require(p.strip() and a.strip() and a not in owners)
        owners[a] = p
        origin = time(r["ADMITTIME"])
        discharge = seconds(r["DISCHTIME"], origin)
        require(discharge > 0)
        origins[p, a] = (origin, discharge)
    infants = set()
    for r in body(root, "ICUSTAYS", review):
        p, a = key(r)
        uid = r["ICUSTAY_ID"]
        require(
            p not in infants and uid.strip() and uid not in stays and (p, a) in origins
        )
        infants.add(p)
        origin, discharge = origins[p, a]
        lo, hi = (seconds(r[k], origin) for k in ("INTIME", "OUTTIME"))
        require(0 <= lo < hi <= discharge)
        require(r["DBSOURCE"].lower() == "carevue")
        require(r["FIRST_CAREUNIT"] == r["LAST_CAREUNIT"] == "NICU")
        stays[uid] = STAY(p, a, lo, hi, discharge)
    require(stays)
    selected = {(s.infant, s.admission): uid for uid, s in stays.items()}
    raw["prespecified_stays"] = len(stays)
    index_admissions = {a for _, a in selected}
    pending = defaultdict(list)
    for table, items in [("CHARTEVENTS", DEVICES), ("LABEVENTS", {"50885"})]:
        ids = set()
        for r in body(root, table, review):
            if r["ITEMID"] not in items:
                continue
            rid = r["ROW_ID"]
            require(rid.strip() and rid not in ids)
            ids.add(rid)
            raw[DEVICES.get(r["ITEMID"], "total_bilirubin")] += 1
            if key(r) not in selected:
                # Never discard a conflicting owner of an index admission.
                require(r["HADM_ID"] not in index_admissions)
                if table == "CHARTEVENTS" and r["SUBJECT_ID"] in infants:
                    require(
                        r["HADM_ID"] and owners.get(r["HADM_ID"]) == r["SUBJECT_ID"]
                    )
                require(r.get("ICUSTAY_ID") not in stays)
                rejected["outside_index_pair"] += 1
                continue
            uid = selected[key(r)]
            pending[uid].append((table, r))
            raw["matched_" + table] += 1
    out = {"candidate_rows_and_stays": raw, "exclusions": rejected, "coverage": None}
    if review is None:
        return dict(out, stop="no_local_review")
    require(review["sha256"] == hashes(root))
    require(review["verified_index_stays"] == sorted(stays))
    require(review["complete_device_history"] is True)
    for table in ("CHARTEVENTS", "LABEVENTS"):
        require(isinstance(review[table], dict))
        require(
            set(review[table])
            == {
                r["ROW_ID"]
                for entries in pending.values()
                for name, r in entries
                if name == table
            }
        )
    eligible, therapy, serum = [], [], []
    confirmed = Counter()
    out["reviewed"] = confirmed
    for uid, stay in stays.items():
        p, a = stay.infant, stay.admission
        origin, _ = origins[p, a]
        edges = defaultdict(set)
        labs = defaultdict(set)
        blocked = False
        for table, r in pending[uid]:
            action = review[table][r["ROW_ID"]]
            if table == "CHARTEVENTS":
                require(action in ("on", "off", "non_event", "unknown"))
                if action == "non_event":
                    continue
                if action == "unknown" or r["ICUSTAY_ID"] != uid:
                    blocked = True
                    continue
                tick = seconds(r["CHARTTIME"], origin)
                if not stay.icu_start <= tick <= stay.icu_end or (
                    tick == stay.icu_end and action == "on"
                ):
                    blocked = True
                    continue
                confirmed[DEVICES[r["ITEMID"]] + "_" + action + "_rows"] += 1
                edges[tick].add((DEVICES[r["ITEMID"]], action))
            else:
                require(action in ("total_serum", "unknown", "non_event"))
                if action != "total_serum":
                    rejected["unconfirmed_tsb_rows"] += 1
                    continue
                try:
                    tick = seconds(r["CHARTTIME"], origin)
                    value = float(r["VALUENUM"])
                    require(
                        isfinite(value) and value > 0 and float(r["VALUE"]) == value
                    )
                    require(r["VALUEUOM"].strip().lower() == "mg/dl")
                    require(0 <= tick <= stay.discharge)
                except ValueError:
                    rejected["invalid_tsb_rows"] += 1
                    continue
                labs[tick].add(value)
        intervals = courses(edges)
        if blocked or intervals is None:
            rejected["unresolved_device_stays"] += 1
            continue
        eligible.append(stay)
        if not intervals:
            rejected["no_confirmed_start_stays"] += 1
        if intervals and intervals[0][1] is None:
            rejected["missing_first_stop_stays"] += 1
        therapy.extend((p, a, start, end) for start, end in intervals)
        for tick, values in labs.items():
            if len(values) != 1:
                rejected["conflicting_tsb_times"] += 1
                continue
            serum.append((p, a, tick, values.pop()))
    confirmed["evaluable_stays"] = len(eligible)
    confirmed["course_starts"] = len(therapy)
    confirmed["serum_times"] = len(serum)
    if not eligible:
        return dict(out, stop="no_resolved_stays")
    counts = COVER(eligible, therapy, serum)
    out["coverage"] = counts
    if not counts["index_course"]:
        reason = "no_complete_index_course"
    elif not counts["both_windows"]:
        reason = "no_paired_tsb"
    else:
        reason = "coverage_only"
    return dict(out, stop=reason)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--review", type=Path)
    args = parser.parse_args()
    try:
        review = None
        if args.review:
            review = json.loads(
                args.review.read_text(encoding="utf-8"), object_pairs_hook=unique
            )
            require(isinstance(review, dict))
        result = audit(args.folder, review)
    except (OSError, KeyError, ValueError, TypeError, OverflowError, csv.Error):
        print(json.dumps({"stop": "invalid_extract_or_review", "coverage": None}))
        return 2
    print(json.dumps(result, sort_keys=True))
    return 0 if result["stop"] == "coverage_only" else 1


if __name__ == "__main__":
    raise SystemExit(main())
