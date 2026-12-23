# Zhaojie Chai (ZhaojieC)
"""Pre-tokenization feasibility check. Never assign token IDs from this table."""

import csv
import re
from collections import Counter, defaultdict

from examples.demo_lab_coverage import check, digest, read

CHECKS = {
    "d_labitems_to_loinc.csv": (
        "0c7741d7a1808ec3eb77c9bebe8ebc9494cc5934bbee5f50a3c0d988d0ad4d0f"
    ),
    "lab_itemid_to_loinc.csv": (
        "2e4994fa858b55cae48286728fb6ba8dde019716080e34759fbde3d604d8ce64"
    ),
}


def dictionary(records, key):
    output = {}
    for row in records:
        check(row[key].isdecimal() and row[key] not in output)
        output[row[key]] = row
    return output


def candidate(meta, a, b, units):
    """Exclude ambiguous links, not an assertion of semantic equivalence."""
    if not a or not b:
        return None
    code = a["omop_concept_code"]
    unit = a["valueuom"]
    fields = ("label", "category", "fluid")
    if not all(meta[k] and meta[k] == a[k] == b[k] for k in fields):
        return None
    if not (
        a["omop_standard_concept"] == "S"
        and a["omop_domain_id"] == "Measurement"
        and a["omop_vocabulary_id"] == "LOINC"
        and a["sssom_subject_source_version"] == "MIMIC-IV v2.0"
        and a["common_vocabulary_version"] == b["loinc_version"] == "2.71"
        and a["sssom_confidence"] in {"", "1"}
        and not a["sssom_comment"].strip()
        and a["sssom_reviewer_id"]
        and re.fullmatch(r"[0-9]+-[0-9]", code)
        and b["loinc"] in {"", code}
        and not b["notes"].strip()
        and unit not in ("", "N/A", "unknown")
        and units == {unit}
        and unit == b["valueuom"]
    ):
        return None
    return code


def audit(root, metadata, windows):
    source = dictionary(read(metadata), "itemid")
    tables = []
    for name, expected in CHECKS.items():
        file = root / name
        check(not file.is_symlink() and digest(file) == expected)
        with file.open(encoding="utf-8", newline="") as handle:
            tables.append(
                dictionary(
                    csv.DictReader(handle),
                    "itemid"
                    if name.startswith("lab_")
                    else "itemid (omop_source_code)",
                )
            )
    a, b = tables
    counts = Counter()
    units = defaultdict(set)
    for row in windows:
        for _, raw, _, unit in row["events"]:
            check(raw.startswith("lab/") and raw[4:] in source)
            key = raw[4:]
            counts[key] += 1
            units[key].add(unit)
    links = {k: candidate(source[k], a.get(k), b.get(k), units[k]) for k in counts}
    many = Counter(links.values())
    eligible = {k for k, code in links.items() if code and many[code] == 1}
    # These are input diagnostics over the complete demo. Never fit a mapper
    # or a codebook from this screen or reuse these decisions in any split.
    return {
        "boundary": "descriptive only, MIMIC-IV v2.0 source vs demo 2.2",
        "dictionary_sha256": CHECKS,
        "distinct_items": len(counts),
        "opportunities": sum(counts.values()),
        "candidate_items": len(eligible),
        "candidate_observations": sum(counts[k] for k in eligible),
        "pretrained_coverage": None,
        "contract_generated": False,
    }
