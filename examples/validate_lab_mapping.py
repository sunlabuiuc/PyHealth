# Zhaojie Chai (ZhaojieC)
"""Offline numerical lab mapping validation for the public demo example."""

import argparse
import hashlib
import json
import math
from collections import defaultdict
from datetime import datetime, timedelta
from itertools import pairwise
from numbers import Integral
from pathlib import Path

from pyhealth.models.clmbr import CLMBRTokenizer
from pyhealth.models.ehr_fm import HF_EHR_SPECIAL_TOKENS, HFEHRTokenizer, as_value


def require(ok):
    if not ok:
        raise ValueError("Invalid lab mapping or observation window")


def unique(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result)
        result[key] = value
    return result


def unpack(raw):
    try:
        import msgpack
    except ImportError:
        import ormsgpack

        doc = ormsgpack.unpackb(raw)
        # This decoder has no object_pairs_hook. Reject lossy round trips.
        require(ormsgpack.packb(doc) == raw)
        return doc
    return msgpack.unpackb(raw, raw=False, object_pairs_hook=unique)


def valid(text):
    return (
        type(text) is str
        and text
        and text.isprintable()
        and text.strip() == text
        and text.strip("[]<>").upper()
        not in {
            "",
            "NONE",
            "UNKNOWN",
            "UNK",
            "NULL",
            "PAD",
            "OOV",
            "MASK",
            "CLS",
            "SEP",
            "BOS",
            "EOS",
            "NAN",
            "N/A",
            "NA",
            "UNUSED",
            "MISSING",
        }
    )


def preflight(rows):
    for row in rows:
        end = row["end"]
        require(isinstance(end, datetime) or type(end) is int)
        lower = end - timedelta(hours=48) if isinstance(end, datetime) else None
        previous = None
        for t, _, _, _ in row["events"]:
            require(type(t) is type(end) and t <= end and (lower is None or t >= lower))
            require(previous is None or previous <= t)
            previous = t


class Local:
    """Only accept the unique, independently expected native numerical bin."""

    def __init__(self, model, entries, bins, hf):
        self.model = model
        self.entries = entries
        self.bins = bins
        self.hf = hf
        self.source_digests = None

    def __len__(self):
        return len(self.model)

    def event_to_id(self, code, value=None):
        if not isinstance(value, tuple) or len(value) != 2:
            return None
        raw, unit = value
        pair = self.entries.get(code)
        if pair is None or unit != pair["unit"]:
            return None
        v = as_value(raw)
        if type(v) is not float or not math.isfinite(v):
            return None
        target = pair["code"]
        matches = [
            i
            for lo, hi, i in self.bins[target]
            if lo <= v and (v < hi or self.hf and v == hi)
        ]
        if len(matches) != 1:
            return None
        found = self.model.event_to_id(target, raw)
        if found is None:
            return None
        require(
            isinstance(found, Integral)
            and not isinstance(found, bool)
            and 0 <= found < len(self)
            and found == matches[0]
        )
        return int(found)


def build(kind, raw, spec):
    require(kind in ("CLMBR", "HFEHR") and set(spec) == {"kind", "sha256", "items"})
    require(spec["kind"] == kind and spec["sha256"] == hashlib.sha256(raw).hexdigest())
    entries = spec["items"]
    require(isinstance(entries, dict) and entries)
    targets = {}
    for key, pair in entries.items():
        require(
            key.startswith("lab/") and valid(key[4:]) and set(pair) == {"code", "unit"}
        )
        code, unit = pair["code"], pair["unit"]
        require(valid(code) and valid(unit) and code not in targets)
        targets[code] = unit
    hf = kind == "HFEHR"
    if hf:
        doc = json.loads(raw, object_pairs_hook=unique)
        model = HFEHRTokenizer(doc)
        tokens = doc["tokens"] if isinstance(doc, dict) else doc
        require(len(set(model.vocab)) == len(model.vocab))
        offset = len(HF_EHR_SPECIAL_TOKENS)
    else:
        doc = unpack(raw)
        require(doc.get("is_hierarchical", False) is False)
        model = CLMBRTokenizer(doc)
        tokens = doc["vocab"]
        offset = 0
    bins = defaultdict(list)
    reserved = set(range(offset))
    if isinstance(doc, dict):
        for field in (
            "pad_token_id",
            "unk_token_id",
            "oov_token_id",
            "pad_id",
            "unk_id",
            "oov_id",
        ):
            index = doc.get(field)
            if index is not None:
                require(type(index) is int and 0 <= index < len(model))
                reserved.add(index)
    for i, token in enumerate(tokens, offset):
        code = token.get("code" if hf else "code_string")
        if code not in targets or token["type"] != (
            "numerical_range" if hf else "numeric"
        ):
            continue
        require(i not in reserved)
        item = token["tokenization"] if hf else token
        require(item.get("unit", targets[code]) == targets[code])
        lo, hi = (
            (item["range_start"], item["range_end"])
            if hf
            else (item["val_start"], item["val_end"])
        )
        require(type(lo) in (float, int) and type(hi) in (float, int))
        require(float(lo) < float(hi))
        bins[code].append((float(lo), float(hi), i))
    require(set(bins) == set(targets))
    for ranges in bins.values():
        ranges.sort()
        require(all(a[1] <= b[0] for a, b in pairwise(ranges)))
    adapter = Local(model, entries, bins, hf)
    # Probe each declared bin, including unbounded outer bins.
    for key, pair in entries.items():
        for lo, hi, index in bins[pair["code"]]:
            probe = math.nextafter(lo, hi)
            if probe == hi:
                probe = lo
            require(math.isfinite(probe))
            require(adapter.event_to_id(key, (probe, pair["unit"])) == index)
    return adapter, tuple(sorted(reserved))


def local(kind, path, contract):
    if path is None or not path.is_file():
        return "unavailable_no_file", None, ()
    if contract is None or not contract.is_file():
        return "unavailable_no_contract", None, ()
    try:
        raw, mapping = path.read_bytes(), contract.read_bytes()
        model, reserved = build(
            kind, raw, json.loads(mapping, object_pairs_hook=unique)
        )
        # Record the exact bytes parsed, even if either path changes later.
        model.source_digests = (
            hashlib.sha256(raw).hexdigest(),
            hashlib.sha256(mapping).hexdigest(),
        )
        return "local_file_user_attested", model, reserved
    except ImportError:
        return "unavailable_dependency", None, ()
    except Exception:  # noqa: BLE001 - never include file contents in errors
        return "unavailable_invalid_or_unsupported", None, ()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["CLMBR", "HFEHR"])
    parser.add_argument("--file", type=Path)
    parser.add_argument("--contract", type=Path)
    args = parser.parse_args()
    status, model, _ = local(args.kind, args.file, args.contract)
    print(json.dumps({"kind": args.kind, "status": status, "coverage": None}))
    if model is None:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
