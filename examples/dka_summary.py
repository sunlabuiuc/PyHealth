"""Summarize only synthetic JSON lists from examples.dka_cascade.

Zhaojie Chai (@ZhaojieC).
Run python -m examples.dka_summary [file.json] or pipe the JSON list to stdin.
AP uses grouped recall steps. Brier alone cannot establish calibration.
"""

import argparse
import json
import math
import sys
from itertools import groupby, product
from pathlib import Path

ARMS = ("screen", "full_score")


def require(ok):
    if not ok:
        raise ValueError("inconsistent synthetic trace")


def probability(x):
    require(type(x) in (int, float) and 0 <= x <= 1)
    return x


def metrics(pairs):
    """Window metrics, ties grouped. Both rank metrics require two classes."""
    rows = sorted(pairs, reverse=True, key=lambda x: x[1])
    require(rows and all(type(y) is int and y in (0, 1) for y, _ in rows))
    p = sum(y for y, _ in rows)
    n = len(rows) - p
    brier = math.fsum((probability(x) - y) ** 2 for y, x in rows) / len(rows)
    auc = ap = None
    if p and n:
        wins = tp = fp = 0
        terms = []
        for _, group in groupby(rows, key=lambda x: x[1]):
            labels = [y for y, _ in group]
            a = sum(labels)
            b = len(labels) - a
            wins += b * (tp + a / 2)
            tp += a
            fp += b
            terms.append(a * tp / (tp + fp))
        ap = math.fsum(terms) / p
        auc = wins / (p * n)
    return {"auroc": auc, "ap": ap, "brier": brier}


def roster(d):
    train, val, test = d["patients"]
    require(list(map(len, (train, val, test))) == [12, 4, 4])
    require(set(train + val + test) == {f"p{i:02}" for i in range(20)})
    expected = {(s, "a", w, 1) for s in test for w in (1, 2)}
    m = d["metrics"]
    gate, cutoff = map(probability, (m["screen_cutoff"], m["confirm_cutoff"]))
    index, sent = {}, set()
    require(len(d["trace"]) == 8)
    for r in d["trace"]:
        k = tuple(r["key"])
        require(k in expected and k not in index and all(type(x) is int for x in k[2:]))
        require(type(r["label"]) is int and r["label"] in (0, 1))
        screen, full = (probability(r[f]) for f in ARMS)
        require(r["sent"] is (screen >= gate))
        c = r["conditional_score"]
        if r["sent"]:
            require(probability(c) == full)
            sent.add(k)
        else:
            require(c is None)
        require(r["positive"] is (r["sent"] and c >= cutoff))
        index[k] = r
    require(set(index) == expected)
    require(isinstance(d["calls"], dict))
    require(all(type(v) is int for v in d["calls"].values()))
    require(type(m["test_referrals"]) is int)
    require(
        len(sent)
        == len(d["referred_keys"])
        == d["calls"]["referred"]
        == m["test_referrals"]
    )
    require(sent == set(map(tuple, d["referred_keys"])))
    require(d["calls"]["full_reference"] == d["calls"]["screen"] == 8)
    return [[index[s, "a", w, 1] for w in (1, 2)] for s in sorted(test)]


def score(rows):
    return {arm: metrics([(r["label"], r[arm]) for r in rows]) for arm in ARMS}


def summarize(d):
    blocks = roster(d)
    rows = [r for block in blocks for r in block]
    point = score(rows)

    def operating(field, saved):
        counts = {
            name: sum(r["label"] == y and r[field] == pred for r in rows)
            for name, y, pred in (
                ("tp", 1, 1),
                ("fp", 0, 1),
                ("tn", 0, 0),
                ("fn", 1, 0),
            )
        }
        require(all(type(saved[k]) is int and saved[k] == v for k, v in counts.items()))
        positives = counts["tp"] + counts["fn"]
        counts["recall"] = counts["tp"] / positives if positives else None
        return counts

    screen = operating("sent", d["metrics"]["screen_only"])
    op = operating("positive", d["metrics"]["staged"])
    op.update(
        referrals=d["calls"]["referred"],
        screen_cutoff=d["metrics"]["screen_cutoff"],
        confirm_cutoff=d["metrics"]["confirm_cutoff"],
    )
    delta = {k: [] for k in point["screen"]}
    missing = {"no_positive": 0, "no_negative": 0}
    for draw in product(blocks, repeat=4):
        sample = [r for block in draw for r in block]
        positives = sum(r["label"] for r in sample)
        missing["no_positive"] += positives == 0
        missing["no_negative"] += positives == 8
        pair = score(sample)
        for k, x in pair["screen"].items():
            if x is not None:
                delta[k].append(pair["full_score"][k] - x)
    missing["fraction"] = sum(missing.values()) / 256
    differences = {
        k: {"defined": len(v), "mean": math.fsum(v) / len(v) if v else None}
        for k, v in delta.items()
    }
    return {
        "seed": d["seed"],
        "positives": sum(r["label"] for r in rows),
        "windows": 8,
        "point": point,
        "screen_gate": screen,
        "cascade": op,
        "draws": 256,
        "missing": missing,
        "paired_full_minus_screen": differences,
    }


def unique(pairs):
    result = dict(pairs)
    require(len(pairs) == len(result))
    return result


def decode(text):
    """Validate a complete list before emitting any summaries."""
    records = json.loads(
        text, object_pairs_hook=unique, parse_constant=lambda _: require(False)
    )
    require(isinstance(records, list) and 1 <= len(records) <= 3)
    seen = set()
    result = []
    for record in records:
        seed = record["seed"]
        require(type(seed) is int and seed in {42, 1337, 2024} and seed not in seen)
        require(record["status"] == "ok")
        seen.add(seed)
        result.append(summarize(record))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path)
    path = parser.parse_args().file
    try:
        text = path.read_text(encoding="utf-8") if path else sys.stdin.read()
        results = decode(text)
    except (OSError, KeyError, TypeError, ValueError, RecursionError):
        parser.error("expected a successful synthetic dka_cascade JSON list")
    print(json.dumps(results, allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
