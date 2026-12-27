"""Build the RQ3 main table from matched PyHealth benchmark results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

METRICS = ("AUROC", "AUPRC", "ECE")
DEFAULT_KEYS = ("roc_auc", "pr_auc", "ece")
IDENTITY = ("dataset", "task", "shift", "family", "model")
COLUMNS = ("id", "shifted", "shifted_minus_id")


def read_scores(path, keys):
    """Extract aggregate test metrics for each training seed, never predictions."""
    data = json.loads(path.read_text(encoding="utf-8"))
    seeds = data["metadata"]["seeds"]
    if len(seeds) < 2:
        raise ValueError(f"{path}: at least two training seeds are required")
    scores = {}
    for seed, entry in seeds.items():
        row = []
        for key in keys:
            value = entry["metrics"].get(key)
            if type(value) not in (float, int) or not 0 <= value <= 1:
                raise ValueError(f"{path}: missing or invalid {key} for seed {seed}")
            row.append(value)
        scores[seed] = row
    return scores


def summarize(source, target, draws, seed):
    """Return metric x condition x (mean, low, high), resampling paired seeds."""
    if source.keys() != target.keys():
        raise ValueError("In-distribution and shifted seed sets must match")
    ids = sorted(source)
    a = np.array([source[i] for i in ids])
    b = np.array([target[i] for i in ids])
    values = np.stack((a, b, b - a), axis=-1)
    rng = np.random.default_rng(seed)
    indices = rng.integers(len(ids), size=(draws, len(ids)))
    means = values[indices].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975], axis=0)
    return np.stack((values.mean(axis=0), low, high), axis=-1)


def build_table(manifest, draws=10000, seed=0, keys=DEFAULT_KEYS):
    """Keep distinct models and shifts separate even within a family."""
    if draws < 2 or len(keys) != 3 or len(set(keys)) != 3:
        raise ValueError("Provide at least two draws and three distinct metric keys")
    pairs = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("Expected a nonempty JSON array of comparisons")
    seen = set()
    rows = []
    for pair in pairs:
        identity = tuple(pair[key].strip() for key in IDENTITY)
        if not all(identity) or identity in seen:
            raise ValueError(f"Incomplete or duplicate comparison: {identity}")
        seen.add(identity)
        source = (manifest.parent / pair["id"]).resolve()
        target = (manifest.parent / pair["shifted"]).resolve()
        if source == target:
            raise ValueError("The two result files must be distinct")
        a = read_scores(source, keys)
        b = read_scores(target, keys)
        estimates = summarize(a, b, draws, seed)
        for metric, stats in zip(METRICS, estimates):
            row = dict(zip(IDENTITY, identity))
            row.update(metric=metric, n_seeds=len(a))
            for column, numbers in zip(COLUMNS, stats):
                for suffix, value in zip(("mean", "low95", "high95"), numbers):
                    row[f"{column}_{suffix}"] = f"{value:.8f}"
            rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--draws", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--keys", nargs=3, default=DEFAULT_KEYS, metavar=METRICS)
    args = parser.parse_args()
    try:
        rows = build_table(args.manifest, args.draws, args.seed, args.keys)
        with args.output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (KeyError, TypeError, AttributeError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
