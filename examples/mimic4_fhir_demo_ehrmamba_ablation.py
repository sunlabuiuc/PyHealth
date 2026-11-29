"""Fast EHRMamba ablation on the MIMIC-IV FHIR Demo (.ndjson.gz).

Retrospective experiment: classify whether an encounter's length of stay
exceeds the cohort median using linked Condition diagnosis codes. Conditions
may be documented after admission, so this is NOT prospective prediction.

Run from PyHealth repository root:
  python examples/mimic4_fhir_demo_ehrmamba_ablation.py \
    --fhir-root data/mimic-iv-fhir-demo-2.1.0 --epochs 3

Requirements: pandas, numpy, scikit-learn, torch, local PyHealth.
"""
from __future__ import annotations

import argparse
import copy
import csv
import gzip
import json
import random
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import Subset

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import EHRMamba


def find_resources(root: Path, resource: str) -> list[Path]:
    """Find standard and MIMIC-prefixed FHIR NDJSON resources.

    Prefer the hospital resource (MimicEncounter / MimicCondition) over
    ED/ICU-specific files, which can have different encounter scopes.
    """
    expected = {resource.lower(), f"mimic{resource.lower()}"}
    matches = []
    for path in root.rglob("*"):
        if not path.is_file() or not path.name.lower().endswith((".ndjson.gz", ".ndjson")):
            continue
        stem = path.name.lower().split(".ndjson")[0]
        if stem in expected or any(stem.startswith(prefix + sep) for prefix in expected for sep in ("-", "_", ".")):
            matches.append(path)
    return sorted(matches)


def iter_resources(paths: list[Path]):
    for path in paths:
        opener = gzip.open if path.name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    item = json.loads(line)
                    if item.get("resourceType") == "Bundle":
                        for entry in item.get("entry", []):
                            resource = entry.get("resource", {})
                            if resource:
                                yield resource
                    else:
                        yield item


def reference_id(ref: object) -> str | None:
    if isinstance(ref, dict):
        ref = ref.get("reference")
    if not isinstance(ref, str) or not ref:
        return None
    return ref.rstrip("/").split("/")[-1].split("|")[0]


def parse_date(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def condition_codes(resource: dict) -> list[str]:
    codeable = resource.get("code") or {}
    result = []
    for coding in codeable.get("coding", []):
        code = coding.get("code")
        if code:
            system = (coding.get("system") or "unknown").rstrip("/").split("/")[-1]
            result.append(f"{system}:{code}")
    return result[:1]  # one token per condition, avoid duplicating synonymous codings


def build_samples(root: Path, max_codes: int, seed: int):
    encounter_files = find_resources(root, "Encounter")
    condition_files = find_resources(root, "Condition")
    if not encounter_files or not condition_files:
        available = sorted({p.name for p in root.rglob("*.ndjson.gz")})
        raise FileNotFoundError(
            "Need Encounter and Condition .ndjson.gz resources. "
            f"Found example filenames: {available[:20]}"
        )
    print(f"Encounter files: {len(encounter_files)}; Condition files: {len(condition_files)}")
    encounters = {}
    for e in iter_resources(encounter_files):
        if e.get("resourceType") != "Encounter":
            continue
        eid = e.get("id")
        pid = reference_id(e.get("subject"))
        period = e.get("period") or {}
        start, end = parse_date(period.get("start")), parse_date(period.get("end"))
        if not (eid and pid and start and end):
            continue
        try:
            los = (end - start).total_seconds() / 86400
        except TypeError:
            continue
        if not (0 <= los < 365):
            continue
        encounters[eid] = (pid, los)

    codes_by_encounter = defaultdict(list)
    n_conditions = 0
    for c in iter_resources(condition_files):
        if c.get("resourceType") != "Condition":
            continue
        n_conditions += 1
        eid = reference_id(c.get("encounter"))
        if eid in encounters:
            codes_by_encounter[eid].extend(condition_codes(c))
    print(f"Valid encounters with dates: {len(encounters)}; conditions read: {n_conditions}")
    print(f"Encounters with linked conditions: {len(codes_by_encounter)}")
    records = []
    for eid, (pid, los) in encounters.items():
        codes = list(dict.fromkeys(codes_by_encounter.get(eid, [])))[:max_codes]
        if codes:
            records.append((pid, eid, codes, los))
    if len(records) < 20:
        raise ValueError(
            f"Only {len(records)} encounters with linked diagnoses. "
            "Check Encounter/Condition references and FHIR resource coverage."
        )
    threshold = float(np.median([r[3] for r in records]))
    by_patient = defaultdict(list)
    for pid, eid, codes, los in records:
        by_patient[pid].append({
            "patient_id": str(pid), "visit_id": str(eid),
            "codes": codes, "label": int(los > threshold),
        })
    rng = random.Random(seed)
    samples = [rng.choice(v) for v in by_patient.values()]
    counts = Counter(s["label"] for s in samples)
    if min(counts.get(0, 0), counts.get(1, 0)) < 8:
        raise ValueError(f"Insufficient class counts after patient sampling: {dict(counts)}")
    return samples, threshold


def split_samples(samples: list[dict], seed: int):
    labels = np.asarray([s["label"] for s in samples], dtype=int)
    ids = np.arange(len(samples))
    train, held = train_test_split(ids, test_size=0.30, stratify=labels, random_state=seed)
    val, test = train_test_split(held, test_size=0.50, stratify=labels[held], random_state=seed)
    for name, subset in (("train", train), ("val", val), ("test", test)):
        print(f"{name}: n={len(subset)}, positive={int(labels[subset].sum())}")
    return train.tolist(), val.tolist(), test.tolist()


def evaluate(model, loader):
    model.eval()
    ys, ps = [], []
    total_loss, count = 0.0, 0
    with torch.no_grad():
        for batch in loader:
            result = model(**batch)
            y = result["y_true"].detach().reshape(-1).cpu().numpy()
            prob = result["y_prob"].detach().reshape(-1).cpu().numpy()
            ys.extend(y.tolist())
            ps.extend(prob.tolist())
            total_loss += float(result["loss"]) * len(y)
            count += len(y)
    y = np.asarray(ys, dtype=int)
    p = np.asarray(ps, dtype=float)
    pred = (p >= 0.5).astype(int)
    return {
        "loss": total_loss / count,
        "accuracy": float((pred == y).mean()),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y, p)) if y.sum() else float("nan"),
        "roc_auc": float(roc_auc_score(y, p)) if len(set(y)) == 2 else float("nan"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fhir-root", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-codes", type=int, default=48)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--output", type=Path, default=Path("mimic4_fhir_demo_ablation.csv"))
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.max_codes) < 1:
        parser.error("epochs, batch-size, and max-codes must be positive")
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    samples, threshold = build_samples(args.fhir_root, args.max_codes, args.seed)
    train_ids, val_ids, test_ids = split_samples(samples, args.seed)
    print(f"Retrospective outcome: encounter LOS > {threshold:.3f} days")
    print(f"Total patients: {len(samples)}")
    dataset = create_sample_dataset(
        samples=samples,
        input_schema={"codes": "sequence"},
        output_schema={"label": "binary"},
        dataset_name="mimic4_fhir_demo_los",
    )
    loaders = {
        "train": get_dataloader(Subset(dataset, train_ids), batch_size=args.batch_size, shuffle=True),
        "val": get_dataloader(Subset(dataset, val_ids), batch_size=args.batch_size, shuffle=False),
        "test": get_dataloader(Subset(dataset, test_ids), batch_size=args.batch_size, shuffle=False),
    }
    configs = [
        ("baseline", 16, 1, 4, 0.0, 0.003),
        ("wider", 32, 1, 4, 0.0, 0.003),
        ("deeper", 16, 2, 4, 0.0, 0.003),
        ("larger_state", 16, 1, 8, 0.0, 0.003),
        ("dropout", 16, 1, 4, 0.2, 0.003),
        ("lower_lr", 16, 1, 4, 0.0, 0.001),
    ]
    rows = []
    for name, dim, layers, state, dropout, lr in configs:
        torch.manual_seed(args.seed)
        model = EHRMamba(
            dataset=dataset, embedding_dim=dim, num_layers=layers,
            state_dim=state, dropout=dropout,
        )
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        best_loss, best_weights = float("inf"), None
        start = time.perf_counter()
        for epoch in range(args.epochs):
            model.train()
            for batch in loaders["train"]:
                optimizer.zero_grad()
                loss = model(**batch)["loss"]
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Nonfinite loss for {name}")
                loss.backward()
                optimizer.step()
            val = evaluate(model, loaders["val"])
            if val["loss"] < best_loss:
                best_loss = val["loss"]
                best_weights = copy.deepcopy(model.state_dict())
            print(f"{name}: epoch {epoch+1}/{args.epochs}, val_loss={val['loss']:.4f}", flush=True)
        model.load_state_dict(best_weights)
        test = evaluate(model, loaders["test"])
        row = {
            "config": name, "embedding_dim": dim, "num_layers": layers,
            "state_dim": state, "dropout": dropout, "learning_rate": lr,
            "epochs": args.epochs, "seed": args.seed, "patients": len(samples),
            "train_n": len(train_ids), "val_n": len(val_ids), "test_n": len(test_ids),
            "los_threshold_days": round(threshold, 4),
            "parameters": sum(p.numel() for p in model.parameters()),
            "best_val_loss": round(best_loss, 5),
            **{f"test_{k}": round(v, 5) for k, v in test.items()},
            "seconds": round(time.perf_counter() - start, 2),
        }
        rows.append(row)
        print(row, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {args.output}")
    print("Limitations: retrospective labels, discharge-time coding, small demo cohort.")
    print("Vocabulary is constructed across splits; not an inductive clinical benchmark.")


if __name__ == "__main__":
    main()
