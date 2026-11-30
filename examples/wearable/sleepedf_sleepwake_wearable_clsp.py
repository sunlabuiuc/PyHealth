"""Learning-rate/dropout comparisons on the existing PyHealth SleepEDFDataset.

Authors: Xiangwen Wang (xw120@illinois.edu), Qichang Liu (qichang4@illinois.edu).
Model paper: Contrastive Pretraining for Stress Detection with Multimodal
Wearable Sensor Data and Surveys (Yang, Yu, and Sano, CHIL 2025).
https://proceedings.mlr.press/v287/yang25a.html
Dataset: https://physionet.org/content/sleep-edfx/1.0.0/

Run a small offline check from the repository root::

    python examples/sleepedf_sleepwake_wearable_clsp.py --synthetic \
        --seeds 0 --epochs 1 --output /tmp/sleepedf-smoke

For real data, supply a SleepEDF root with SC-subjects.xls and sleep-cassette/.
The recorded pilot uses first nights of prespecified subjects 0 through 9 and
at most 256 evenly spaced scored windows per recording (no label-based sampling).
The example uses the upstream dataset and an example-local binary task adapter.
It compares learning rates 0.0003/0.001/0.003 and dropout 0/0.1, using
participant-level 60/20/20 splits and training-fitted quantile transforms.
Selection uses validation AUC only; test evaluation follows a saved selection.

This evaluates WearableCLSP's supervised encoder on sleep/wake classification,
not text contrastive pretraining, stress prediction, or transfer of fitted
LifeSnaps weights. Three RMS sensor channels and age/sex context are an explicit
adaptation. Raw files, caches, split identities and checkpoints remain local.
Synthetic inputs are software fixtures, not scientific results.
"""

import argparse
import contextlib
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lifesnaps_clsp_utils import TrainOnlyNormalizer, split_participants
from lifesnaps_stressdetection_wearable_clsp import metrics, train_stage
from lifesnaps_stressdetection_wearable_clsp_grid import select_candidate, write_csv
from sleepedf_sleepwake_utils import SleepWakeWindows, synthetic_sleepedf

from pyhealth.datasets import SleepEDFDataset, create_sample_dataset
from pyhealth.models import WearableCLSP
from pyhealth.utils import set_seed


def main() -> None:
    """Train without test scoring, then evaluate saved selections."""
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--root", type=Path)
    source.add_argument("--synthetic", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--max-windows", type=int, default=256)
    args = parser.parse_args()
    if args.epochs < 1 or len(set(args.seeds)) != len(args.seeds):
        parser.error("epochs must be positive and seeds unique")
    if (args.output / "plan.json").exists():
        parser.error("Use a fresh output directory; completed studies are immutable")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    plan = {
        "dataset": "existing PyHealth SleepEDFDataset",
        "task": "awake=1; scored sleep stages=0; unknown/movement omitted",
        "stage": "supervised; no text pretraining or transferred weights",
        "learning_rates": [0.0003, 0.001, 0.003],
        "dropout": [0.0, 0.1],
        "epochs": args.epochs,
        "batch_size": 128,
        "seeds": args.seeds,
        "max_windows_per_recording": args.max_windows,
        "sampling": "evenly spaced valid windows, without consulting labels",
        "selection": "validation AUC; ties smaller lr then smaller dropout",
        "synthetic": args.synthetic,
        "source_sha256": {
            str(path.name): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in [
                Path(__file__),
                directory / "sleepedf_sleepwake_utils.py",
                directory / "lifesnaps_stressdetection_wearable_clsp.py",
                directory.parents[1] / "pyhealth/models/wearable_clsp.py",
            ]
        },
    }
    (args.output / "plan.json").write_text(json.dumps(plan, indent=2))
    with tempfile.TemporaryDirectory(prefix="sleepedf-fixture-") as temporary:
        root = Path(temporary) if args.synthetic else args.root
        if args.synthetic:
            synthetic_sleepedf(root)
        elif not (root / "sleepedf-cassette-pyhealth.csv").exists():
            # Use the upstream metadata parser, then retain only downloaded records.
            SleepEDFDataset.__new__(SleepEDFDataset).prepare_metadata_cassette(
                str(root)
            )
            path = root / "sleepedf-cassette-pyhealth.csv"
            frame = pd.read_csv(path).dropna(subset=["signal_file", "label_file"])
            frame.to_csv(path, index=False)
        dataset = SleepEDFDataset(root=str(root), subset="cassette")
        samples = dataset.set_task(
            SleepWakeWindows(max_windows=args.max_windows, synthetic=args.synthetic)
        )
        records = [dict(samples[i]) for i in range(len(samples))]
        ids = np.asarray([str(r["patient_id"]) for r in records])
        raw_ts = np.stack([np.asarray(r["sensors"]) for r in records])
        raw_tab = np.stack([np.asarray(r["context"]) for r in records])
        labels = np.asarray([int(r["awake"]) for r in records])
        if not args.synthetic and len(set(ids)) < 6:
            raise ValueError("Use at least six participants for disjoint splits")
        (args.output / "data_summary.json").write_text(
            json.dumps(
                {
                    "participants": len(set(ids)),
                    "windows": len(labels),
                    "awake_windows": int(labels.sum()),
                    "sensor_shape": list(raw_ts.shape[1:]),
                    "context_fields": ["age", "sex"],
                },
                indent=2,
            )
        )
        rows, curves, selections, saved = [], [], {}, {}
        for seed in args.seeds:
            split = split_participants(ids, seed)
            tr, va, te = (split[k] for k in ["train", "validation", "test"])
            if any(len(np.unique(labels[r])) != 2 for r in [tr, va, te]):
                raise ValueError(
                    "Fixed split lacks both classes; do not select on test"
                )
            transform = TrainOnlyNormalizer().fit(raw_ts[tr], raw_tab[tr])
            ts, tab = transform.transform(raw_ts, raw_tab)
            schema = create_sample_dataset(
                [
                    {
                        "patient_id": ids[i],
                        "sensors": ts[i].tolist(),
                        "context": tab[i].tolist(),
                        "awake": int(labels[i]),
                    }
                    for i in tr
                ],
                {"sensors": "tensor", "context": "tensor"},
                {"awake": "binary"},
            )
            (args.output / f"split_seed{seed}.json").write_text(
                json.dumps({k: sorted(set(ids[v])) for k, v in split.items()})
            )
            (args.output / f"preprocessing_seed{seed}.json").write_text(
                json.dumps(transform.to_dict())
            )
            for lr in plan["learning_rates"]:
                for dropout in plan["dropout"]:
                    run_id = f"seed{seed}_lr{lr:g}_dropout{dropout:g}"
                    set_seed(seed)
                    model = WearableCLSP(
                        schema, channels=3, context_dim=2, dropout=dropout
                    )
                    with (
                        (args.output / f"{run_id}.log").open("w") as log,
                        contextlib.redirect_stdout(log),
                    ):
                        history = train_stage(
                            model,
                            "supervised",
                            ts[tr],
                            tab[tr],
                            labels[tr],
                            args.epochs,
                            lr,
                            128,
                            seed,
                            validation=(ts[va], tab[va], labels[va]),
                        )
                    validation = metrics(model, ts[va], tab[va], labels[va])
                    model.save_checkpoint(args.output / f"{run_id}.pt")
                    rows.append(
                        {
                            "seed": seed,
                            "run_id": run_id,
                            "lr": lr,
                            "dropout": dropout,
                            "budget_scale": 1,
                            "validation_auc": validation["roc_auc"],
                            "best_epoch": max(
                                history, key=lambda r: r["validation_auc"]
                            )["epoch"],
                            "epochs": args.epochs,
                        }
                    )
                    curves.extend({"run_id": run_id, **r} for r in history)
                    print(f"DONE {run_id} (validation only)", flush=True)
            selections[str(seed)] = select_candidate(
                [r for r in rows if r["seed"] == seed]
            )
            saved[seed] = (schema, ts, tab, va, te)
        write_csv(args.output / "validation_grid.csv", rows)
        write_csv(args.output / "learning_curves.csv", curves)
        (args.output / "selection.json").write_text(json.dumps(selections, indent=2))
        tests = []
        for seed in args.seeds:
            schema, ts, tab, va, te = saved[seed]
            baseline = next(
                r
                for r in rows
                if r["seed"] == seed and r["lr"] == 0.001 and r["dropout"] == 0.1
            )
            for role, choice in [
                ("default", baseline),
                ("selected", selections[str(seed)]),
            ]:
                model = WearableCLSP.load_checkpoint(
                    args.output / f"{choice['run_id']}.pt", schema
                ).eval()
                validation = metrics(model, ts[va], tab[va], labels[va])
                np.testing.assert_allclose(
                    validation["roc_auc"], choice["validation_auc"]
                )
                test = metrics(model, ts[te], tab[te], labels[te])
                tests.append(
                    {
                        **choice,
                        "role": role,
                        "test_auc": test["roc_auc"],
                        "test_n": test["n"],
                    }
                )
        write_csv(args.output / "selected_test.csv", tests)
        print("SleepEDF grid complete; selected checkpoints evaluated", flush=True)


if __name__ == "__main__":
    main()
