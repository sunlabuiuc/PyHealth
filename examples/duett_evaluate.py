"""Evaluate trained DuETT checkpoints, XGBoost baselines and raw missingness.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

From the checkout root (needs the optional xgboost package)::

    python examples/duett_evaluate.py --device cuda
    python examples/duett_evaluate.py --synthetic --device cpu

The real workflow reads existing A/B/C checkpoints without DuETT retraining.
It fits two fixed 200-tree PyHealth XGBoost baselines on clean training data.
A/C share each raw-observation corruption at 10/30/50%, seeds 0/1/2. Clean
evaluation occurs once. The synthetic workflow creates tiny offline training
artifacts first and uses ten-tree baselines, solely as an integration check.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import polars as pl
import torch
from duett_evaluation import (
    INPUTS,
    METRIC_ESTIMATOR,
    array_dataset,
    binary_scores,
    fingerprint,
    load_arrays,
    paired_differences,
    predict_binary,
    rebuild_test,
    save_predictions,
    summarize_conditions,
    tree_dataset,
)
from duett_training import _json, _save_checkpoint
from physionet2012_duett_preprocessing import _run, _synthetic_root

from pyhealth.data import Patient
from pyhealth.datasets import PhysioNet2012Dataset, SampleDataset
from pyhealth.models import BaseModel, DuETT, XGBoostModel
from pyhealth.tasks import DuETTPreprocessor, PhysioNet2012DuETTMortality


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _synthetic_training(args: argparse.Namespace) -> None:
    root = args.output_dir / "synthetic_raw"
    _synthetic_root(root)
    args.root = root
    args.real32, args.real16 = (
        args.output_dir / f"synthetic{bins}" for bins in (32, 16)
    )
    args.runs_dir = args.output_dir / "synthetic_runs"
    for bins, output in ((32, args.real32), (16, args.real16)):
        options = argparse.Namespace(
            output_dir=output,
            cache_dir=args.cache_dir,
            bins=bins,
            split_seed=0,
            train_limit=2000,
            clip=5.0,
            splits=None if bins == 32 else args.real32 / "splits.json",
            preprocessing=None,
            missingness_rate=0.0,
            corruption_seed=0,
            download=False,
            sets=["a"],
        )
        _run(options, root, synthetic=True)
    workflow = Path(__file__).with_name("physionet2012_mortality_duett.py")
    for run_id, folder, mode in (
        ("A", args.real32, "counts"),
        ("B", args.real16, "counts"),
        ("C", args.real32, "presence"),
    ):
        output = args.runs_dir / run_id
        output.mkdir(parents=True)
        command = [
            sys.executable,
            str(workflow),
            "--preprocessed-dir",
            str(folder),
            "--output-dir",
            str(output),
            "--tiny",
            "--device",
            "cpu",
            "--count-mode",
            mode,
            "--batch-size",
            "8",
            "--seed",
            "2020",
        ]
        with (output / "training.log").open("w") as log:
            subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


def _load_runs(args: argparse.Namespace) -> tuple[dict, dict]:
    prepared = {}
    for bins, folder in ((32, args.real32), (16, args.real16)):
        schema, cohort, splits = (
            _read(folder / f"{name}.json")
            for name in ("preprocessing", "cohort", "splits")
        )
        prep = DuETTPreprocessor.from_dict(schema)
        if (
            prep.n_bins != bins
            or cohort["synthetic"] != args.synthetic
            or cohort["missingness_rate"] != 0
        ):
            raise ValueError(
                "Expected clean prepared data with matching synthetic/bin settings"
            )
        arrays = {
            part: load_arrays(folder / f"{part}.npz")
            for part in ("train", "val", "test")
        }
        flat = []
        for part, data in arrays.items():
            if data["patient_ids"].tolist() != splits[part]:
                raise ValueError(f"{part} arrays do not match ordered split IDs")
            if data["values"].shape[1:] != (bins, len(prep.variables)):
                raise ValueError(
                    "Prepared feature dimensions do not match preprocessing"
                )
            flat.extend(splits[part])
        if (
            len(set(flat)) != len(flat)
            or sorted(splits["train"]) != schema["training_patient_ids"]
        ):
            raise ValueError(
                "Training/preprocessing IDs or patient separation mismatch"
            )
        prepared[bins] = {
            "folder": folder,
            "schema": schema,
            "prep": prep,
            "cohort": cohort,
            "splits": splits,
            "arrays": arrays,
            "train_dataset": array_dataset(arrays["train"]),
        }
    if prepared[16]["splits"] != prepared[32]["splits"]:
        raise ValueError("A/B/C must share identical split manifests")
    for part in ("train", "val", "test"):
        for key in ("patient_ids", "mortality", "static"):
            np.testing.assert_array_equal(
                prepared[16]["arrays"][part][key], prepared[32]["arrays"][part][key]
            )
    for key in (
        "variables",
        "static_features",
        "clip",
        "aggregation",
        "bin_time_units",
        "schema_version",
        "observation_hours",
    ):
        if prepared[16]["schema"][key] != prepared[32]["schema"][key]:
            raise ValueError(f"16/32-bin schema mismatch: {key}")

    def raw_hashes(prepared_data: dict) -> dict:
        return {
            key: value
            for key, value in prepared_data["cohort"]["source_sha256"].items()
            if key.startswith(("set-", "Outcomes-"))
        }

    if raw_hashes(prepared[16]) != raw_hashes(prepared[32]):
        raise ValueError("Prepared source archive hashes differ")
    runs = {}
    for run_id, bins, mode in (
        ("A", 32, "counts"),
        ("B", 16, "counts"),
        ("C", 32, "presence"),
    ):
        folder = args.runs_dir / run_id
        result = _read(folder / "results.json")
        data = prepared[bins]
        if (
            result["bins"] != bins
            or result["count_mode"] != mode
            or result["synthetic"] != args.synthetic
        ):
            raise ValueError(f"Wrong configuration in run {run_id}")
        for name, expected in result["data_fingerprints"].items():
            if fingerprint(data["folder"] / name) != expected:
                raise ValueError(f"Training data fingerprint mismatch: {run_id}/{name}")
        model_source = Path(__file__).resolve().parents[1] / "pyhealth/models/duett.py"
        if (
            fingerprint(model_source)
            != result["source_fingerprints"]["pyhealth/models/duett.py"]
        ):
            raise ValueError("Model implementation changed since training")
        checkpoint = folder / "finetune_averaged.pt"
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if (
            not saved.get("inference_only")
            or saved["architecture_version"] != DuETT.architecture_version
            or saved["model_config"] != result["model_config"]
            or saved["preprocessing"] != data["schema"]
            or saved["model_config"]["pretrain"]
        ):
            raise ValueError(f"Invalid selected mortality checkpoint for {run_id}")
        model = DuETT(data["train_dataset"], **saved["model_config"]).to(args.device)
        model.load_state_dict(saved["model_state"], strict=True)
        runs[run_id] = {
            "model": model,
            "result": result,
            "checkpoint": checkpoint,
            "checkpoint_sha256": fingerprint(checkpoint),
            "prepared": data,
        }
    return runs, prepared


def _raw_records(args: argparse.Namespace, data: dict) -> tuple[dict, dict]:
    """Load raw held-out observations once and prove clean reconstruction parity."""
    expected = {
        name: sha
        for name, sha in data["cohort"]["source_sha256"].items()
        if name.startswith(("set-", "Outcomes-"))
    }
    for name, sha in expected.items():
        if fingerprint(args.root / name) != sha:
            raise ValueError(f"Raw source differs from training cohort: {name}")
    sets = tuple(s for s in "abc" if f"Outcomes-{s}.txt" in expected)
    dataset = PhysioNet2012Dataset(
        str(args.root.resolve()),
        sets=sets,
        validate=True,
        download=False,
        cache_dir=args.cache_dir,
        num_workers=1,
    )
    ids = data["arrays"]["test"]["patient_ids"].tolist()
    frame = dataset.global_event_df.filter(pl.col("patient_id").is_in(ids)).collect(
        engine="streaming"
    )
    records = {}
    task = PhysioNet2012DuETTMortality(
        n_bins=data["prep"].n_bins, variables=data["prep"].variables
    )
    for part in frame.partition_by("patient_id", maintain_order=True):
        pid = str(part["patient_id"][0])
        patient = Patient(pid, part)
        clean = task(patient)
        if not clean:
            raise ValueError(f"Held-out clean patient became ineligible: {pid}")
        events = patient.get_events(event_type="events", return_df=True)
        records[pid] = {
            "minutes": events["events/minutes"].cast(pl.Float64).to_numpy(),
            "parameters": events["events/parameter"].to_list(),
            "raw_values": events["events/value"].cast(pl.Float64).to_numpy(),
            "static": clean[0]["static"],
            "mortality": clean[0]["mortality"],
        }
    if set(records) != set(ids):
        raise ValueError("Raw records do not cover the fixed held-out cohort")
    rebuilt = rebuild_test(records, data["prep"], ids, 0.0, 0)
    for key in (*INPUTS, "patient_ids", "mortality"):
        np.testing.assert_array_equal(
            rebuilt[key],
            data["arrays"]["test"][key],
            err_msg=f"Clean raw reconstruction differs: {key}",
        )
    return records, {
        "source_sha256": expected,
        "source_validation": dataset.validation_report,
        "clean_reconstruction_identical": True,
        "records": len(ids),
    }


def _evaluate(
    model: BaseModel, dataset: SampleDataset, output: Path, batch_size: int
) -> tuple[dict, float]:
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    started = time.perf_counter()
    ids, labels, probabilities = predict_binary(model, dataset, batch_size)
    if model.device.type == "cuda":
        torch.cuda.synchronize()
    seconds = time.perf_counter() - started
    return save_predictions(output, ids, labels, probabilities), seconds


def _row(
    run_id: str,
    run: dict,
    scores: dict,
    seconds: float,
    test_path: Path,
    prediction_path: Path,
    rate: float,
    seed: int | None,
) -> dict:
    result, data = run["result"], run["prepared"]
    return {
        "run_id": run_id,
        "model": "DuETT" if run_id in ("A", "B", "C") else "XGBoostModel",
        "bins": result["bins"],
        "count_mode": result["count_mode"],
        "dataset_version": data["cohort"]["dataset_version"],
        "schema_version": data["schema"]["schema_version"],
        "synthetic": data["cohort"]["synthetic"],
        "split_seed": run["split_seed"],
        "training_seed": result["seed"],
        "corruption_seed": seed,
        "missingness_rate": rate,
        "train_count": len(data["arrays"]["train"]["patient_ids"]),
        "val_count": len(data["arrays"]["val"]["patient_ids"]),
        "test_count": len(data["arrays"]["test"]["patient_ids"]),
        "ssl_epochs": result["ssl_epochs"],
        "finetune_epochs": result["finetune_epochs"],
        "metric_estimator": METRIC_ESTIMATOR,
        **scores,
        "training_seconds": result["training_seconds"],
        "peak_gpu_memory_mb": result["peak_gpu_memory_mb"],
        "evaluation_seconds": seconds,
        "checkpoint": str(run["checkpoint"]),
        "checkpoint_sha256": run["checkpoint_sha256"],
        "test_data": str(test_path),
        "test_data_sha256": fingerprint(test_path),
        "predictions": str(prediction_path),
        "source_commit": result["source_commit"],
        "notes": result["notes"],
    }


def _baseline(
    data: dict, mode: str, args: argparse.Namespace, revision: str | None
) -> dict:
    """Fixed recipe; validation metrics are diagnostic, without parameter search."""
    parts = {"train": tree_dataset(data["arrays"]["train"], mode)}
    for name in ("val", "test"):
        parts[name] = tree_dataset(data["arrays"][name], mode, parts["train"])
    names = [
        f"{block}:bin{t}:{variable}"
        for block in ("value", mode)
        for t in range(32)
        for variable in data["schema"]["variables"]
    ]
    names += [f"static:{name}" for name in data["schema"]["static_features"]]
    config = {
        "n_estimators": 10 if args.synthetic else 200,
        "max_depth": 3,
        "learning_rate": 0.05,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "tree_method": "hist",
        "random_state": 2020,
        "n_jobs": 4,
        "device": "cpu",
        "scale_pos_weight": "balanced",
        "eval_metric": "logloss",
    }
    model = XGBoostModel(parts["train"], feature_names={"features": names}, **config)
    started = time.perf_counter()
    model.fit(parts["train"], parts["val"])
    seconds = time.perf_counter() - started
    validation = binary_scores(
        *predict_binary(model, parts["val"], args.batch_size)[1:]
    )
    checkpoint = args.output_dir / f"xgboost_{mode}.pt"
    payload = {
        "model_state": model.state_dict(),
        "model_config": config,
        "preprocessing": data["schema"],
        "feature_names": names,
        "validation": validation,
        "count_mode": mode,
        "imputation": (
            "Missing normalized values/statics remain zero; "
            "counts/presence are separate features"
        ),
        "selection": (
            "Fixed 200-round recipe (10 synthetic); "
            "no early stopping or parameter search"
        ),
        "training_seconds": seconds,
    }
    _save_checkpoint(checkpoint, payload)
    _json(
        checkpoint.with_suffix(".json"),
        {key: value for key, value in payload.items() if key != "model_state"},
    )
    # Exercise the inference checkpoint rather than evaluate only in-memory trees.
    restored = XGBoostModel(parts["train"], feature_names={"features": names}, **config)
    restored.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True)["model_state"],
        strict=True,
    )
    return {
        "model": restored,
        "dataset": parts["test"],
        "checkpoint": checkpoint,
        "checkpoint_sha256": fingerprint(checkpoint),
        "prepared": data,
        "result": {
            "bins": 32,
            "count_mode": mode,
            "seed": 2020,
            "ssl_epochs": 0,
            "finetune_epochs": 0,
            "training_seconds": seconds,
            "peak_gpu_memory_mb": None,
            "source_commit": revision,
            "notes": payload["imputation"] + "; " + payload["selection"],
        },
    }


def _write_results(output: Path, rows: list) -> None:
    _json(output / "metrics.json", rows)
    with (output / "metrics.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    _json(output / "missingness_summary.json", summarize_conditions(rows))
    _json(output / "paired_count_minus_presence.json", paired_differences(rows))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir", type=Path, default=Path(".artifacts/duett/reproduction")
    )
    parser.add_argument("--real32", type=Path, default=Path(".artifacts/duett/real32"))
    parser.add_argument("--real16", type=Path, default=Path(".artifacts/duett/real16"))
    parser.add_argument("--root", type=Path, default=Path("../data/physionet2012"))
    parser.add_argument(
        "--cache-dir", type=Path, default=Path(".artifacts/duett/cache")
    )
    parser.add_argument(
        "--output-dir", type=Path, default=Path(".artifacts/duett/evaluation")
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--synthetic", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable")
    if args.synthetic and args.device != "cpu":
        parser.error("The synthetic integration workflow uses --device cpu")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error(
            "Choose an empty output directory to preserve existing evaluation artifacts"
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.synthetic:
        _synthetic_training(args)
    runs, prepared = _load_runs(args)
    for bins, data in prepared.items():
        for name in ("preprocessing", "cohort", "splits"):
            shutil.copyfile(
                data["folder"] / f"{name}.json",
                args.output_dir / f"{name}{bins}.json",
            )
    split_seed = prepared[32]["cohort"]["split_seed"]
    if split_seed is None:
        raise ValueError("Original split seed must be recorded in the 32-bin cohort")
    try:
        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    _json(
        args.output_dir / "evaluation_config.json",
        {
            "evaluation_version": 1,
            "metric_estimator": METRIC_ESTIMATOR,
            "rates": [0.0, 0.1, 0.3, 0.5],
            "corruption_seeds": [0, 1, 2],
            "clean_evaluations_per_model": 1,
            "split_seed": split_seed,
            "batch_size": args.batch_size,
            "device": args.device,
            "duett_retraining": False,
            "synthetic": args.synthetic,
            "runs_dir": str(args.runs_dir),
            "raw_root": str(args.root),
            "source_commit": revision,
            "evaluation_source_sha256": {
                path.name: fingerprint(path)
                for path in (
                    Path(__file__),
                    Path(__file__).with_name("duett_evaluation.py"),
                    Path(__file__).resolve().parents[1]
                    / "pyhealth/tasks/physionet2012_duett.py",
                )
            },
            "models": {
                key: {
                    "checkpoint": str(run["checkpoint"]),
                    "checkpoint_sha256": run["checkpoint_sha256"],
                    "training_source_fingerprints": run["result"][
                        "source_fingerprints"
                    ],
                }
                for key, run in runs.items()
            },
            "environment": {
                "python": sys.version,
                "platform": platform.platform(),
                **{
                    name: version(name)
                    for name in (
                        "torch",
                        "numpy",
                        "scikit-learn",
                        "xgboost",
                        "pyhealth",
                    )
                },
            },
        },
    )
    rows = []
    for run_id, run in runs.items():
        run["split_seed"] = split_seed
        data = run["prepared"]
        dataset = array_dataset(data["arrays"]["test"], data["train_dataset"])
        prediction = args.output_dir / f"{run_id}_clean.npz"
        scores, seconds = _evaluate(run["model"], dataset, prediction, args.batch_size)
        # Clean re-evaluation must match the selected training artifact.
        for metric in ("pr_auc", "roc_auc"):
            if not np.isclose(
                scores[metric], run["result"]["test"][metric], rtol=0, atol=1e-6
            ):
                raise ValueError(f"Clean checkpoint metrics differ: {run_id}/{metric}")
        rows.append(
            _row(
                run_id,
                run,
                scores,
                seconds,
                data["folder"] / "test.npz",
                prediction,
                0.0,
                None,
            )
        )
        print(json.dumps({"condition": f"{run_id} clean", **scores}), flush=True)
    for mode in ("counts", "presence"):
        run = _baseline(prepared[32], mode, args, revision)
        run["split_seed"] = split_seed
        run_id = f"XGB_{mode}"
        prediction = args.output_dir / f"{run_id}_clean.npz"
        scores, seconds = _evaluate(
            run["model"], run["dataset"], prediction, args.batch_size
        )
        rows.append(
            _row(
                run_id,
                run,
                scores,
                seconds,
                prepared[32]["folder"] / "test.npz",
                prediction,
                0.0,
                None,
            )
        )
        print(json.dumps({"condition": f"{run_id} clean", **scores}), flush=True)
    _write_results(args.output_dir, rows)
    print(
        "Loading held-out raw observations and checking clean reconstruction",
        flush=True,
    )
    records, source_audit = _raw_records(args, prepared[32])
    _json(args.output_dir / "raw_source_audit.json", source_audit)
    clean = prepared[32]["arrays"]["test"]
    for rate in (0.1, 0.3, 0.5):
        for seed in (0, 1, 2):
            condition = f"missing{int(rate * 100)}_seed{seed}"
            arrays = rebuild_test(
                records, prepared[32]["prep"], clean["patient_ids"], rate, seed
            )
            for key in ("patient_ids", "mortality", "static", "bin_times"):
                np.testing.assert_array_equal(arrays[key], clean[key])
            test_path = args.output_dir / f"{condition}_test.npz"
            np.savez_compressed(test_path, **arrays)
            _json(
                test_path.with_suffix(".json"),
                {
                    "missingness_rate": rate,
                    "corruption_seed": seed,
                    "test_data_sha256": fingerprint(test_path),
                    "preprocessing_sha256": fingerprint(
                        prepared[32]["folder"] / "preprocessing.json"
                    ),
                    "raw_observations_clean": int(clean["counts"].sum()),
                    "raw_observations_retained": int(arrays["counts"].sum()),
                    "empty_patients_retained": int(
                        (arrays["counts"].sum(axis=(1, 2)) == 0).sum()
                    ),
                    "shared_by_models": ["A", "C"],
                    "preprocessing_refitted": False,
                },
            )
            dataset = array_dataset(arrays, prepared[32]["train_dataset"])
            for run_id in ("A", "C"):
                prediction = args.output_dir / f"{run_id}_{condition}.npz"
                scores, seconds = _evaluate(
                    runs[run_id]["model"], dataset, prediction, args.batch_size
                )
                rows.append(
                    _row(
                        run_id,
                        runs[run_id],
                        scores,
                        seconds,
                        test_path,
                        prediction,
                        rate,
                        seed,
                    )
                )
                print(
                    json.dumps({"condition": f"{run_id} {condition}", **scores}),
                    flush=True,
                )
            _write_results(args.output_dir, rows)
    _json(
        args.output_dir / "complete.json",
        {
            "complete": True,
            "metric_rows": len(rows),
            "corrupted_conditions": 9,
            "duett_retrained": False,
            "synthetic": args.synthetic,
        },
    )


if __name__ == "__main__":
    main()
