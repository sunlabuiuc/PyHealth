"""Run the full-budget DuETT matrix with training-only preprocessing.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html

Run all four configurations, three supervised seeds, paired missingness and
fixed/tuned PyHealth XGBoost baselines without a training-patient cap::

    python examples/duett_full_budget.py --root data/physionet2012 --device cuda

For an offline integration smoke run (not a scientific result)::

    python examples/duett_full_budget.py --smoke --device cpu \
        --output-dir .artifacts/duett/full-smoke

Add --resume to recover matching completed epochs/trials. Existing experiment
files require identical source, data and settings; historical hashes are never
rewritten. See examples/duett/README.md for measured results and limitations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from duett_evaluate import _raw_records
from duett_evaluation import (
    array_dataset,
    binary_scores,
    predict_binary,
    rebuild_test,
    save_predictions,
    tree_dataset,
)
from duett_training import _evaluate, _json, _save_checkpoint, _train
from physionet2012_duett_preprocessing import _run, _synthetic_root
from physionet2012_mortality_duett import _datasets

import pyhealth
from pyhealth.datasets import get_dataloader
from pyhealth.models import DuETT, XGBoostModel
from pyhealth.tasks import DuETTPreprocessor

CHECKOUT = Path(__file__).resolve().parents[1]

CONFIGS = [
    ("A", 32, "counts"),
    ("B", 16, "counts"),
    ("C", 32, "presence"),
    ("D", 32, "none"),
]
SEEDS = [2020, 2021, 2022]


def _digest(path: Path) -> str:
    """Digest for the full-budget workflow."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _arrays(folder: Path, part: str) -> dict[str, np.ndarray]:
    """Arrays for the full-budget workflow."""
    with np.load(folder / f"{part}.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def _seed_all(seed: int) -> None:
    """Seed all for the full-budget workflow."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _read_json(path: Path) -> Any:
    """Read json for the full-budget workflow."""
    return json.loads(path.read_text(encoding="utf-8"))


def _status(args: argparse.Namespace, stage: str, **details: Any) -> None:
    """Status for the full-budget workflow."""
    _json(
        args.output / "status.json",
        dict(state="running", stage=stage, pid=os.getpid(), **details),
    )


def _prepare(args: argparse.Namespace) -> dict[int, Path]:
    """Build/reuse complete-cohort exports and fit only training statistics."""
    result = {}
    requested = {bins for run_id, bins, mode in CONFIGS if _selected(args, run_id)}
    requested.add(32)
    expanded = None
    if args.splits:
        split = _read_json(args.splits)
        split["train"] = sorted(split["train"] + split.pop("unused_train", []))
        split["unused_train"] = []
        expanded = args.output / "expanded_splits.json"
        _json(expanded, split)
    for bins in sorted(requested, reverse=True):
        folder = args.output / f"data{bins}"
        if not (folder / "cohort.json").exists():
            source = args.root
            if args.smoke:
                source = args.output / "synthetic_source"
                if not source.exists():
                    source.mkdir()
                    _synthetic_root(source)
            options = argparse.Namespace(
                output_dir=folder,
                cache_dir=args.cache_dir,
                bins=bins,
                split_seed=args.split_seed,
                train_limit=None,
                clip=5.0,
                splits=expanded,
                preprocessing=None,
                missingness_rate=0.0,
                corruption_seed=0,
                download=args.download,
                sets=list("abc"),
            )
            _status(args, f"preparing_{bins}")
            _run(options, source, synthetic=args.smoke)
        split = _read_json(folder / "splits.json")
        prep = _read_json(folder / "preprocessing.json")
        if split["unused_train"]:
            raise ValueError("Full-budget exports must use the complete training pool")
        if sorted(split["train"]) != prep["training_patient_ids"]:
            raise ValueError("Fitted preprocessing does not match training membership")
        if expanded and split != _read_json(expanded):
            raise ValueError("Cached exports differ from requested splits")
        result[bins] = folder
    if 16 in result and _read_json(result[32] / "splits.json") != _read_json(
        result[16] / "splits.json"
    ):
        raise ValueError("Bin configurations must share patient membership")
    return result


def _manifest(args: argparse.Namespace, folders: dict[int, Path]) -> dict[str, Any]:
    """Freeze behavior sources, exported data and all experimental choices."""
    names = [
        "examples/duett_full_budget.py",
        "examples/duett_training.py",
        "examples/physionet2012_mortality_duett.py",
        "examples/physionet2012_duett_preprocessing.py",
        "examples/duett_evaluation.py",
        "examples/duett_evaluate.py",
        "pyhealth/models/duett.py",
        "pyhealth/models/xgboost_model.py",
        "pyhealth/models/gradient_boosted_trees.py",
        "pyhealth/tasks/physionet2012_duett.py",
        "pyhealth/datasets/physionet2012.py",
    ]
    try:
        revision = (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                cwd=CHECKOUT,
                capture_output=True,
                text=True,
                check=False,
            ).stdout.strip()
            or None
        )
    except OSError:
        revision = None
    return dict(
        protocol="PR implementation: full cohort and budget",
        source_commit=revision,
        source_hashes={name: _digest(CHECKOUT / name) for name in names},
        data_hashes={
            f"data{bins}/{p.name}": _digest(p)
            for bins, f in folders.items()
            for p in sorted(f.iterdir())
            if p.is_file()
        },
        partitions=_read_json(folders[32] / "cohort.json")["partitions"],
        configs=[list(row) for row in CONFIGS if _selected(args, row[0])],
        seeds=args.seeds,
        ssl_seed=2020,
        split_seed=args.split_seed,
        ssl_epochs=args.ssl_epochs,
        finetune_epochs=args.finetune_epochs,
        batch_size=args.batch_size,
        ssl_warmup_steps=args.ssl_warmup,
        finetune_warmup_steps=args.finetune_warmup,
        xgb_random_trials_per_seed=args.trials,
        skip_baselines=args.skip_baselines,
        skip_missingness=args.skip_missingness,
        tree_modes=["counts", "presence"],
        smoke=args.smoke,
        torch=str(torch.__version__),
        normalization="fit on all training patients only; normalized clip=5",
        methodology=(
            "PR model, unique AdamW, four-head SSL validation, "
            "fresh classifier, top-five averaging"
        ),
        test_policy=(
            "Validation-only checkpoint/search selection; test follows neural selection"
        ),
    )


def _stage_args(
    args: argparse.Namespace,
    folder: Path,
    seed: int,
    data_fingerprints: dict,
    source_fingerprints: dict,
) -> argparse.Namespace:
    """Stage args for the full-budget workflow."""
    return argparse.Namespace(
        output_dir=folder,
        seed=seed,
        batch_size=args.batch_size,
        top_k=5,
        resume=args.resume,
        warmup_steps=None,
        ssl_warmup_steps=args.ssl_warmup,
        finetune_warmup_steps=args.finetune_warmup,
        data_fingerprints=data_fingerprints,
        source_fingerprints=source_fingerprints,
    )


def _run_neural(
    args: argparse.Namespace, folders: dict[int, Path], run_manifest: dict
) -> list[dict]:
    """Run neural for the full-budget workflow."""
    summaries = []
    for run_id, bins, mode in [row for row in CONFIGS if _selected(args, row[0])]:
        directory = args.output / run_id
        directory.mkdir(exist_ok=True)
        parts, preprocessing, fraction = _datasets(folders[bins])
        data_fp = {
            p.name: _digest(p) for p in sorted(folders[bins].glob("*")) if p.is_file()
        }
        _seed_all(2020)
        tiny = (
            dict(embedding_dim=4, num_layers=1, feedforward_dim=32)
            if args.smoke
            else {}
        )
        model = DuETT(parts["train"], pretrain=True, count_mode=mode, **tiny).to(
            args.device
        )
        ls = {
            k: get_dataloader(ds, args.batch_size, shuffle=k == "train", seed=2020)
            for k, ds in parts.items()
        }
        ssl_args = _stage_args(
            args, directory / "ssl", 2020, data_fp, run_manifest["source_hashes"]
        )
        _status(args, "ssl", configuration=run_id, planned_epochs=args.ssl_epochs)
        ssl_result, ssl_path = _train(
            model, ls, args.ssl_epochs, ssl_args, preprocessing, "ssl"
        )
        encoder = {
            k: v.detach().cpu().clone() for k, v in model.encoder.state_dict().items()
        }
        del model, ls
        for seed in args.seeds:
            _seed_all(seed)
            model = DuETT(
                parts["train"],
                positive_fraction=fraction,
                dropout=0.5,
                supervised_time_dropout=0.5,
                count_mode=mode,
                **tiny,
            ).to(args.device)
            model.encoder.load_state_dict(encoder, strict=True)
            ls = {
                k: get_dataloader(ds, args.batch_size, shuffle=k == "train", seed=seed)
                for k, ds in parts.items()
            }
            fine_args = _stage_args(
                args,
                directory / f"seed{seed}",
                seed,
                data_fp,
                run_manifest["source_hashes"],
            )
            _status(
                args,
                "finetune",
                configuration=run_id,
                seed=seed,
                planned_epochs=args.finetune_epochs,
            )
            result, selected = _train(
                model, ls, args.finetune_epochs, fine_args, preprocessing, "finetune"
            )
            _json(
                fine_args.output_dir / "run_summary.json",
                dict(
                    run_id=run_id,
                    bins=bins,
                    mode=mode,
                    seed=seed,
                    ssl=ssl_result,
                    finetune=result,
                    selected_checkpoint=str(selected),
                    model_config=model.config,
                ),
            )
            del model, ls
        summaries.append(dict(run_id=run_id, ssl=ssl_result))
        del encoder, parts
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return summaries


def _evaluate_neural(args: argparse.Namespace, folders: dict[int, Path]) -> list[dict]:
    """Evaluate neural for the full-budget workflow."""
    rows = []
    for run_id, bins, mode in [row for row in CONFIGS if _selected(args, row[0])]:
        parts, _, _ = _datasets(folders[bins])
        for seed in args.seeds:
            folder = args.output / run_id / f"seed{seed}"
            path = folder / "test_metrics.json"
            if not path.exists():
                saved = torch.load(
                    folder / "finetune_averaged.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                model = DuETT(parts["train"], **saved["model_config"]).to(args.device)
                model.load_state_dict(saved["model_state"], strict=True)
                metrics = _evaluate(
                    model,
                    get_dataloader(
                        parts["test"], args.batch_size, shuffle=False, seed=seed
                    ),
                    seed + 17,
                    folder / "test_predictions.npz",
                )
                _json(
                    path,
                    dict(run_id=run_id, bins=bins, mode=mode, seed=seed, test=metrics),
                )
                del model
            rows.append(_read_json(path))
        del parts
    _json(args.output / "neural_results.json", rows)
    return rows


def _run_trees(args: argparse.Namespace, folder: Path) -> list[dict]:
    """Run trees for the full-budget workflow."""
    raw = {name: _arrays(folder, name) for name in ["train", "val", "test"]}
    results = []
    for mode in ["counts", "presence"]:
        parts = {"train": tree_dataset(raw["train"], mode)}
        for name in ["val", "test"]:
            parts[name] = tree_dataset(raw[name], mode, parts["train"])
        for seed in args.seeds:
            output = args.output / f"xgb_{mode}_{seed}"
            output.mkdir(exist_ok=True)
            if (output / "result.json").exists():
                results.append(_read_json(output / "result.json"))
                continue
            fixed = dict(
                n_estimators=10 if args.smoke else 200,
                max_depth=3,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                tree_method="hist",
                random_state=seed,
                n_jobs=4,
                device="cpu",
                scale_pos_weight="balanced",
                eval_metric="logloss",
            )
            rng = np.random.default_rng(seed)
            settings = [fixed]
            for _ in range(args.trials):
                candidate = dict(
                    fixed,
                    n_estimators=int(rng.integers(50, 251)),
                    max_depth=int(rng.integers(2, 17)),
                    learning_rate=float(np.exp(rng.uniform(np.log(0.001), 0))),
                    reg_lambda=float(np.exp(rng.uniform(np.log(0.001), 0))),
                    reg_alpha=float(np.exp(rng.uniform(np.log(0.001), 0))),
                    subsample=float(rng.uniform(0.2, 1)),
                    min_child_weight=float(
                        np.exp(rng.uniform(np.log(0.01), np.log(100)))
                    ),
                )
                if args.smoke:
                    candidate.update(n_estimators=5, max_depth=2)
                settings.append(candidate)
            history = (
                _read_json(output / "trials.json")
                if (output / "trials.json").exists()
                else []
            )
            best = history[-1]["best_so_far"] if history else None
            for i in range(len(history), len(settings)):
                _status(
                    args,
                    "xgboost",
                    mode=mode,
                    seed=seed,
                    trial=i,
                    random_trials=args.trials,
                )
                model = XGBoostModel(parts["train"], **settings[i])
                started = time.perf_counter()
                model.fit(parts["train"], parts["val"])
                _, labels, prob = predict_binary(model, parts["val"], args.batch_size)
                validation = binary_scores(labels, prob)
                record = dict(
                    trial=i,
                    kind="fixed_PR" if i == 0 else "random_search",
                    config=settings[i],
                    validation=validation,
                    seconds=time.perf_counter() - started,
                )
                if best is None or validation["pr_auc"] > best["validation"]["pr_auc"]:
                    best = dict(record, filename=f"trial{i:03d}.pt")
                    _save_checkpoint(
                        output / best["filename"],
                        dict(model_state=model.state_dict(), config=settings[i]),
                    )
                # Retain the original fixed recipe even when random tuning wins.
                if i == 0:
                    _save_checkpoint(
                        output / "fixed.pt",
                        dict(model_state=model.state_dict(), config=settings[i]),
                    )
                history.append(dict(record, best_so_far=best))
                _json(output / "trials.json", history)
                print(
                    json.dumps(
                        dict(stage="xgboost", mode=mode, seed=seed, **history[-1])
                    ),
                    flush=True,
                )
                del model
            final = dict(mode=mode, seed=seed, best=best)
            for label, name in [("fixed", "fixed.pt"), ("selected", best["filename"])]:
                saved = torch.load(output / name, map_location="cpu", weights_only=True)
                restored = XGBoostModel(parts["train"], **saved["config"])
                restored.load_state_dict(saved["model_state"], strict=True)
                ids, labels, prob = predict_binary(
                    restored, parts["test"], args.batch_size
                )
                final[label] = binary_scores(labels, prob)
                save_predictions(
                    output / f"{label}_test_predictions.npz", ids, labels, prob
                )
                del restored
            _json(output / "result.json", final)
            results.append(final)
        del parts
    _json(args.output / "tree_results.json", results)
    return results


def _missingness(args: argparse.Namespace, data_folder: Path) -> list[dict]:
    """Missingness for the full-budget workflow."""
    prepared = dict(
        arrays={name: _arrays(data_folder, name) for name in ["train", "val", "test"]},
        cohort=_read_json(data_folder / "cohort.json"),
        prep=DuETTPreprocessor.from_dict(
            _read_json(data_folder / "preprocessing.json")
        ),
    )
    prepared["schema"] = prepared["prep"].to_dict()
    root = args.output / "synthetic_source" if args.smoke else args.root
    raw, audit = _raw_records(
        argparse.Namespace(root=root, cache_dir=args.cache_dir), prepared
    )
    _json(args.output / "raw_evaluation_audit.json", audit)
    train = array_dataset(prepared["arrays"]["train"])
    conditions = args.output / "corruptions"
    conditions.mkdir(exist_ok=True)
    cases = []
    for rate in [0.1, 0.3, 0.5]:
        for corruption_seed in [0, 1, 2]:
            path = conditions / f"drop{rate:.1f}_seed{corruption_seed}.npz"
            if not path.exists():
                corrupted = rebuild_test(
                    raw,
                    prepared["prep"],
                    prepared["arrays"]["test"]["patient_ids"],
                    rate,
                    corruption_seed,
                )
                np.savez_compressed(path, **corrupted)
            cases.append((rate, corruption_seed, path))
    rows = []
    for run_id in [r for r in ["A", "C", "D"] if _selected(args, r)]:
        for seed in args.seeds:
            checkpoint = args.output / run_id / f"seed{seed}" / "finetune_averaged.pt"
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model = DuETT(train, **saved["model_config"]).to(args.device)
            model.load_state_dict(saved["model_state"], strict=True)
            for rate, corruption_seed, path in cases:
                directory = args.output / "missingness" / run_id / f"seed{seed}"
                directory.mkdir(parents=True, exist_ok=True)
                metrics_path = directory / f"drop{rate:.1f}_seed{corruption_seed}.json"
                if not metrics_path.exists():
                    with np.load(path, allow_pickle=False) as z:
                        corrupted = {k: z[k] for k in z.files}
                    dataset = array_dataset(corrupted, train)
                    ids, labels, prob = predict_binary(model, dataset, args.batch_size)
                    save_predictions(
                        metrics_path.with_suffix(".npz"), ids, labels, prob
                    )
                    row = dict(
                        run_id=run_id,
                        seed=seed,
                        missingness_rate=rate,
                        corruption_seed=corruption_seed,
                        **binary_scores(labels, prob),
                    )
                    _json(metrics_path, row)
                    del dataset
                rows.append(_read_json(metrics_path))
            del model
    _json(args.output / "missingness_results.json", rows)
    return rows


def _summarize(neural: list[dict], trees: list[dict]) -> dict[str, Any]:
    """Summarize for the full-budget workflow."""
    result = {}
    for run_id in dict.fromkeys(row["run_id"] for row in neural):
        entries = [r["test"] for r in neural if r["run_id"] == run_id]
        result[run_id] = {
            metric: dict(
                mean=float(np.mean([r[metric] for r in entries])),
                sample_sd=float(np.std([r[metric] for r in entries], ddof=1))
                if len(entries) > 1
                else None,
            )
            for metric in ["pr_auc", "roc_auc"]
        }
    for mode in dict.fromkeys(row["mode"] for row in trees):
        for kind in ["fixed", "selected"]:
            entries = [r[kind] for r in trees if r["mode"] == mode]
            result[f"XGB_{mode}_{kind}"] = {
                metric: dict(
                    mean=float(np.mean([r[metric] for r in entries])),
                    sample_sd=float(np.std([r[metric] for r in entries], ddof=1))
                    if len(entries) > 1
                    else None,
                )
                for metric in ["pr_auc", "roc_auc"]
            }
    return result


def _main(args: argparse.Namespace) -> None:
    """Execute or resume the selected full-cohort experiment matrix."""
    if Path(pyhealth.__file__).resolve().parent.parent != CHECKOUT:
        raise RuntimeError("Install this checkout with pip install -e . before running")
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    folders = _prepare(args)
    run_manifest = _manifest(args, folders)
    mp = args.output / "manifest.json"
    if mp.exists():
        if not args.resume:
            raise ValueError("Output exists: pass --resume or use a fresh directory")
        if _read_json(mp) != run_manifest:
            raise ValueError(
                "Source/data/config mismatch; preserve old runs "
                "and use a fresh directory"
            )
    _json(mp, run_manifest)
    _run_neural(args, folders, run_manifest)
    _status(args, "neural_test_evaluation")
    neural = _evaluate_neural(args, folders)
    _status(args, "missingness")
    robustness = [] if args.skip_missingness else _missingness(args, folders[32])
    trees = [] if args.skip_baselines else _run_trees(args, folders[32])
    _json(
        args.output / "results.json",
        dict(
            summary=_summarize(neural, trees),
            neural=neural,
            trees=trees,
            missingness=robustness,
            source_commit=run_manifest["source_commit"],
        ),
    )
    _json(args.output / "status.json", dict(state="complete", pid=os.getpid()))


def _selected(args: argparse.Namespace, run_id: str) -> bool:
    """Return whether the requested experiment includes this input variant."""
    return run_id in args.configs


def _arguments() -> argparse.Namespace:
    """Resolve explicit full-budget defaults and a separate fast smoke preset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/physionet2012"))
    parser.add_argument(
        "--output-dir",
        dest="output",
        type=Path,
        default=Path(".artifacts/duett/full-budget"),
    )
    parser.add_argument("--cache-dir", type=Path, default=Path(".artifacts/dc"))
    parser.add_argument(
        "--splits",
        type=Path,
        help="Optional prior split: restore all unused training IDs",
    )
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument(
        "--configs", nargs="+", choices=list("ABCD"), default=list("ABCD")
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--skip-missingness", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or any(
        s < 0 or s >= 2**32 for s in args.seeds
    ):
        parser.error("Training seeds must be unique nonnegative 32-bit integers")
    if len(set(args.configs)) != len(args.configs):
        parser.error("Configurations must be unique")
    for key in ["root", "output", "cache_dir"]:
        setattr(args, key, getattr(args, key).resolve())
    if args.splits:
        args.splits = args.splits.resolve()
    if args.output == args.root or args.root in args.output.parents:
        parser.error("Output must be separate from the raw source directory")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA unavailable")
    args.ssl_epochs, args.finetune_epochs, args.batch_size = (
        (1, 1, 8) if args.smoke else (300, 50, 512)
    )
    args.ssl_warmup, args.finetune_warmup = (0, 0) if args.smoke else (2000, 1000)
    args.trials = 1 if args.smoke else 100
    return args


if __name__ == "__main__":
    options = _arguments()
    try:
        _main(options)
    except Exception as error:
        options.output.mkdir(parents=True, exist_ok=True)
        _json(
            options.output / "status.json",
            dict(state="failed", pid=os.getpid(), error=repr(error)),
        )
        raise
