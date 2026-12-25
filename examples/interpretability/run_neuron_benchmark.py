# Author: Zhaojie Chai
# Description: Reproduce the RQ2 planted-neuron results on CPU.

"""Run six blinded synthetic experiments and write aggregate result files.

Use a local copy of Qwen/Qwen2.5-0.5B-Instruct at the revision in
qwen_planted.py. See RQ2_NEURONS.md for the model and environment.
Retain only aggregate metrics in version control. The working directory
contains the secret task mapping, weights and responses and is private.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

from examples.interpretability import planted_neurons as bench
from examples.interpretability.qwen_planted import MODEL, REVISION

DATASET = "synthetic_planted_signal"
PROTOCOL = "rq2_neurons_v1"
FILES = {
    "config.json": ("18e18afcaccafade98daf13a54092927904649e1dd4eba8299ab717d5d94ff45"),
    "generation_config.json": (
        "e558847a8b4402616f1273797b015104dc266fe4b520056fca88823ba8f8ebe6"
    ),
    "tokenizer.json": (
        "c0382117ea329cdf097041132f6d735924b697924d6f6fc3945713e96ce87539"
    ),
    "tokenizer_config.json": (
        "5b5d4f65d0acd3b2d56a35b56d374a36cbc1c8fa5cf3b3febbbfabf22f359583"
    ),
    "model.safetensors": (
        "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
    ),
}


def save_results(report, batch, output, commit):
    """Write only aggregate metrics. Include failed attempts in recovery."""
    if batch["model"] != MODEL or batch["revision"] != REVISION:
        raise ValueError("Unexpected language model")
    for task, group in report["summary"].items():
        for method, values in group["methods"].items():
            name = "qwen_constrained" if method == "external" else method
            model_id = f"binary_mlp8__{name}"
            task_id = f"planted_signal_{task}"
            metrics = {**group["model"], **values}
            meta = {
                "dataset": DATASET,
                "task_id": task_id,
                "model_id": model_id,
                "method_id": name,
                "dataset_seed": bench.DATA_SEED,
                "run_seeds": list(bench.RUN_SEEDS),
                "split_sizes": [140, 30, 30],
                "std": "population",
                "version": PROTOCOL,
            }
            if method == "external":
                meta.update(
                    llm=MODEL,
                    revision=REVISION,
                    torch=batch["torch"],
                    transformers=batch["transformers"],
                    dtype="float32",
                    device="cpu",
                    activation_grid="0.0 to 9.9 step 0.1",
                )
            config_hash = bench.digest(json.dumps(meta, sort_keys=True))
            dest = output / DATASET / task_id / model_id
            dest.mkdir(parents=True, exist_ok=True)
            bench.dump(
                dest / "result.json",
                {
                    "version": PROTOCOL,
                    "git_commit": commit,
                    "status": "success",
                    "cacheable": False,
                    "config_hash": config_hash,
                    "metrics": metrics,
                    "metadata": meta,
                },
            )


def run(work: Path, model_dir: Path, output: Path, python: str):
    """Separate the blinded interpreter from training and scoring."""
    import torch

    for name, checksum in FILES.items():
        with (model_dir / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != checksum:
                raise ValueError(f"Unexpected checkpoint asset {name}")
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (output / DATASET).exists():
        for task in bench.TASKS:
            task_dir = output / DATASET / f"planted_signal_{task}"
            if any(task_dir.glob("binary_mlp8__*/result.json")):
                raise FileExistsError("Use a fresh --output-dir for each run")
    work.mkdir(parents=True, exist_ok=False, mode=0o700)
    torch.set_num_threads(1)
    bench.export(work)
    blind = work / "blind"
    blind.mkdir()
    shutil.copytree(work / "public_inputs", blind / "public_inputs")
    shutil.copyfile(work / "system.txt", blind / "system.txt")
    subprocess.run(
        [
            python,
            "-m",
            "examples.interpretability.qwen_planted",
            str(blind),
            str(work / "llm"),
            "--model-dir",
            str(model_dir),
        ],
        check=True,
    )
    frozen = work / "llm" / "responses.json"
    report = bench.score(work, frozen)
    payload = frozen.read_bytes()
    if hashlib.sha256(payload).hexdigest() != report["batch_sha256"]:
        raise ValueError("Response batch changed during scoring")
    save_results(report, json.loads(payload), output, commit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--llm-python", default=sys.executable)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("leaderboard/research/rq2")
    )
    args = parser.parse_args()
    run(args.work, args.model_dir, args.output_dir, args.llm_python)
