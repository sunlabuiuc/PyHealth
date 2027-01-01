"""Run a fixed RQ5 TUH spec. See TUH.md for input layout and privacy."""

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import torch
import yaml

from pyhealth.benchmarks.base import Result
from pyhealth.benchmarks.model import ModelBenchmark, summarize
from tuh_data import prepare
from tuh_score import score
from tuh_train import fit


TASKS = {"tuab": ("abnormality_detection", "EEGAbnormalTUABReferential", "auroc"),
         "tuev": ("event_classification", "EEGEventsTUEVReferential", "cohen_kappa")}


def load_spec(dataset):
    spec = yaml.safe_load(Path(__file__).with_name(f"labram_base_{dataset}.yaml").read_text())
    _, task, monitor = TASKS[dataset]
    c = spec["controls"]
    split = dict(strategy="patient_holdout", pool="official_train", train=.8,
                 validation=.2, test="official_eval", splitter="PatientSplit")
    if (c["split"] != split or c["seeds"] != list(range(5))
            or c["dataset"] != dict(name=dataset.upper() + "Dataset", params={})
            or c["task"]["name"] != task or spec["training"]["monitor"] != monitor
            or spec["baseline"]["training"]["monitor"] != monitor
            or spec["baseline"]["training"]["samples_per_step"] != 50
            or spec["training"]["tf32"] or spec["training"]["precision"] != "FP32"):
        raise ValueError("Incompatible TUH specification")
    return spec


class TUHBenchmark(ModelBenchmark):
    """Share one official partition and signal cache across both evaluations."""

    dataset = None

    def _load_dataset(self, task, cache_dir):
        if self.dataset is None:
            self.dataset = prepare(task["root"], task["work"], task["spec"], task["events"])
            if task["events"]:
                x, meta, splits = self.dataset
                self.dataset = x.to(self.device), meta, splits
        return self.dataset

    def _evaluate_one(self, task, model, dataset, output_dir):
        spec = task["spec"]
        base = model["id"] == "labram_base"
        records, tuning = [], {}
        lr = spec["training"]["learning_rate"]
        for seed in spec["controls"]["seeds"]:
            folder = output_dir / f"seed{seed}"
            if not base and seed == 0:
                candidates = {}
                for rate in spec["baseline"]["training"]["learning_rates"]:
                    candidates[rate] = fit(dataset, spec, seed, False, rate,
                                           output_dir / f"lr{rate}", None, self.device)
                    tuning[str(rate)] = candidates[rate]["best"]
                lr = max(candidates, key=lambda r: (candidates[r]["best"], -r))
                shutil.copytree(output_dir / f"lr{lr}", folder)
                records.append(candidates[lr])
            else:
                records.append(fit(dataset, spec, seed, base, lr, folder,
                                   task["checkpoint"], self.device))
        return Result("success", summarize([r["test"] for r in records]),
                      dict(seeds=records, lr=lr, tuning=tuning))


def run(dataset, data_root, checkpoint, output_dir, device, revision):
    spec = load_spec(dataset)
    task_id = TASKS[dataset][0]
    output = output_dir / dataset / task_id
    work = output_dir / "private" / dataset / task_id
    if output.exists() or work.exists():
        raise FileExistsError("Use a fresh output directory for each run")
    if not checkpoint.is_file() or not all((data_root / p).is_dir() for p in ("train", "eval")):
        raise ValueError("Supply labram-base.pth and the official edf/ directory")
    work.mkdir(parents=True)
    (work / "spec.json").write_text(json.dumps(spec, indent=2))
    env = {"paths": {"output_dir": work.parent}, "compute": {"device": device}}
    task = dict(task={"id": task_id}, root=data_root, work=work, spec=spec,
                checkpoint=checkpoint, events=dataset == "tuev",
                models=[dict(id=name, version=revision) for name in ("gru", "labram_base")])
    bench = TUHBenchmark(env, [task])
    bench._load_dataset(task, None)
    runs = {}
    for ev in bench.run_configs:
        result = bench.evaluate([ev], None, work.parent)[ev]
        if result.status != "success":
            raise RuntimeError(result.metadata["error"])
        runs[ev.params["model_id"]] = result.metadata
    aggregate = score(spec, work, runs, revision)
    target = output / "labram_base" / "result.json"
    target.parent.mkdir(parents=True)
    target.write_text(json.dumps(aggregate, indent=2, allow_nan=False) + "\n")
    return target


def checkout_revision():
    root = Path(__file__).parent
    status = subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=all"], cwd=root, text=True)
    if status.strip():
        raise RuntimeError("Use a clean checkout including untracked files")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=TASKS)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = parser.parse_args()
    revision = checkout_revision()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    if args.device == "cuda":
        free, total = torch.cuda.mem_get_info()
        if free <= 24 * 2**30:
            raise RuntimeError("Insufficient free GPU memory")
        torch.cuda.set_per_process_memory_fraction(min(.85, (free - max(4 * 2**30, .1 * total)) / total))
    print(run(**vars(args), revision=revision))


if __name__ == "__main__":
    main()
