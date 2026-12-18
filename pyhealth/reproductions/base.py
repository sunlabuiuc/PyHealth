"""Plan and execute a paired reproduction independently of the CLI."""

import json
import subprocess
import tempfile
from collections.abc import Callable, Iterable
from pathlib import Path

from pyhealth.benchmarks.model import _write_json

from .config import Experiment
from .model import ModelReproduction
from .results import collect_scores, compare
from .validation import preflight


class Reproduction:
    """A preflighted experiment pairing a port with a simple baseline."""

    def __init__(
        self,
        experiment: Experiment,
        *,
        device: str = "cpu",
        exclude_paper_gap: Iterable[str] = (),
    ):
        self.experiment = experiment
        self.device = device
        self.excluded = set(exclude_paper_gap)
        if not self.excluded.issubset(experiment.metric_names):
            raise ValueError("Excluded gaps must name paper metrics")
        preflight(experiment)

    def plan(self, version: str = "HEAD") -> dict:
        """Return the portable task configuration for both roles."""
        experiment = self.experiment
        controls = experiment.controls
        return {
            "task": {
                "id": controls.task,
                "target": f"pyhealth.tasks.{controls.task}",
                "dataset": {"target": f"pyhealth.datasets.{controls.dataset}"},
            },
            "split": controls.benchmark_split(),
            "training": {
                "metrics": experiment.metric_names,
                "epochs": 10,
                "batch_size": 64,
                "optimizer": {"target": "torch.optim.AdamW", "params": {"lr": 0.001}},
                "trainer": {
                    "weight_decay": 0.0,
                    "max_grad_norm": 5.0,
                    "monitor": "loss",
                    "monitor_criterion": "min",
                    "load_best_model_at_last": True,
                },
            },
            "models": [
                {
                    "id": "reproduction",
                    "version": version,
                    "target": experiment.reproduction.model,
                },
                {
                    "id": "baseline",
                    "version": version,
                    **experiment.baseline.benchmark_config(),
                },
            ],
        }

    def run(
        self,
        *,
        data_root: Path,
        output_dir: Path,
        command: str | None = None,
        on_start: Callable[[Path], None] | None = None,
    ) -> dict:
        """Run in a fresh private directory and return the complete aggregate report."""
        experiment = self.experiment
        data_root = data_root.expanduser().resolve()
        if not data_root.is_dir():
            raise ValueError(f"Dataset root is not a directory: {data_root}")
        repo = Path(__file__).resolve().parents[2]
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        modified = bool(
            subprocess.check_output(
                ["git", "status", "--porcelain", "--", "pyhealth"], cwd=repo, text=True
            ).strip()
        )
        controls = experiment.controls
        parent = output_dir.expanduser().resolve()
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="reproduction-", dir=parent))
        if on_start is not None:
            on_start(root)
        env = {
            "compute": {"device": self.device},
            "paths": {"output_dir": str(root), "cache_dir": str(root / "cache")},
        }
        task = self.plan(commit)
        task["task"]["dataset"]["root"] = str(data_root)
        results = ModelReproduction(env, [task]).run()
        scores = collect_scores(results, task, root)
        reported = {m.name: m.reported_value for m in experiment.paper.metrics}
        rows = compare(scores, reported, self.excluded)
        report = {
            "paper": experiment.paper.model_dump(),
            "deviations": controls.deviations,
            "configuration": self.plan(commit),
            "device": self.device,
            "commit": commit,
            "local_source_changes": modified,
            "command": command,
            "scores": scores,
            "summary": rows,
        }
        # Never copy benchmark directories or arbitrary Result metadata into exports.
        # Reject non-finite derived gaps before writing.
        json.dumps(rows, allow_nan=False)
        _write_json(root / "result.json", report)
        return report
