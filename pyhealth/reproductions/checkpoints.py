"""Evaluate validation-selected weights from a trusted private reproduction run."""

import json
from pathlib import Path

from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import SampleDataset, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed


class SavedRun:
    """Locate a completed run by its root, independently of its original location."""

    def __init__(self, root: Path, plan: dict):
        self.root = root.expanduser().resolve()
        report = json.loads((self.root / "result.json").read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or not report.get("commit")
            or not isinstance(report.get("configuration"), dict)
        ):
            raise ValueError("Expected a completed reproduction report")
        saved = report["configuration"]
        for key in ("task", "split"):
            if saved.get(key) != plan[key]:
                raise ValueError(f"Saved {key} differs from the requested experiment")
        # Use the requested model targets, never import targets supplied by a report.
        self.models = {m["id"]: m for m in plan["models"]}
        expected = [{**model, "version": report["commit"]} for model in plan["models"]]
        if saved.get("models") != expected:
            raise ValueError("Saved models differ from the requested experiment")
        self.training_commit = report["commit"]
        self.training_modified = report.get("local_source_changes")
        self.task = plan["task"]["id"]
        self.seeds = plan["split"]["params"]["seeds"]
        self.metrics = plan["training"]["metrics"]
        self.batch_size = plan["training"]["batch_size"]
        for role in self.models:
            for seed in self.seeds:
                if not (self.seed_dir(role, seed) / "best.ckpt").is_file():
                    raise ValueError(f"{role} seed {seed}: missing best.ckpt")

    def seed_dir(self, role: str, seed: int) -> Path:
        """Return the private artifact directory for one fitted model."""
        if role not in self.models or seed not in self.seeds:
            raise ValueError(f"Unknown role or seed: {role} seed {seed}")
        return self.root / self.task / role / f"seed{seed}"

    def evaluate(
        self,
        role: str,
        seed: int,
        train: SampleDataset,
        test: SampleDataset,
        device: str,
    ) -> dict[str, float]:
        """Rebuild the model using its training schema and score only held-out samples."""
        checkpoint = self.seed_dir(role, seed) / "best.ckpt"
        model = self.models[role]
        set_seed(seed)
        try:
            trainer = Trainer(
                model=_resolve(model["target"])(
                    dataset=train, **model.get("params", {})
                ),
                checkpoint_path=str(checkpoint),
                metrics=self.metrics,
                device=device,
                enable_logging=False,
            )
            scores = trainer.evaluate(get_dataloader(test, self.batch_size))
            return {key: float(value) for key, value in scores.items()}
        except Exception as exc:
            raise ValueError(f"{self.task}/{role} seed {seed}: {exc}") from exc
