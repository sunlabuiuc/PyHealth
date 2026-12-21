"""Evaluate validation-selected weights from a trusted private reproduction run."""

import hashlib
import json
import zipfile
from functools import cached_property
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import PatientSplit, SampleDataset, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _validate_training(training, expected: dict, role: str = "shared") -> None:
    """Check saved plans before comparing them or using their batch sizes."""
    if (
        not isinstance(training, dict)
        or training.keys() != expected.keys()
        or not all(
            type(training[k]) is int and training[k] > 0
            for k in ("epochs", "batch_size")
        )
        or not all(isinstance(training[k], dict) for k in ("optimizer", "trainer"))
        or (role != "shared" and training["metrics"] != expected["metrics"])
    ):
        raise ValueError(f"Invalid saved {role} training configuration")


def _fitted(role_plan: dict) -> dict:
    """Exclude scoring keys because replay may request different metrics."""
    return {key: value for key, value in role_plan.items() if key != "metrics"}


class SavedRun:
    """Open a trusted private training directory for held-out evaluation.

    The original processed cache contains pickled objects. Keep it together
    with the training report, per-seed processor snapshots, splits and weights.
    The requested training settings must match the fitted run for each role.

    Examples:
        >>> saved = SavedRun(Path("private-run"), plan)  # doctest: +SKIP
    """

    def __init__(self, root: Path, plan: dict):
        self.root = root.expanduser().resolve()
        report = json.loads((self.root / "result.json").read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or not isinstance(report.get("commit"), str)
            or not report["commit"].strip()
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
        if report.get("mode", "training") != "training":
            raise ValueError("Select the original training run, not a rescore")
        training = saved.get("training")
        metrics = training.get("metrics") if isinstance(training, dict) else None
        if (
            not metrics
            or not isinstance(metrics, list)
            or not all(isinstance(key, str) for key in metrics)
        ):
            raise ValueError("Missing saved training metrics")
        _validate_training(training, plan["training"])
        self.training = training
        self.training_metrics = metrics
        self.training_commit = report["commit"]
        self.training_modified = report.get("local_source_changes")
        # Rescoring never changes how the weights were fitted. A request whose
        # per-role settings differ from the fitted run's would report settings
        # that never trained these checkpoints.
        if "training_by_role" in saved:
            fitted = saved["training_by_role"]
        else:
            # Runs recorded before per-role settings trained both roles alike.
            fitted = {model["id"]: training for model in plan["models"]}
        requested = plan.get(
            "training_by_role", {role: plan["training"] for role in self.models}
        )
        if not isinstance(requested, dict) or requested.keys() != self.models.keys():
            raise ValueError("Invalid requested training_by_role")
        if not isinstance(fitted, dict) or fitted.keys() != requested.keys():
            raise ValueError("Invalid saved training_by_role")
        for role, role_plan in fitted.items():
            _validate_training(role_plan, training, role)
            if _fitted(role_plan) != _fitted(requested[role]):
                raise ValueError(
                    f"Saved training settings differ from the requested experiment for {role}"
                )
        self.training_by_role = fitted
        self.ratios = plan["split"]["params"]["ratios"]
        self.dataset = plan["task"]["dataset"]["target"].split(".")[-1]
        self.task = plan["task"]["id"]
        self.seeds = plan["split"]["params"]["seeds"]
        self.selection = report.get("selection")
        if "selection" in report:
            seeds = {str(seed) for seed in self.seeds}
            if (
                not isinstance(self.selection, dict)
                or self.selection.keys() != self.models.keys()
                or any(
                    not isinstance(entries, dict) or entries.keys() != seeds
                    for entries in self.selection.values()
                )
            ):
                raise ValueError("Invalid saved selection evidence")
        self.metrics = plan["training"]["metrics"]
        self.batch_sizes = {
            role: role_plan["batch_size"] for role, role_plan in fitted.items()
        }
        if not (self.root / "cache").is_dir():
            raise ValueError("Missing processed sample cache")
        for role in self.models:
            for seed in self.seeds:
                for artifact in ("best.ckpt", "processors.pkl", "split.json"):
                    if not (self.seed_dir(role, seed) / artifact).is_file():
                        raise ValueError(f"{role} seed {seed}: missing {artifact}")

    def seed_dir(self, role: str, seed: int) -> Path:
        """Return the private artifact directory for one fitted model."""
        if role not in self.models or seed not in self.seeds:
            raise ValueError(f"Unknown role or seed: {role} seed {seed}")
        return self.root / self.task / role / f"seed{seed}"

    @cached_property
    def _schemas(self) -> dict[bytes, list[Path]]:
        # ModelBenchmark copies each fitted schema verbatim to processors.pkl.
        # Index once so moving a complete run does not invalidate its paths.
        schemas = {}
        for path in (self.root / "cache").rglob("schema.pkl"):
            schemas.setdefault(_digest(path), []).append(path.parent)
        return schemas

    def samples(self, seed: int) -> SampleDataset:
        """Open the original processed samples, without fitting new processors.

        Only use trusted private runs. SampleDataset loads pickled processors.
        """
        digests = {
            _digest(self.seed_dir(role, seed) / "processors.pkl")
            for role in self.models
        }
        if len(digests) != 1:
            raise ValueError(f"Seed {seed}: fitted processors differ across roles")
        paths = self._schemas.get(digests.pop(), [])
        if len(paths) != 1 or not (paths[0] / "index.json").is_file():
            raise ValueError(
                f"Seed {seed}: expected one matching processed sample cache"
            )
        samples = SampleDataset(
            str(paths[0]), dataset_name=self.dataset, task_name=self.task
        )
        if samples.fit_split != PatientSplit(ratios=self.ratios, seed=seed).to_dict():
            raise ValueError(f"Seed {seed}: processors fitted on a different split")
        return samples

    def partitions(
        self, seed: int
    ) -> tuple[SampleDataset, SampleDataset, SampleDataset]:
        """Restore exact sample indices and verify the patients recorded by both roles."""
        samples = self.samples(seed)
        split = PatientSplit(ratios=self.ratios, seed=seed)
        expected = split.split_indices(samples.patient_to_index)
        try:
            with np.load(
                Path(samples.path) / "split.npz", allow_pickle=False
            ) as archive:
                if set(archive.files) != {"arr_0", "arr_1", "arr_2"}:
                    raise ValueError(f"Seed {seed}: expected three saved partitions")
                indices = [archive[f"arr_{i}"] for i in range(3)]
        except (OSError, ValueError, TypeError, EOFError, zipfile.BadZipFile) as exc:
            raise ValueError(f"Seed {seed}: invalid split.npz: {exc}") from exc
        for actual, original in zip(indices, expected, strict=True):
            if (
                not actual.size
                or actual.dtype.kind not in "iu"
                or not np.array_equal(actual, original)
            ):
                raise ValueError(f"Seed {seed}: empty or inconsistent saved partition")
        train, val, test = (samples.subset(idx) for idx in indices)
        groups = {
            "train": sorted(train.patient_to_index),
            "val": sorted(val.patient_to_index),
            "test": sorted(test.patient_to_index),
        }
        for role in self.models:
            path = self.seed_dir(role, seed) / "split.json"
            if json.loads(path.read_text(encoding="utf-8")) != groups:
                raise ValueError(
                    f"{role} seed {seed}: saved patient membership differs"
                )
        return train, val, test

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
            scores = trainer.evaluate(get_dataloader(test, self.batch_sizes[role]))
            return {key: float(value) for key, value in scores.items()}
        except Exception as exc:
            raise ValueError(f"{self.task}/{role} seed {seed}: {exc}") from exc

    def rescore(self, device: str) -> dict[Evaluation, Result]:
        """Score both roles on the same held-out samples for each saved seed."""
        runs = {role: {} for role in self.models}
        for seed in self.seeds:
            train, _, test = self.partitions(seed)
            for role in self.models:
                metrics = self.evaluate(role, seed, train, test, device)
                runs[role][str(seed)] = {"metrics": metrics}
        return {
            Evaluation(
                {
                    "task_id": self.task,
                    "model_id": role,
                    "version": self.training_commit,
                }
            ): Result("success", {}, {"seeds": seeds})
            for role, seeds in runs.items()
        }
