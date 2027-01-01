"""Evaluate validation-selected weights from a trusted private reproduction run."""

import hashlib
import json
import math
import zipfile
from functools import cached_property
from pathlib import Path

import numpy as np

from pyhealth.benchmarks import Evaluation, Result
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.datasets import PatientSplit, SampleDataset, get_dataloader
from pyhealth.trainer import Trainer
from pyhealth.utils import set_seed

from .config import Experiment
from .provenance import TrainingProvenance
from .training import LEGACY_TRAINING, _role_training
from .variants import Variant


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def checkpoint_hashes(root: Path, plan: dict) -> dict:
    """Fingerprint the selected weights for each role and seed without loading them.

    Examples:
        >>> from tempfile import TemporaryDirectory
        >>> plan = {"task": {"id": "Task"}, "models": [{"id": "baseline"}],
        ...         "split": {"params": {"seeds": [42]}}}
        >>> with TemporaryDirectory() as tmp:
        ...     folder = Path(tmp) / "Task" / "baseline" / "seed42"
        ...     folder.mkdir(parents=True)
        ...     (folder / "best.ckpt").touch()
        ...     hashes = checkpoint_hashes(Path(tmp), plan)
        >>> hashes["baseline"]["42"] == hashlib.sha256(b"").hexdigest()
        True
    """
    task = root / plan["task"]["id"]
    return {
        model["id"]: {
            str(seed): _digest(task / model["id"] / f"seed{seed}" / "best.ckpt").hex()
            for seed in plan["split"]["params"]["seeds"]
        }
        for model in plan["models"]
    }


def _validate_training(training, role: str, metrics: list[str] | None = None) -> None:
    """Require fitted fields, allowing additional descriptive metadata."""
    if (
        not isinstance(training, dict)
        or not all(
            type(training.get(k)) is int and training[k] > 0
            for k in ("epochs", "batch_size")
        )
        or not isinstance(training.get("optimizer"), dict)
        or not isinstance(training["optimizer"].get("target"), str)
        or not training["optimizer"]["target"].strip()
        or not isinstance(training["optimizer"].get("params"), dict)
        or not isinstance(training.get("trainer"), dict)
        or not LEGACY_TRAINING["trainer"].keys() <= training["trainer"].keys()
        or training["trainer"]["load_best_model_at_last"] is not True
        or (metrics is not None and training.get("metrics") != metrics)
    ):
        raise ValueError(f"Invalid saved {role} training configuration")
    lr = training["optimizer"]["params"].get("lr")
    if type(lr) not in (float, int) or not math.isfinite(lr) or lr <= 0:
        raise ValueError(
            f"Invalid saved {role} training configuration: lr must be positive and finite"
        )


def _fitted(role_plan: dict) -> dict:
    """Compare only settings used to fit and select the weights."""
    return {key: role_plan[key] for key in LEGACY_TRAINING}


def _valid_selection(entry, training: dict) -> bool:
    if not isinstance(entry, dict):
        return False
    epoch = entry.get("best_epoch")
    score = entry.get("best_score")
    count = entry.get("validations")
    return (
        type(count) is int
        and 0 < count <= training["epochs"]
        and type(epoch) is int
        and 0 <= epoch < count
        and type(score) in (float, int)
        and math.isfinite(score)
        and all(
            entry.get(k) == training["trainer"][k]
            for k in ("monitor", "monitor_criterion")
        )
    )


class SavedRun:
    """Open a trusted private training directory for held-out evaluation.

    The original processed cache contains pickled objects. Keep it together
    with the training report, per-seed processor snapshots, splits and weights.
    The requested training settings must match the fitted run for each role.

    Examples:
        >>> saved = SavedRun(Path("private-run"), plan)  # doctest: +SKIP
    """

    def __init__(
        self,
        root: Path,
        plan: dict,
        *,
        experiment: Experiment | None = None,
        variant: Variant | None = None,
    ):
        self.root = root.expanduser().resolve()
        report = json.loads((self.root / "result.json").read_text(encoding="utf-8"))
        if (
            not isinstance(report, dict)
            or not isinstance(report.get("commit"), str)
            or not report["commit"].strip()
            or not isinstance(report.get("configuration"), dict)
        ):
            raise ValueError("Expected a completed reproduction report")
        if report.get("mode", "training") != "training":
            raise ValueError("Select the original training run, not a rescore")
        required = {
            "experiment_id",
            "training_defaults",
            "checkpoint_sha256",
            "selection",
            "paper",
            "deviations",
            "excluded_paper_gaps",
        }
        if "run_id" in report and any(report.get(k) is None for k in required):
            raise ValueError("Incomplete saved training provenance")
        self.variant = (
            Variant.model_validate(report["variant"]) if "variant" in report else None
        )
        saved_name = self.variant.name if self.variant else None
        requested_name = variant.name if variant else None
        if saved_name != requested_name:
            raise ValueError("Select the variant used for the original training run")
        saved = report["configuration"]
        for key in ("task", "split"):
            if saved.get(key) != plan[key]:
                raise ValueError(f"Saved {key} differs from the requested experiment")
        # Use the requested model targets, never import targets supplied by a report.
        self.models = {m["id"]: m for m in plan["models"]}
        expected = [{**model, "version": report["commit"]} for model in plan["models"]]
        if saved.get("models") != expected:
            raise ValueError("Saved models differ from the requested experiment")
        training = saved.get("training")
        metrics = training.get("metrics") if isinstance(training, dict) else None
        if (
            not metrics
            or not isinstance(metrics, list)
            or not all(isinstance(key, str) and key.strip() for key in metrics)
            or len(set(metrics)) != len(metrics)
        ):
            raise ValueError("Missing saved training metrics")
        _validate_training(training, "shared")
        self.training = training
        self.training_metrics = metrics
        self.provenance = TrainingProvenance(report, metrics)
        self.experiment_id = self.provenance.experiment_id(
            report, self.models["reproduction"]["target"]
        )
        if (
            experiment
            and experiment.experiment_id
            and experiment.experiment_id != self.experiment_id
        ):
            raise ValueError(
                "Saved experiment_id differs from the requested experiment"
            )
        self.defaults = report.get("training_defaults", LEGACY_TRAINING)
        _validate_training(self.defaults, "default")
        self.training_commit = report["commit"]
        self.training_modified = report.get("local_source_changes")
        # Rescoring never changes how the weights were fitted. A request whose
        # per-role settings differ from the fitted run's would report settings
        # that never trained these checkpoints.
        if "training_by_role" in saved or "run_id" in report:
            fitted = saved.get("training_by_role")
        else:
            # Runs recorded before per-role settings trained both roles alike.
            fitted = {model["id"]: training for model in plan["models"]}
        requested = plan.get(
            "training_by_role", {role: plan["training"] for role in self.models}
        )
        if experiment is not None:
            # Apply explicit YAML settings over the defaults at fit time. Never
            # resolve or instantiate the optimizer named by the saved report.
            if variant is not None:
                experiment = variant._apply(experiment, self.defaults)
            requested = _role_training(experiment, self.defaults)
        if not isinstance(requested, dict) or requested.keys() != self.models.keys():
            raise ValueError("Invalid requested training_by_role")
        if not isinstance(fitted, dict) or fitted.keys() != requested.keys():
            raise ValueError("Invalid saved training_by_role")
        for role, role_plan in fitted.items():
            _validate_training(role_plan, role, metrics)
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
                    not isinstance(entries, dict)
                    or entries.keys() != seeds
                    or any(
                        not _valid_selection(entry, fitted[role])
                        for entry in entries.values()
                    )
                    for role, entries in self.selection.items()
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

        self.checkpoint_hashes = report.get("checkpoint_sha256")
        if (
            "checkpoint_sha256" in report
            and self.checkpoint_hashes != checkpoint_hashes(self.root, plan)
        ):
            raise ValueError(
                "Saved checkpoint fingerprints differ from the selected weights"
            )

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
