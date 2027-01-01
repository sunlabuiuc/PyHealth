"""Training policy for reproducing a cited experiment on a shared split."""

import math
import numbers
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, override

from pyhealth.benchmarks import ModelBenchmark
from pyhealth.benchmarks._serialization import _resolve
from pyhealth.trainer import Trainer, logger


def _plan(task: Mapping[str, Any], model: Mapping[str, Any]) -> dict:
    """The role's effective training plan, or the shared plan if none is given."""
    if "training_by_role" not in task:
        return task["training"]
    plans = task["training_by_role"]
    if not isinstance(plans, Mapping) or model["id"] not in plans:
        raise ValueError(f"Missing training_by_role plan for {model['id']}")
    return plans[model["id"]]


class _SelectionTrainer(Trainer):
    """Trainer that records checkpoint selection and rejects unusable monitors.

    Trainer compares ``scores[monitor]`` with the best score so far without
    checking that either is finite. Only a saved ``best.ckpt`` shows which
    epoch won. This subclass reads each validation score before Trainer
    compares it and notes each best checkpoint Trainer saves.

    Args:
        validation: Dataloader that Trainer evaluates after each epoch.
        monitor: Validation score that Trainer compares.
        criterion: ``"min"`` or ``"max"``.

    Attributes:
        evidence: The selection rule, the number of validations and the epoch
            and validation score that won. Later fields fill in during training.
    """

    def __init__(self, *args, validation, monitor: str, criterion: str, **kwargs):
        super().__init__(*args, **kwargs)
        self._validation = validation
        self._monitor = monitor
        self._score = None
        self.evidence = {
            "monitor": monitor,
            "monitor_criterion": criterion,
            "validations": 0,
            "best_epoch": None,
            "best_score": None,
        }

    @override
    def evaluate(self, dataloader) -> dict[str, float]:
        scores = super().evaluate(dataloader)
        if dataloader is self._validation:
            score = scores.get(self._monitor)
            if (
                isinstance(score, bool)
                or not isinstance(score, numbers.Real)
                or not math.isfinite(score)
            ):
                # Fail before Trainer can prefer an infinite winner.
                raise ValueError(
                    f"Validation {self._monitor} is missing or not finite at "
                    f"epoch {self.evidence['validations']}: {score!r}"
                )
            self._score = float(score)
            self.evidence["validations"] += 1
        return scores

    @override
    def save_ckpt(self, ckpt_path: str) -> None:
        super().save_ckpt(ckpt_path)
        if Path(ckpt_path).name == "best.ckpt":
            self.evidence["best_epoch"] = self.evidence["validations"] - 1
            self.evidence["best_score"] = self._score


class ModelReproduction(ModelBenchmark):
    """Execute a paired task through the ModelBenchmark evaluation loop.

    Use :class:`~pyhealth.reproductions.Reproduction` for the complete workflow.
    This lower-level runner trains each role with its plan from the task's
    ``training_by_role`` mapping, or the shared ``training`` when that mapping
    is absent. It restores the best validation checkpoint before scoring.

    Args:
        env: Device and private output and cache directories.
        tasks: Resolved tasks including both models and dataset roots.

    Attributes:
        selection: Observed checkpoint selection for each fitted
            ``(task id, model id, seed)``. Each entry records the rule, the number of
            validations and the epoch and validation score that won.

    Examples:
        >>> runner = ModelReproduction({"compute": {"device": "cpu"}}, [])
        >>> runner.selection
        {}
    """

    def __init__(
        self, env: Mapping[str, Any], tasks: Sequence[Mapping[str, Any]]
    ) -> None:
        super().__init__(env, tasks)
        self.selection = {}

    @override
    def _train_and_test(
        self,
        task: Mapping[str, Any],
        model: Mapping[str, Any],
        seed: int,
        parts: tuple[Any, Any, Any],
        output_dir: Path | None,
    ) -> dict[str, float]:
        from pyhealth.datasets import get_dataloader
        from pyhealth.utils import set_seed

        training = _plan(task, model)
        options = training["trainer"]
        monitor, metrics = options["monitor"], training["metrics"]
        if model.get("training"):
            raise ValueError("Set role-specific training with controls_override")
        if (
            output_dir is None
            or not monitor
            or not options.get("load_best_model_at_last")
        ):
            raise ValueError("Reproduction requires a saved validation checkpoint")

        train, validation, test = parts
        batch_size = training["batch_size"]
        optimizer = training["optimizer"]
        seed_name = f"seed{seed}"
        checkpoint = output_dir / seed_name / "best.ckpt"
        if checkpoint.exists():
            raise ValueError(f"Seed {seed}: refusing to reuse an existing best.ckpt")

        set_seed(seed)
        handlers = list(logger.handlers)
        try:
            val_dataloader = get_dataloader(validation, batch_size)
            trainer = _SelectionTrainer(
                model=_resolve(model["target"])(
                    dataset=train, **model.get("params", {})
                ),
                # A scorer key used only to select the checkpoint is computed
                # on validation samples, never on held-out samples.
                metrics=metrics
                if monitor in ("loss", *metrics)
                else [*metrics, monitor],
                device=self.device,
                output_path=str(output_dir),
                exp_name=seed_name,
                validation=val_dataloader,
                monitor=monitor,
                criterion=options["monitor_criterion"],
            )
            trainer.train(
                train_dataloader=get_dataloader(
                    train, batch_size, shuffle=True, seed=seed
                ),
                val_dataloader=val_dataloader,
                epochs=training["epochs"],
                optimizer_class=_resolve(optimizer["target"]),
                optimizer_params=optimizer["params"],
                **options,
            )
            # Trainer restores best.ckpt when available, otherwise it silently
            # keeps the last epoch. Never score that fallback as a reproduction.
            if not checkpoint.is_file():
                raise ValueError(f"Seed {seed}: missing validation-selected best.ckpt")
            if trainer.evidence["best_epoch"] is None:
                raise ValueError(
                    f"Seed {seed}: best.ckpt has no recorded validation win"
                )
            self.selection[(task["task"]["id"], model["id"], seed)] = dict(
                trainer.evidence
            )
            trainer.metrics = metrics
            scores = trainer.evaluate(get_dataloader(test, batch_size))
        finally:
            # Trainer attaches a per-run file handler to its module logger.
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()

        return {key: float(value) for key, value in scores.items()}
