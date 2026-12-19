"""Training policy for reproducing a cited experiment on a shared split."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any, override

from pyhealth.benchmarks import ModelBenchmark
from pyhealth.benchmarks._serialization import _resolve


class ModelReproduction(ModelBenchmark):
    """Execute a paired task through the ModelBenchmark evaluation loop.

    Use :class:`~pyhealth.reproductions.Reproduction` for the complete workflow.
    This lower-level runner requires shared training settings and restores the
    best validation checkpoint before scoring.

    Args:
        env: Device and private output and cache directories.
        tasks: Resolved tasks including both models and dataset roots.

    Examples:
        >>> runner = ModelReproduction({"compute": {"device": "cpu"}}, [])
    """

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
        from pyhealth.trainer import Trainer, logger
        from pyhealth.utils import set_seed

        training = task["training"]
        options = training["trainer"]
        if model.get("training"):
            raise ValueError("Both roles must share the same training settings")
        if (
            output_dir is None
            or not options.get("monitor")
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
            trainer = Trainer(
                model=_resolve(model["target"])(
                    dataset=train, **model.get("params", {})
                ),
                metrics=training["metrics"],
                device=self.device,
                output_path=str(output_dir),
                exp_name=seed_name,
            )
            trainer.train(
                train_dataloader=get_dataloader(
                    train, batch_size, shuffle=True, seed=seed
                ),
                val_dataloader=get_dataloader(validation, batch_size),
                epochs=training["epochs"],
                optimizer_class=_resolve(optimizer["target"]),
                optimizer_params=optimizer["params"],
                **options,
            )
            # Trainer restores best.ckpt when available, otherwise it silently
            # keeps the last epoch. Never score that fallback as a reproduction.
            if not checkpoint.is_file():
                raise ValueError(f"Seed {seed}: missing validation-selected best.ckpt")
            scores = trainer.evaluate(get_dataloader(test, batch_size))
        finally:
            # Trainer attaches a per-run file handler to its module logger.
            for handler in list(logger.handlers):
                if handler not in handlers:
                    logger.removeHandler(handler)
                    handler.close()

        return {key: float(value) for key, value in scores.items()}
