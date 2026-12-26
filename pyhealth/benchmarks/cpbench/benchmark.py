"""Evaluate the supplied experiments and return their results."""

import random
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks import Benchmark, Evaluation, Result
from pyhealth.utils import preserve_rng_state

from . import adapters
from .results import save_results
from .shared.tuning import run_tuned


class CPBench(Benchmark):
    """Run evaluations and return one Result per evaluation.

    ``cache_dir`` enables reusable datasets, checkpoints and model outputs.
    With ``output_dir``, the validated results are written atomically to
    ``output_dir/results.json``; reusing the directory replaces that file.
    Results are returned either way. Adapters never write to ``output_dir``:
    reusable artifacts belong under ``cache_dir``. See :ref:`cpbench-guide` for
    configuration, supported adapters and complete examples.

    Examples:
        >>> CPBench().evaluate([])
        {}
        >>> from tempfile import TemporaryDirectory
        >>> with TemporaryDirectory() as directory:
        ...     CPBench().evaluate([], output_dir=Path(directory))
        ...     print(sorted(p.name for p in Path(directory).iterdir()))
        {}
        ['results.json']
    """

    @property
    def name(self) -> str:
        return "cpbench"

    def validate_evaluations(self, evaluations: Sequence[Evaluation]) -> None:
        """Reject malformed specifications and unsupported methods before running."""
        super().validate_evaluations(evaluations)

        for evaluation in evaluations:
            validate_evaluation(**evaluation.params)

            method = evaluation.params["method"]["class"]
            if method not in adapters.ADAPTERS:
                raise ValueError(f"No CPBench adapter for {method!r}")

    def validate_results(
        self,
        evaluations: Sequence[Evaluation],
        results: Mapping[Evaluation, Result],
    ) -> None:
        """Check result correspondence and adapter return values.

        Metric names and values are checked by each adapter's scorer.
        """
        super().validate_results(evaluations, results)

        for evaluation, result in results.items():
            if not isinstance(result, Result):
                raise TypeError(f"{evaluation.id}: adapter must return a Result")

            if result.status not in ("success", "failed"):
                raise ValueError(
                    f"{evaluation.id}: invalid result status {result.status!r}"
                )

            if not isinstance(result.metrics, Mapping):
                raise TypeError(f"{evaluation.id}: result.metrics must be a mapping")

    def _evaluate(
        self,
        evaluations: Sequence[Evaluation],
        cache_dir: Path | None,
        output_dir: Path | None,
    ) -> dict[Evaluation, Result]:
        results = self._run_evaluations(evaluations, cache_dir)
        # Benchmark.evaluate is final and validates only after this method returns,
        # so validate here to keep an invalid batch out of results.json.
        self.validate_results(evaluations, results)
        if output_dir is not None:
            save_results(results, Path(output_dir) / "results.json")

        return results

    def _run_evaluations(
        self, evaluations: Sequence[Evaluation], cache_dir: Path | None
    ) -> dict[Evaluation, Result]:
        results = {}

        for evaluation in evaluations:
            try:
                seed = evaluation.params["protocol"].get("seed", 0)

                def run_seeded(item, directory, seed=seed):
                    # Every adapter call, tuning candidates included, starts from the seed.
                    with _seeded(seed):
                        return adapters.run(item, directory)

                result = run_tuned(evaluation, cache_dir, run_seeded)

                results[evaluation] = result

            except Exception as exc:  # noqa: BLE001 - Isolate evaluation failures.
                results[evaluation] = Result(
                    "failed",
                    {},
                    {
                        "error": str(exc),
                        "error_type": type(exc).__name__,
                    },
                )

        return results


def validate_evaluation(*, dataset, task, model, method, metrics, protocol):
    """Validate configuration before adapter dispatch or model/data preparation.

    Requires dataset, task, model, method, metrics and protocol blocks. The model
    supplies training settings; ``task.attributes`` may add patient record fields to
    samples. Generated artifact paths are not accepted. Split
    outputs use train/calibration/test, with optional validation second.
    See :ref:`cpbench-guide` for a complete evaluation.

    Examples:
        >>> validate_evaluation(**evaluation.params)  # doctest: +SKIP
    """
    _component(dataset, "dataset")
    _component(task, "task", {"attributes"})
    _mapping(task.get("attributes", {}), "task.attributes")
    _component(model, "model", {"training"})
    _mapping(model.get("training"), "model.training")
    _component(method, "method", {"options"})
    if "cache_dir" in dataset.get("params", {}):
        raise ValueError("dataset cache_dir is managed by CPBench; pass it to evaluate")

    _mapping(method.get("options", {}), "method.options")

    if (
        not isinstance(metrics, (list, tuple))
        or not metrics
        or any(not isinstance(name, str) or not name for name in metrics)
    ):
        raise ValueError("metrics must be a nonempty list or tuple of names")

    _mapping(protocol, "protocol")
    _validate_protocol(**protocol)


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping")


def _component(value, name, extra_keys=()):
    _mapping(value, name)

    unknown = set(value) - {"class", "params", *extra_keys}
    if unknown:
        raise ValueError(f"unknown {name} keys: {sorted(unknown)}")

    if not callable(value.get("class")):
        raise TypeError(f'{name}["class"] must be an importable class or factory')

    _mapping(value.get("params", {}), f"{name}.params")


def _validate_protocol(
    *, split, seed=0, batch_size=32, device="cpu", order="dataset", feedback="none",
    redraw=None, tuning=False, subgroups=None,
):
    _component(split, "protocol.split")

    if subgroups is not None and not _field_names(subgroups):
        raise ValueError("protocol.subgroups must list distinct sample field names")

    if not isinstance(tuning, bool):
        raise ValueError("protocol.tuning must be a boolean")  # noqa: TRY004 - a bad config value is a ValueError here

    if redraw is not None:
        required = {"index", "calibration_fraction"}
        optional = {"calibration_patients", "calibrate_on", "test_shift"}
        if not isinstance(redraw, Mapping) or not required <= set(redraw) <= required | optional:
            raise ValueError(
                "protocol.redraw needs index and calibration_fraction, "
                "and optionally calibration_patients, calibrate_on and test_shift"
            )
        shift = redraw.get("test_shift")
        if shift is not None and (
            not isinstance(shift, Mapping)
            or set(shift) - {"kind", "strength", "calibration"}
            or not {"kind", "strength"} <= set(shift)
            or shift["kind"] not in ("label", "covariate", "confidence")
            or isinstance(shift["strength"], bool)
            or not isinstance(shift["strength"], (int, float))
            or shift.get("calibration", "source") not in ("source", "target")
        ):
                raise ValueError(
                    "protocol.redraw.test_shift needs kind ('label', 'covariate' or 'confidence'), a numeric "
                    "strength and optionally calibration ('source' or 'target')"
                )
        if redraw.get("calibrate_on", "pool") not in ("source", "pool"):
            raise ValueError("protocol.redraw.calibrate_on must be 'source' or 'pool'")
        budget = redraw.get("calibration_patients", 1)
        if isinstance(budget, bool) or not isinstance(budget, int) or budget < 1:
            raise ValueError("protocol.redraw.calibration_patients must be a positive integer")
        index, fraction = redraw["index"], redraw["calibration_fraction"]
        if isinstance(index, bool) or not isinstance(index, int) or index < 0:
            raise ValueError("protocol.redraw.index must be a non-negative integer")
        if not isinstance(fraction, float) or not 0.0 < fraction < 1.0:
            raise ValueError("protocol.redraw.calibration_fraction must be in (0, 1)")

    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("protocol.seed must be an integer in [0, 2**32)")

    if (
        isinstance(batch_size, bool)
        or not isinstance(batch_size, int)
        or batch_size <= 0
    ):
        raise ValueError("protocol.batch_size must be a positive integer")

    if not isinstance(device, str):
        raise TypeError("protocol.device must be a string")

    if (
        not isinstance(order, str)
        or not order
        or not isinstance(feedback, str)
        or not feedback
    ):
        raise TypeError("protocol.order and protocol.feedback must be nonempty strings")


def _field_names(value):
    return (
        isinstance(value, (list, tuple))
        and len(value) > 0
        and all(isinstance(name, str) and name for name in value)
        and len(set(value)) == len(value)
    )


@contextmanager
def _seeded(seed):
    """Seed an evaluation and restore the caller's random states on exit."""
    with preserve_rng_state():
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        yield
