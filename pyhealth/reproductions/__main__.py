"""Validate or run a trusted reproduction experiment.

Target resolution imports Python modules. Only use configurations you trust.
"""

import argparse
import json
import os
import shlex
import subprocess
import tempfile
from pathlib import Path

import yaml

from pyhealth.benchmarks.model import _write_json

from .base import Reproduction
from .config import load_experiment
from .variants import load_variants

EXPORT_ROOT = Path(__file__).resolve().parents[2] / "leaderboard" / "research" / "rq5"


def _portable_command(args: argparse.Namespace, variant_name: str | None = None) -> str:
    """Record the CLI invocation without local paths."""
    source = (
        '--evaluate-from "$SAVED_RUN"'
        if args.evaluate_from is not None
        else '--data-root "$DATA_ROOT"'
    )
    command = (
        'python -m pyhealth.reproductions "$EXPERIMENT" '
        f'{source} --output-dir "$OUTPUT_DIR" '
        f"--device {shlex.quote(args.device)}"
    )
    if variant_name:
        command += f' --variants "$VARIANTS" --variant {shlex.quote(variant_name)}'
    for key in args.exclude_paper_gap:
        command += f" --exclude-paper-gap {shlex.quote(key)}"
    for key in args.reinstate_paper_gap:
        command += f" --reinstate-paper-gap {shlex.quote(key)}"
    for old, new in args.correct_deviation.items():
        command += f" --correct-deviation {old} {new if new is not None else 'remove'}"
    if args.correction_reason is not None:
        command += ' --correction-reason "$CORRECTION_REASON"'
    return command + (" --export" if args.export else "")


def _announce(root: Path) -> None:
    print(f"Private run: {root}", flush=True)


def _execute(args: argparse.Namespace, reproduction: Reproduction) -> None:
    """Run one preflighted experiment and optionally publish its aggregate report."""
    experiment = reproduction.experiment
    name = reproduction.variant.name if reproduction.variant else None
    if name:
        print(f"Running exploratory variant: {name}", flush=True)
    controls = experiment.controls
    if args.export:
        destination = (
            EXPORT_ROOT
            / controls.dataset.name
            / controls.task.name
            / experiment.reproduction.model
            / "result.json"
        )
        if destination.exists():
            raise ValueError(f"Export already exists: {destination}.")
    report = reproduction.run(
        data_root=args.data_root,
        evaluate_from=args.evaluate_from,
        output_dir=args.output_dir,
        command=_portable_command(args, name),
        on_start=_announce,
        require_clean_source=args.export,
        reinstate_paper_gap=args.reinstate_paper_gap,
        correct_deviations=args.correct_deviation,
        correction_reason=args.correction_reason,
    )
    if args.evaluate_from is not None:
        print(json.dumps(report["configuration"], indent=2))
    print(f"Experiment: {report['experiment_id']}")
    print(f"Run: {report['run_id']}")
    print(f"Training run: {report['training_run_id']}")
    if report["local_source_changes"]:
        if args.export:
            raise ValueError(
                "PyHealth sources changed during the run. Kept results private."
            )
        print("Warning: local PyHealth changes are not captured by the commit.")
    print(json.dumps(report["summary"], indent=2))
    if args.export:
        if "variant" in report:
            raise ValueError("Exploratory variant results cannot be exported")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
            staged = Path(temp) / "result.json"
            _write_json(staged, report)
            os.link(staged, destination)
        print(f"Aggregate export: {destination}")


def main(argv: list[str] | None = None) -> None:
    """Validate, train or rescore a trusted reproduction experiment.

    Examples:
        >>> main(["leaderboard/research/rq5/example.yaml", "--validate-only"])  # doctest: +ELLIPSIS
        Synthetic binary study...
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument(
        "--variants", type=Path, help="YAML file of named exploratory trials."
    )
    parser.add_argument("--variant", help="Select one trial by name from --variants.")
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--validate-only", action="store_true", help="Check the plan without training."
    )
    actions.add_argument(
        "--export",
        action="store_true",
        help="Write aggregate results to the leaderboard tree. Requires clean PyHealth sources.",
    )
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument(
        "--data-root",
        help="Prepared dataset directory (defaults to PYHEALTH_DATA_ROOT).",
        type=Path,
    )
    inputs.add_argument(
        "--evaluate-from",
        type=Path,
        help="Rescore a trusted private training run without retraining.",
    )
    parser.add_argument(
        "--output-dir",
        help="Parent for fresh private runs, outside the checkout.",
        type=Path,
        default=Path("~/.pyhealth/rq5/runs"),
    )
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda", "mps"])
    parser.add_argument(
        "--exclude-paper-gap",
        action="append",
        default=[],
        metavar="METRIC",
        help="Withhold the paper gap for an incompatible metric. Repeat as needed.",
    )
    parser.add_argument(
        "--reinstate-paper-gap",
        action="append",
        default=[],
        metavar="METRIC",
        help="Explicitly compare a previously withheld paper gap on replay.",
    )
    parser.add_argument(
        "--correct-deviation",
        nargs=2,
        action="append",
        default=[],
        metavar=("TRAINING", "EVALUATION"),
        help="Replace a training deviation with an evaluation entry (one-based positions), or use 'remove' to withdraw it. Repeat as needed.",
    )
    parser.add_argument(
        "--correction-reason",
        help="Public explanation for a paper correction or reinstatement on replay.",
    )
    args = parser.parse_args(argv)
    if args.variant is not None and args.variants is None:
        parser.error("--variant requires --variants.")
    if args.variants and args.export:
        parser.error("Exploratory variants cannot be exported.")
    if args.variants and args.evaluate_from and args.variant is None:
        parser.error("Select one --variant when rescoring with --variants.")
    if (
        args.reinstate_paper_gap
        or args.correct_deviation
        or args.correction_reason is not None
    ) and args.evaluate_from is None:
        parser.error("Corrections and reinstatement require --evaluate-from.")
    corrections = {}
    for old, new in args.correct_deviation:
        try:
            source = int(old)
            target = None if new == "remove" else int(new)
        except ValueError:
            parser.error(
                "--correct-deviation expects two indices or an index and 'remove'."
            )
        if source in corrections:
            parser.error(f"Duplicate correction for training deviation {source}.")
        corrections[source] = target
    args.correct_deviation = corrections
    args.exclude_paper_gap = list(dict.fromkeys(args.exclude_paper_gap))
    args.reinstate_paper_gap = list(dict.fromkeys(args.reinstate_paper_gap))
    if args.validate_only and (
        args.evaluate_from is not None or args.data_root is not None
    ):
        parser.error(
            "--validate-only checks the YAML only. Omit --data-root and --evaluate-from."
        )
    active_variant = None
    try:
        experiment = load_experiment(args.experiment)
        print(experiment.paper.title, flush=True)
        if args.variants:
            variants = load_variants(args.variants)
            if args.variant is not None:
                variants = [v for v in variants if v.name == args.variant]
                if not variants:
                    raise ValueError(f"Unknown variant: {args.variant}")
        else:
            variants = [None]
        # Preflight every selected plan before creating the first run directory.
        runners = []
        for variant in variants:
            active_variant = variant
            if variant:
                print(f"Variant: {variant.name}", flush=True)
            runner = Reproduction(
                experiment,
                device=args.device,
                exclude_paper_gap=args.exclude_paper_gap,
                variant=variant,
            )
            runners.append(runner)
            if args.evaluate_from is None:
                print(json.dumps(runner.plan(), indent=2))
        active_variant = None
        print(f"Device: {args.device}")
        for key in args.exclude_paper_gap:
            print(f"Withholding paper gap: {key}")
        for note in experiment.assumptions:
            print(f"Assumption ({note.availability}) {note.location}: {note.reason}")
        for deviation in experiment.deviation_summaries:
            print(f"Deviation: {deviation}")
        if args.validate_only:
            print("Preflight passed. No models trained.")
            return
        if (
            args.evaluate_from is None
            and args.data_root is None
            and os.getenv("PYHEALTH_DATA_ROOT")
        ):
            args.data_root = Path(os.environ["PYHEALTH_DATA_ROOT"])
        if args.data_root is None and args.evaluate_from is None:
            raise ValueError(
                "Provide --data-root or set PYHEALTH_DATA_ROOT for training, or use --evaluate-from for rescoring"
            )
        for runner in runners:
            active_variant = runner.variant
            _execute(args, runner)
    except (
        OSError,
        ValueError,
        RuntimeError,
        yaml.YAMLError,
        subprocess.CalledProcessError,
    ) as exc:
        context = f" (variant {active_variant.name})" if active_variant else ""
        parser.error(f"{args.experiment}{context}: {exc}")


if __name__ == "__main__":
    main()
