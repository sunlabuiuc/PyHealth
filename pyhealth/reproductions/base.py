"""Plan and execute a paired reproduction independently of the CLI."""

import copy
import json
import subprocess
import tempfile
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path

from pyhealth.benchmarks.model import _write_json

from .checkpoints import SavedRun, checkpoint_hashes
from .config import Experiment
from .model import ModelReproduction
from .provenance import experiment_key, new_run_id
from .results import ROLES, collect_scores, compare
from .training import DEFAULT_TRAINING
from .validation import _preflight_scoring, _preflight_training
from .variants import Variant


def _source_revision(repo: Path) -> tuple[str, bool]:
    """Read the checkout revision and any local changes under pyhealth/."""
    try:
        git_root = Path(
            subprocess.check_output(
                ["git", "rev-parse", "--show-toplevel"], cwd=repo, text=True
            ).strip()
        )
        if git_root.resolve() != repo or not (repo / "pyproject.toml").is_file():
            raise ValueError("Run from an editable PyHealth Git checkout")
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()
        modified = bool(
            subprocess.check_output(
                [
                    "git",
                    "status",
                    "--porcelain",
                    "--untracked-files=normal",
                    "--",
                    "pyhealth",
                ],
                cwd=repo,
                text=True,
            ).strip()
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError("Run from an editable PyHealth Git checkout") from exc
    return commit, modified


class Reproduction:
    """Compare a published claim with a PyHealth port and a baseline.

    Construction checks trusted model and task targets and scoring keys.
    Previewing a plan or starting a new fit also checks training settings.
    Replay compares those settings against the saved fit without constructing
    an optimizer.

    Args:
        experiment: Parsed experiment with the paper and both models.
        device: PyTorch device used by both models.
        exclude_paper_gap: Metrics whose published definitions are incompatible.
            These still receive a baseline comparison.
        variant: Optional named exploratory changes applied before preflight.

    Examples:
        >>> from pathlib import Path
        >>> path = Path("leaderboard/research/rq5/example.yaml")
        >>> from pyhealth.reproductions import load_experiment
        >>> run = Reproduction(load_experiment(path))
        >>> run.plan()["training"]["epochs"]
        10
    """

    def __init__(
        self,
        experiment: Experiment,
        *,
        device: str = "cpu",
        exclude_paper_gap: Iterable[str] = (),
        variant: Variant | None = None,
    ):
        # Preserve the base recipe for replay. Applying a variant can discard
        # optimizer parameters depending on the default class at fit time.
        self._base_experiment = experiment
        self.variant = variant.model_copy(deep=True) if variant else None
        if self.variant is not None:
            experiment = self.variant.apply(experiment)
        self.experiment = experiment
        self.device = device
        self.excluded = set(exclude_paper_gap)
        if not self.excluded.issubset(experiment.metric_names):
            raise ValueError("Excluded gaps must name paper metrics")
        self._mode = _preflight_scoring(experiment)

    def plan(self, version: str = "HEAD") -> dict:
        """Return the portable task configuration for both roles.

        ``training`` holds the settings both roles share. ``training_by_role``
        holds the effective plan of each role after its overrides. Neither
        contains local paths.

        Args:
            version: Source revision used to identify both model configurations.
        """
        shared, roles = _preflight_training(self.experiment, self._mode)
        task = self._scoring_plan(version)
        task["training"] = shared
        task["training_by_role"] = roles
        return task

    def _scoring_plan(self, version: str) -> dict:
        """Build the task, model pair and scoring keys shared by fit and replay."""
        experiment = self.experiment
        controls = experiment.controls
        return {
            "task": {
                "id": controls.task.name,
                "target": f"pyhealth.tasks.{controls.task.name}",
                "dataset": {
                    "target": f"pyhealth.datasets.{controls.dataset.name}",
                    **controls.dataset.params,
                },
                **(
                    {"params": controls.task.params.copy()}
                    if controls.task.params
                    else {}
                ),
            },
            "split": controls.benchmark_split(),
            "training": {"metrics": experiment.metric_names},
            "models": [
                {
                    "id": "reproduction",
                    "version": version,
                    "target": experiment.reproduction.model,
                    **(
                        {"params": experiment.reproduction.params.copy()}
                        if experiment.reproduction.params
                        else {}
                    ),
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
        data_root: Path | None = None,
        evaluate_from: Path | None = None,
        output_dir: Path,
        command: str | None = None,
        on_start: Callable[[Path], None] | None = None,
        require_clean_source: bool = False,
        reinstate_paper_gap: Iterable[str] = (),
        correct_deviations: Mapping[int, int | None] | None = None,
        correction_reason: str | None = None,
    ) -> dict:
        """Train or rescore both models and write a private aggregate report.

        Args:
            data_root: Prepared local cohort for training.
            evaluate_from: Trusted training run to rescore instead of training.
            output_dir: Parent for a new run outside the checkout.
            command: Portable invocation to record in the report.
            on_start: Optional callback receiving the new private directory.
            require_clean_source: Reject local source changes and saved runs
                without a clean training revision before starting an export.
            reinstate_paper_gap: Previously withheld metrics to compare on replay.
            correct_deviations: Map one-based training deviation positions to
                evaluation positions, or None to withdraw a specific deviation.
            correction_reason: Explanation for corrections or reinstated gaps.

        Returns:
            Report with configuration, provenance, per-seed scores and summary.

        Raises:
            ValueError: Invalid inputs, incompatible artifacts or incomplete scores.
        """
        experiment = self.experiment
        if (evaluate_from is None) == (data_root is None):
            raise ValueError("Choose exactly one of data_root or evaluate_from")
        if data_root is not None:
            data_root = data_root.expanduser().resolve()
            if not data_root.is_dir():
                raise ValueError(f"Dataset root is not a directory: {data_root}")
        saved = (
            SavedRun(
                evaluate_from,
                self._scoring_plan("HEAD"),
                experiment=self._base_experiment,
                variant=self.variant,
            )
            if evaluate_from is not None
            else None
        )
        variant = saved.variant if saved else self.variant
        repo = Path(__file__).resolve().parents[2]
        commit, modified = _source_revision(repo)
        if require_clean_source:
            if modified:
                raise ValueError("Export requires a clean pyhealth/ source tree")
            if saved and saved.training_modified is not False:
                raise ValueError(
                    "Export requires a saved run trained with clean PyHealth sources"
                )
        paper = experiment.paper.model_dump()
        notes = experiment.documentation
        documentation = notes.model_dump(exclude_none=True)
        deviations = notes.deviation_summaries
        excluded = self.excluded
        reinstated = set(reinstate_paper_gap)
        if correction_reason is not None:
            if not isinstance(correction_reason, str) or not correction_reason.strip():
                raise ValueError("Correction reason must be nonblank text")
            correction_reason = correction_reason.strip()
        if correct_deviations is not None and not isinstance(
            correct_deviations, Mapping
        ):
            raise ValueError(
                "Deviation corrections must map training to evaluation indices"
            )
        if saved:
            deviations, excluded, correction, changes = (
                saved.provenance.evaluation_disclosures(
                    paper,
                    notes,
                    excluded,
                    reinstated,
                    correction_reason,
                    correct_deviations,
                )
            )
        elif reinstated or correct_deviations or correction_reason is not None:
            raise ValueError("Corrections and reinstatement require evaluate_from")
        task = self._scoring_plan(saved.training_commit) if saved else self.plan(commit)
        parent = output_dir.expanduser().resolve()
        if parent.is_relative_to(repo):
            raise ValueError("Keep private outputs outside the PyHealth checkout")
        if saved and parent.is_relative_to(saved.root):
            raise ValueError("Choose an output parent outside the saved training run")
        parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        root = Path(tempfile.mkdtemp(prefix="reproduction-", dir=parent))
        if on_start is not None:
            on_start(root)
        if saved:
            results = saved.rescore(self.device)
            scores = collect_scores(results, task, saved.root)
            selection = saved.selection
            # The report keeps the training facts of the fitted run. Scoring
            # keys and scores are the only parts that come from this request.
            task["training"] = saved.training
            task["training_by_role"] = saved.training_by_role
        else:
            # Bind the private data root on an execution copy. The plan that
            # the report keeps stays portable.
            execution = copy.deepcopy(task)
            execution["task"]["dataset"]["root"] = str(data_root)
            runner = ModelReproduction(
                {
                    "compute": {"device": self.device},
                    "paths": {
                        "output_dir": str(root),
                        "cache_dir": str(root / "cache"),
                    },
                },
                [execution],
            )
            results = runner.run()
            scores = collect_scores(results, task, root)
            selection = {
                role: {
                    str(seed): evidence
                    for (task_id, fitted, seed), evidence in runner.selection.items()
                    if task_id == task["task"]["id"] and fitted == role
                }
                for role in ROLES
            }
        reported = {m.name: m.reported_value for m in experiment.paper.metrics}
        rows = compare(scores, reported, excluded)
        # Training can span a checkout change. Keep that run private on replay too.
        modified = modified or _source_revision(repo) != (commit, False)
        run_id = new_run_id()
        fingerprints = (
            saved.checkpoint_hashes if saved else checkpoint_hashes(root, task)
        )
        report = {
            "experiment_id": saved.experiment_id
            if saved
            else (
                experiment.experiment_id
                or experiment_key(paper, experiment.reproduction.model)
            ),
            "training_defaults": copy.deepcopy(
                saved.defaults if saved else DEFAULT_TRAINING
            ),
            **({"checkpoint_sha256": fingerprints} if fingerprints is not None else {}),
            "run_id": run_id,
            "training_run_id": saved.provenance.run_id if saved else run_id,
            "paper": paper,
            "documentation": documentation,
            "deviations": deviations,
            "excluded_paper_gaps": sorted(excluded),
            "configuration": task,
            "mode": "evaluation" if saved else "training",
            "device": self.device,
            "commit": commit,
            "local_source_changes": modified,
            "command": command,
            "scores": scores,
            **({"selection": selection} if selection is not None else {}),
            "summary": rows,
        }
        if variant:
            report["variant"] = variant.model_dump(exclude_unset=True)
        if saved:
            report["deviation_changes"] = changes
            report["training_provenance"] = saved.provenance.snapshot()
            report["training_report_sha256"] = saved.provenance.digest
            if correction is not None:
                report["correction"] = correction
            report["evaluation_metrics"] = saved.metrics
            report["training_commit"] = saved.training_commit
            report["training_metrics"] = saved.training_metrics
            report["training_local_source_changes"] = saved.training_modified
        # Never copy benchmark directories or arbitrary Result metadata into exports.
        # Reject non-finite derived gaps before writing.
        json.dumps(report, allow_nan=False)
        _write_json(root / "result.json", report)
        return report
