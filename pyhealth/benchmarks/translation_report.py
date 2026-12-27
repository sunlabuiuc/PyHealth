"""RQ7 translation analysis: do model rankings carry over to new clinical tasks?

Reads the ``result.json`` files that
:class:`~pyhealth.benchmarks.ModelBenchmark` writes, laid out as
``<results>/<dataset>/<task>/<model>/result.json``, and compares the ranking
of the model families on the existing benchmark tasks with their ranking on
each new clinical task (Kendall's tau-b). Results run with
:class:`~pyhealth.benchmarks.TranslationBenchmark` also hold the bootstrap
details behind the confidence intervals. See the RQ7 research card,
``docs/research/rq7_clinical_tasks.rst``.

How results are combined:

- **Family.** A model family is represented on a task by the first of its
  models, in the order the config lists them, that has a result there. The
  choice is fixed before any result is seen, never made on test scores.
- **Seeds.** A value is the mean over the split seeds, and an interval the
  mean of the seeds' bounds, that is, the uncertainty with one test set. A
  value that one seed lacks or withholds is not averaged over the others: it
  is missing.
- **Existing tasks.** On each existing task the families are ranked by the
  score, 1 being the best and ties sharing their mean rank. Their mean rank
  over the existing tasks is the ranking that is compared with each new task.
- **Missing families.** Each comparison uses the families with a score on the
  new task and on every existing task, and ranks only those.
- **Interval of tau.** Each bootstrap draw resamples the test patients, takes
  the mean score over the seeds, and repeats the ranking and tau. All families
  see the same patients in a draw. The interval covers the sampling of test
  patients, not of training patients or training runs.
"""

from __future__ import annotations

import csv
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import yaml
from scipy.stats import rankdata

from .robustness import kendall_tau_b
from .translation import CALIBRATION_METRICS, RANK_METRICS

ROLES = ("existing", "new")
SYNTHETIC_VERSION = "synthetic"
_LABELS = {
    "roc_auc": "AUROC",
    "pr_auc": "AUPRC",
    "ECE": "ECE",
    "calibration_slope": "Calibration slope",
}
_MISSING = {"estimate": None, "lower": None, "upper": None}


class SavedResult(NamedTuple):
    """One saved ``result.json``: a model on a task, over the split seeds.

    Examples:
        >>> SavedResult("mimic4", "dka", "rnn", "v1", {}, {}).model
        'rnn'
    """

    dataset: str
    task: str
    model: str
    version: str
    metrics: dict[str, dict[str, float]]
    seeds: dict[str, dict[str, Any]]


def load_results(root: str | Path) -> list[SavedResult]:
    """Loads every ``<dataset>/<task>/<model>/result.json`` under ``root``.

    Args:
        root: The results folder, such as ``leaderboard/research/rq7``.

    Returns:
        The saved results, sorted by dataset, task and model.

    Raises:
        ValueError: If a file has no ``metrics`` or no ``metadata.seeds``.

    Examples:
        >>> import tempfile
        >>> load_results(tempfile.mkdtemp())
        []
    """
    results = []
    for path in sorted(Path(root).glob("*/*/*/result.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        seeds = (data.get("metadata") or {}).get("seeds")
        if seeds is None or data.get("metrics") is None:
            raise ValueError(f"{path} has no metrics or no metadata.seeds")
        dataset, task, model = path.parts[-4:-1]
        version = str(data.get("version", ""))
        results.append(
            SavedResult(dataset, task, model, version, data["metrics"], seeds)
        )
    return results


def load_report_config(path: str | Path) -> dict[str, Any]:
    """Reads and checks the YAML that names the tasks and model families.

    Args:
        path: A file with ``tasks`` (``existing`` and ``new``, each a mapping
            from ``<dataset>/<task>`` to a display name), ``families`` (a
            mapping from the family name to its model ids, in order of
            preference) and optionally ``rank_metrics`` (``roc_auc`` and
            ``pr_auc`` by default; the figure uses the first).

    Returns:
        The config as a dict.

    Raises:
        ValueError: If a section is missing, a task is both existing and new,
            a model is in two families, or a rank metric is unknown.

    Examples:
        >>> load_report_config("examples/clinical_tasks/rq7_report.yaml")[
        ...     "rank_metrics"
        ... ]  # doctest: +SKIP
        ['roc_auc', 'pr_auc']
    """
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    tasks, families = config.get("tasks") or {}, config.get("families")
    if not all(tasks.get(role) for role in ROLES) or not families:
        raise ValueError(f"{path} needs tasks.existing, tasks.new and families")
    if both := set(tasks["existing"]) & set(tasks["new"]):
        raise ValueError(f"tasks are both existing and new: {sorted(both)}")
    models = [model for ids in families.values() for model in ids]
    if len(models) != len(set(models)):
        raise ValueError("a model is listed twice in families")
    metrics = config.setdefault("rank_metrics", list(RANK_METRICS))
    if not metrics or not set(metrics) <= set(RANK_METRICS):
        raise ValueError(f"rank_metrics must be among {RANK_METRICS}, got {metrics}")
    return config


def _seed_details(result: SavedResult) -> list[dict[str, Any] | None]:
    return [seed.get("translation") for seed in result.seeds.values()]


def _over_seeds(parts: Sequence[Mapping[str, Any]]) -> dict[str, float | None]:
    """Mean over seeds of an estimate and its bounds; None if any seed has none."""
    out = {}
    for key in _MISSING:
        values = [part.get(key) for part in parts]
        complete = bool(values) and all(
            value is not None and math.isfinite(value) for value in values
        )
        out[key] = float(np.mean(values)) if complete else None
    return out


def _metric(result: SavedResult, name: str) -> dict[str, float | None]:
    """A metric over the seeds, without an interval if only plain values exist."""
    parts = []
    for seed in result.seeds.values():
        details = seed.get("translation")
        if details is None:
            parts.append({"estimate": (seed.get("metrics") or {}).get(name)})
        else:  # {} when withheld
            parts.append((details.get("metrics") or {}).get(name, {}))
    return _over_seeds(parts)


def _alerts(result: SavedResult) -> dict[str, dict[str, float | None]]:
    per_seed = [(details or {}).get("alerts") or {} for details in _seed_details(result)]
    keys = {key: row["rate"] for alerts in per_seed for key, row in alerts.items()}
    return {
        key: _over_seeds([alerts.get(key, {}) for alerts in per_seed])
        for key in sorted(keys, key=keys.get)
    }


def _draws(result: SavedResult, metric: str) -> np.ndarray | None:
    """The bootstrap draws of a metric, averaged over the seeds."""
    draws = []
    for details in _seed_details(result):
        text = ((details or {}).get("replicates") or {}).get(metric)
        if text is None:
            return None
        draws.append([float(value) for value in text.split()])
    if not draws or len({len(values) for values in draws}) > 1:
        return None
    return np.mean(draws, axis=0)


def _cohorts(result: SavedResult) -> list[str | None]:
    return [(details or {}).get("cohort") for details in _seed_details(result)]


def ranking_tau(
    existing: Mapping[str, Mapping[str, float]], new: Mapping[str, float]
) -> tuple[float, dict[str, tuple[float, float]]]:
    """Compares the ranking on the existing tasks with that on a new task.

    Args:
        existing: Per existing task, the score of each model family; higher is
            better. Every task must have the same families.
        new: The score of each of those families on the new task.

    Returns:
        Kendall's tau-b, and per family its mean rank over the existing tasks
        and its rank on the new task (1 is the best, ties share their mean
        rank). Tau is NaN with fewer than two families, or when one side ties
        them all.

    Raises:
        ValueError: If there is no existing task or the families differ.

    Examples:
        >>> tau, ranks = ranking_tau(
        ...     {"mortality": {"lr": 0.70, "rnn": 0.75, "transformer": 0.80}},
        ...     {"lr": 0.65, "rnn": 0.60, "transformer": 0.90},
        ... )
        >>> round(tau, 3), ranks["lr"]
        (0.333, (3.0, 2.0))
    """
    families = list(new)
    if not existing or any(set(task) != set(new) for task in existing.values()):
        raise ValueError("every existing task needs the families of the new task")
    if not families:
        return math.nan, {}
    before = np.mean(
        [rankdata([-task[f] for f in families]) for task in existing.values()], axis=0
    )
    after = rankdata([-new[f] for f in families])
    tau = kendall_tau_b(before.tolist(), after.tolist())
    ranks = {f: (float(b), float(a)) for f, b, a in zip(families, before, after)}
    return tau, ranks


@dataclass
class TranslationReport:
    """The RQ7 main table, as built by :func:`build_translation_report`.

    Attributes:
        rows: One dict per task and family: ``role``, ``task``, ``name``,
            ``family``, ``model``, ``seeds``, ``metrics`` and ``alerts``
            (``{"estimate", "lower", "upper"}`` per metric or alert rate).
        taus: One dict per rank metric and new task: ``metric``, ``task``,
            ``name``, ``tau``, ``lower``, ``upper``, ``draws`` (finite draws),
            ``existing`` (the tasks behind the ranking) and ``ranks`` (per
            family, on the existing tasks and on the new one).
        notes: What is missing, withheld or not comparable.
        synthetic: Whether any result is synthetic. The table and the figure
            then say so.

    Examples:
        >>> "No results" in TranslationReport().to_markdown()
        True
    """

    rows: list[dict[str, Any]] = field(default_factory=list)
    taus: list[dict[str, Any]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    synthetic: bool = False

    def _alert_keys(self) -> list[str]:
        keys = {key for row in self.rows for key in row["alerts"]}
        return sorted(keys, key=lambda key: float(key.split()[1].rstrip("%")))

    def to_markdown(self) -> str:
        """The main table, the taus and the notes, as Markdown."""
        lines = ["# RQ7: do existing benchmark tasks translate to new ones?", ""]
        if self.synthetic:
            lines += ["**SYNTHETIC DATA. These numbers are not results.**", ""]
        if not self.rows:
            lines += ["No results found for the tasks and families in the config.", ""]
        else:
            alerts = self._alert_keys()
            names = [*RANK_METRICS, *CALIBRATION_METRICS]
            header = ["Tasks", "Task", "Family", "Model", "Seeds"]
            header += [_LABELS[name] for name in names]
            header += [f"Sensitivity, {key} flagged" for key in alerts]
            lines += [_line(header), _line(["---"] * len(header))]
            for row in self.rows:
                cells = [row["role"], row["name"], row["family"], row["model"]]
                cells.append(str(row["seeds"]))
                cells += [_cell(row["metrics"][name]) for name in names]
                cells += [_cell(row["alerts"].get(key, _MISSING)) for key in alerts]
                lines.append(_line(cells))
            lines += [
                "",
                (
                    "Mean over the split seeds [mean of the seeds' 95% bootstrap bounds, "
                    "patients resampled]. n/a: missing, or withheld because too few "
                    "patients are behind it; at a low alert rate, a model with very few "
                    "false alarms is withheld too. ECE is biased upward in a resample, so its "
                    "interval can lie above its value; the ideal slope is 1."
                ),
                "",
            ]
        if self.taus:
            header = ["Ranked by", "New task", "Existing tasks", "Families", "Tau-b"]
            lines += ["## Rank correlation with the existing tasks", ""]
            lines += [_line(header), _line(["---"] * len(header))]
            for tau in self.taus:
                cells = [_LABELS[tau["metric"]], tau["name"], str(len(tau["existing"]))]
                cells.append(str(len(tau["ranks"])))
                cells.append(_cell({**tau, "estimate": tau["tau"]}, digits=2))
                lines.append(_line(cells))
            lines += [
                "",
                (
                    "Tau compares very few families. In an exact two-sided test "
                    "without ties, 6 families need a tau of at least 0.87 (or at most "
                    "-0.87) for p < 0.05, 5 need 1 or -1 (p = 0.017), and with 4 not even "
                    "that is enough (p = 0.083). A tau near 0 does not show that "
                    "the rankings are unrelated. The interval covers the sampling of test "
                    "patients only."
                ),
                "",
            ]
        if self.notes:
            lines += ["## Notes", "", *[f"- {note}" for note in self.notes], ""]
        return "\n".join(lines)

    def write(self, folder: str | Path) -> list[Path]:
        """Writes ``rq7_table.md``, ``rq7_table.csv``, ``rq7_tau.csv``, ``rq7_ranks.png``.

        Returns:
            The files written. Without a rank correlation there is no figure.
        """
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        table = folder / "rq7_table.md"
        table.write_text(self.to_markdown(), encoding="utf-8")

        rows = []
        for row in self.rows:
            out = {k: row[k] for k in ("role", "task", "family", "model", "seeds")}
            out["synthetic"] = self.synthetic
            for name in [*RANK_METRICS, *CALIBRATION_METRICS]:
                out |= _columns(name, row["metrics"][name])
            for key in self._alert_keys():
                name = f"sensitivity_{key.replace(' ', '_')}"
                out |= _columns(name, row["alerts"].get(key, _MISSING))
            rows.append(out)
        written = [table, _write_csv(folder / "rq7_table.csv", rows)]

        rows = [
            {
                "rank_metric": tau["metric"],
                "task": tau["task"],
                "family": family,
                "rank_existing": before,
                "rank_new": after,
                "tau_b": tau["tau"],
                "tau_b_lower": tau["lower"],
                "tau_b_upper": tau["upper"],
                "finite_draws": tau["draws"],
                "existing_tasks": " ".join(tau["existing"]),
                "synthetic": self.synthetic,
            }
            for tau in self.taus
            for family, (before, after) in tau["ranks"].items()
        ]
        written.append(_write_csv(folder / "rq7_tau.csv", rows))
        figure = folder / "rq7_ranks.png"
        if plot_translation_report(self, figure):
            written.append(figure)
        return written


def _line(cells: Sequence[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _cell(value: Mapping[str, Any], digits: int = 3) -> str:
    if value["estimate"] is None:
        return "n/a"
    text = f"{value['estimate']:.{digits}f}"
    if value["lower"] is None or value["upper"] is None:
        return f"{text} [n/a]"
    return f"{text} [{value['lower']:.{digits}f}, {value['upper']:.{digits}f}]"


def _columns(name: str, value: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value["estimate"],
        f"{name}_lower": value["lower"],
        f"{name}_upper": value["upper"],
    }


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> Path:
    """Missing values are empty cells."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return path


def build_translation_report(
    results: Sequence[SavedResult], config: Mapping[str, Any]
) -> TranslationReport:
    """Builds the RQ7 main table and rank correlations from saved results.

    See the module docstring for how families, seeds and tasks are combined.

    Args:
        results: From :func:`load_results`.
        config: From :func:`load_report_config`.

    Returns:
        The report. Anything missing or withheld is in its ``notes``.

    Raises:
        ValueError: If two families were run with different seeds on a task.

    Examples:
        >>> def saved(task, model, auroc):
        ...     seeds = {"42": {"metrics": {"roc_auc": auroc}}}
        ...     return SavedResult("mimic4", task, model, "v1", {}, seeds)
        >>> report = build_translation_report(
        ...     [saved("mortality", "lr", 0.7), saved("mortality", "gru", 0.8),
        ...      saved("dka", "lr", 0.9), saved("dka", "gru", 0.6)],
        ...     {"tasks": {"existing": {"mimic4/mortality": "Mortality"},
        ...                "new": {"mimic4/dka": "DKA"}},
        ...      "families": {"Linear": ["lr"], "RNN": ["gru"]},
        ...      "rank_metrics": ["roc_auc"]},
        ... )
        >>> report.taus[0]["tau"], report.taus[0]["lower"]
        (-1.0, None)
    """
    report = TranslationReport(
        synthetic=any(r.version.startswith(SYNTHETIC_VERSION) for r in results)
    )
    saved = {(f"{r.dataset}/{r.task}", r.model): r for r in results}
    listed = {task for role in ROLES for task in config["tasks"][role]}
    models = {model for ids in config["families"].values() for model in ids}
    for task, model in sorted(saved):
        if task not in listed or model not in models:
            report.notes.append(f"{task}, {model}: not in the config, left out.")

    chosen: dict[str, dict[str, SavedResult]] = {}
    for role in ROLES:
        for task, name in config["tasks"][role].items():
            chosen[task] = _choose(task, saved, config["families"], report.notes)
            for family, result in chosen[task].items():
                metrics = {
                    metric: _metric(result, metric)
                    for metric in (*RANK_METRICS, *CALIBRATION_METRICS)
                }
                report.rows.append(
                    {
                        "role": role,
                        "task": task,
                        "name": name,
                        "family": family,
                        "model": result.model,
                        "seeds": len(result.seeds),
                        "metrics": metrics,
                        "alerts": _alerts(result),
                    }
                )
    for metric in config["rank_metrics"]:
        for task, name in config["tasks"]["new"].items():
            tau = _compare(metric, task, name, chosen, config, report.notes)
            if tau is not None:
                report.taus.append(tau)
    return report


def _choose(
    task: str,
    saved: Mapping[tuple[str, str], SavedResult],
    families: Mapping[str, Sequence[str]],
    notes: list[str],
) -> dict[str, SavedResult]:
    """The result that represents each family on a task."""
    chosen = {}
    for family, models in families.items():
        found = [model for model in models if (task, model) in saved]
        if not found:
            continue
        chosen[family] = saved[task, found[0]]
        if found[0] != models[0]:
            notes.append(f"{task}: {family} is {found[0]}, as {models[0]} has no result.")
        if found[1:]:
            notes.append(f"{task}: {family} is {found[0]}; {found[1:]} not shown.")
    if not chosen:
        notes.append(f"{task}: no results.")
        return chosen
    if missing := [family for family in families if family not in chosen]:
        notes.append(f"{task}: no result for {', '.join(missing)}.")
    seeds = {family: sorted(result.seeds) for family, result in chosen.items()}
    if len({tuple(values) for values in seeds.values()}) > 1:
        raise ValueError(f"{task}: the families were run with different seeds: {seeds}")
    for family, result in chosen.items():
        details = _seed_details(result)
        if None in details:
            notes.append(f"{task}, {family}: no bootstrap details, so no intervals.")
        elif any(d.get("suppressed") for d in details):
            notes.append(f"{task}, {family}: withheld, too few patients in a test set.")
    return chosen


def _compare(
    metric: str,
    task: str,
    name: str,
    chosen: Mapping[str, Mapping[str, SavedResult]],
    config: Mapping[str, Any],
    notes: list[str],
) -> dict[str, Any] | None:
    """Tau between the ranking on the existing tasks and on ``task``."""
    existing = [t for t in config["tasks"]["existing"] if chosen[t]]
    if not existing or not chosen[task]:
        return None
    tasks = [*existing, task]
    scores = {
        t: {f: _metric(r, metric)["estimate"] for f, r in chosen[t].items()}
        for t in tasks
    }
    families = [
        f
        for f in config["families"]
        if all(scores[t].get(f) is not None for t in tasks)
    ]
    label = f"{name}, {_LABELS[metric]} ranking"
    left_out = [f for f in config["families"] if f not in families]
    if left_out:
        notes.append(
            f"{label}: without {', '.join(left_out)} (no score on every task used)."
        )
    if len(families) < 2:
        notes.append(f"{label}: fewer than two families to compare, no tau.")
        return None

    def compare(at: Mapping[str, Mapping[str, float]]) -> tuple[float, Any]:
        table = {t: {f: at[t][f] for f in families} for t in tasks}
        return ranking_tau({t: table[t] for t in existing}, table[task])

    tau, ranks = compare(scores)
    out = {
        "metric": metric,
        "task": task,
        "name": name,
        "tau": tau if math.isfinite(tau) else None,
        "lower": None,
        "upper": None,
        "draws": 0,
        "existing": existing,
        "ranks": ranks,
    }
    draws = {t: {f: _draws(chosen[t][f], metric) for f in families} for t in tasks}
    if any(values is None for by_family in draws.values() for values in by_family.values()):
        notes.append(f"{label}: no interval, as some results have no bootstrap draws.")
        return out
    unpaired = [
        t for t in tasks if len({tuple(_cohorts(chosen[t][f])) for f in families}) > 1
    ]
    if unpaired:
        notes.append(
            f"{label}: no interval, as the families were not tested on the same "
            f"patients and labels in {', '.join(unpaired)}."
        )
        return out
    sizes = {len(values) for by_family in draws.values() for values in by_family.values()}
    if len(sizes) > 1:
        notes.append(f"{label}: no interval, as the numbers of draws differ.")
        return out
    taus = []
    for i in range(sizes.pop()):
        at = {t: {f: draws[t][f][i] for f in families} for t in tasks}
        if all(math.isfinite(v) for by_family in at.values() for v in by_family.values()):
            taus.append(compare(at)[0])
    finite = [value for value in taus if math.isfinite(value)]
    if finite and out["tau"] is not None:
        out["lower"], out["upper"] = map(float, np.quantile(finite, [0.025, 0.975]))
        out["draws"] = len(finite)
    return out


def plot_translation_report(report: TranslationReport, path: str | Path) -> int:
    """Draws each family's rank on the existing tasks against each new task.

    One panel per new task, for the first rank metric. A family on the
    diagonal kept its rank; above it, it does better on the new task.

    Args:
        report: From :func:`build_translation_report`.
        path: Image file to write.

    Returns:
        The number of panels; nothing is written for 0.

    Examples:
        >>> plot_translation_report(TranslationReport(), "unused.png")
        0
    """
    if not report.taus:
        return 0
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    metric = report.taus[0]["metric"]
    panels = [tau for tau in report.taus if tau["metric"] == metric]
    ink, muted, grid, accent = "#191919", "#666666", "#e4e4e4", "#257de0"
    n_cols = min(3, len(panels))
    n_rows = math.ceil(len(panels) / n_cols)
    size = (max(3.7 * n_cols, 6.0), 3.7 * n_rows + 1.0)
    figure = Figure(figsize=size, layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.subplots(n_rows, n_cols, squeeze=False).ravel()
    for ax in axes[len(panels) :]:
        ax.set_visible(False)
    for ax, tau in zip(axes, panels):
        n = len(tau["ranks"])
        ax.plot([1, n], [1, n], color=muted, linewidth=0.8, zorder=1)
        rows: dict[float, list[tuple[float, str]]] = {}
        for family, (before, after) in tau["ranks"].items():
            rows.setdefault(after, []).append((before, family))
        for after, row in rows.items():
            for k, (before, family) in enumerate(sorted(row)):
                ax.scatter(
                    before, after, s=64, color=accent, edgecolor="white", linewidth=2, zorder=3
                )
                # m tied families leave m rows free, so their labels are stacked
                # above and below the dots: 1, -1, 2, -2, ... steps away.
                step = 0 if len(row) == 1 else (k // 2 + 1) * (1 if k % 2 else -1)
                left = before < (n + 1) / 2  # the x axis is reversed
                ax.annotate(
                    family,
                    (before, after),
                    xytext=(-8 if left else 8, after + 0.36 * step),
                    textcoords=("offset points", "data"),
                    ha="right" if left else "left",
                    va="center",
                    fontsize=8,
                    color=ink,
                    zorder=4,
                    bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.8, "pad": 1},
                    arrowprops={"arrowstyle": "-", "color": muted, "linewidth": 0.6}
                    if step
                    else None,
                )
        interval = _cell({**tau, "estimate": tau["tau"]}, digits=2)
        ax.set_title(f"{tau['name']}\ntau-b {interval}", fontsize=9, color=ink)
        ax.set_xlim(n + 0.5, 0.5)
        ax.set_ylim(n + 0.5, 0.5)
        ax.set_xticks(range(1, n + 1))
        ax.set_yticks(range(1, n + 1))
        ax.grid(color=grid, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.tick_params(length=0, labelsize=8, labelcolor=muted)
        for spine in ax.spines.values():
            spine.set_visible(False)
    figure.supxlabel("Mean rank on the existing tasks (1 = best)", fontsize=9, color=muted)
    figure.supylabel("Rank on the new task (1 = best)", fontsize=9, color=muted)
    title = f"Model families ranked by {_LABELS[metric]}"
    if report.synthetic:
        title = f"SYNTHETIC DATA, not results. {title}"
    figure.suptitle(title, fontsize=11, color=ink)
    figure.savefig(path, dpi=200, facecolor="white")
    return len(panels)
