# Author: Valmik Nahata
# Description: Main table and figure of research question RQ5, reported vs.
#     reproduced vs. baseline for every paper port (BTY-105).
"""Compares PyHealth's paper ports with their papers and with simple baselines.

:func:`load_port_results` reads the ``result.json`` files saved for RQ5 and returns
one row per port and metric. :func:`format_port_report` writes the main table and
:func:`plot_port_report` draws the main figure.

Three layouts are read: the paired report of ``pyhealth.reproductions``, which has a
``summary`` per metric, the single-metric report of the ECG ports, which has
``bootstrap_95``, and the report of the sleep ports, which has ``metrics``. No
patient-level value is read or written.
"""

import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

# Metrics where more is better and the scale is a fraction. Others get no verdict
# unless their report states a direction.
_HIGHER = (
    "accuracy", "balanced_accuracy", "cohen_kappa", "f1", "jaccard",
    "pr_auc", "precision", "recall", "roc_auc",
)  # fmt: skip
_COLORS = {"worse": "#D55E00", "better": "#009E73"}


def _direction(metric: str) -> str:
    matches = any(metric == name or metric.startswith(f"{name}_") for name in _HIGHER)
    return "higher" if matches else "unspecified"


def _verdict(interval: Sequence[float] | None, direction: str) -> str | None:
    """Side of zero that a gap's interval lies on, as better, worse or unclear."""
    if interval is None or direction not in ("higher", "lower"):
        return None
    low, high = interval
    if low <= 0 <= high:
        return "unclear"
    return "better" if (low > 0) == (direction == "higher") else "worse"


def _interval(values: Any, where: str) -> list[float] | None:
    if values is None:
        return None
    low, high = values
    if not (math.isfinite(low) and math.isfinite(high) and low <= high):
        raise ValueError(f"{where}: invalid interval {values}")
    return [float(low), float(high)]


def _paired_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows of a ``pyhealth.reproductions`` report. A withheld gap stays None."""
    return [
        {
            "metric": metric,
            "reported": row["reported"],
            "reproduced": row["reproduction"],
            "baseline": row["baseline"],
            "gap_to_paper": row["port_minus_paper"],
            "gap_to_baseline": row["port_minus_baseline"],
            "direction": row["direction"],
            "seeds": len(report["scores"]["reproduction"]),
            "deviations": list(report["deviations"]),
        }
        for metric, row in report["summary"].items()
    ]


def _single_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The row of a report that holds one metric and its bootstrap intervals."""
    intervals = report.get("bootstrap_95") or {}
    return [
        {
            "metric": report["metric"],
            "reported": report["reported"],
            "reproduced": report["reproduction"]["mean"],
            "baseline": report["baseline"]["mean"],
            "gap_to_paper": report["gap_to_reported"],
            "gap_to_baseline": report["gap_to_baseline"],
            "gap_to_paper_ci": intervals.get("reproduction_minus_reported"),
            "gap_to_baseline_ci": intervals.get("reproduction_minus_baseline"),
            "direction": _direction(report["metric"]),
            "seeds": len(report["reproduction"]["per_seed"]),
            "deviations": list(report["controls"].get("deviations") or []),
        }
    ]


def _sleep_rows(report: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Rows of a report with an entry and its intervals under ``metrics``."""
    return [
        {
            "metric": metric,
            "reported": row["reported"],
            "reproduced": row["port"]["mean"],
            "baseline": row["gru"]["mean"],
            "gap_to_paper": row["gap_to_reported"]["value"],
            "gap_to_baseline": row["gap_to_gru"]["value"],
            "gap_to_paper_ci": row["gap_to_reported"]["ci_95"],
            "gap_to_baseline_ci": row["gap_to_gru"]["ci_95"],
            "direction": _direction(metric),
            "seeds": len(row["port"]["per_seed"]),
            "deviations": list(report["controls"].get("deviations") or []),
        }
        for metric, row in report["metrics"].items()
    ]


def _domain(folder: str, domains: Mapping[str, Sequence[str]]) -> str:
    """The domain with the longest prefix of ``<dataset>/<task>/<port>``."""
    matches = [
        (len(prefix), name)
        for name, prefixes in domains.items()
        for prefix in prefixes
        if folder == prefix or folder.startswith(prefix.rstrip("/") + "/")
    ]
    return max(matches)[1] if matches else "Other"


def load_port_results(
    root: str | Path, domains: Mapping[str, Sequence[str]] | None = None
) -> list[dict[str, Any]]:
    """Reads every ``<dataset>/<task>/<port>/result.json`` below ``root``.

    Args:
        root: Results folder, e.g. ``leaderboard/research/rq5``.
        domains: Domain name to the folder prefixes it covers, below ``root``. The
            longest matching prefix wins, and a port without a match is "Other".

    Returns:
        One row per port and metric, by domain and then folder. ``vs_paper`` and
        ``vs_baseline`` are "better", "worse" or "unclear" by the 95% interval of
        the gap, or None without an interval or a known direction.

    Raises:
        ValueError: If a file has none of these layouts, or a value is not finite.

    Examples:
        >>> from pyhealth.benchmarks import load_port_results
        >>> load_port_results("no/results/yet")
        []
    """
    domains = domains or {}
    rows = []
    for path in sorted(Path(root).glob("*/*/*/result.json")):
        folder = path.parent.relative_to(root).as_posix()
        report = json.loads(path.read_text(encoding="utf-8"))
        if "summary" in report:
            found = _paired_rows(report)
        elif "gap_to_reported" in report:
            found = _single_rows(report)
        elif "paper" in report and "metrics" in report:
            found = _sleep_rows(report)
        else:
            raise ValueError(f"{path}: not an RQ5 result")
        dataset, task, port = folder.split("/")
        for row in found:
            for key in ("reported", "reproduced", "baseline"):
                if not math.isfinite(row[key]):
                    raise ValueError(f"{path}: {key} is not finite")
            for gap in ("paper", "baseline"):
                key = f"gap_to_{gap}_ci"
                row[key] = _interval(row.get(key), str(path))
                row[f"vs_{gap}"] = _verdict(row[key], row["direction"])
            rows.append(
                {
                    "domain": _domain(folder, domains),
                    "dataset": dataset,
                    "task": task,
                    "port": port.rsplit(".", 1)[-1],
                    "citation": report["paper"]["citation"],
                    **row,
                }
            )
    order = [*domains, "Other"]
    return sorted(rows, key=lambda row: order.index(row["domain"]))


def _gap(row: Mapping[str, Any], name: str) -> str:
    value, interval = row[f"gap_to_{name}"], row[f"gap_to_{name}_ci"]
    if value is None:
        return "withheld"
    text = f"{value:+.4f}"
    if interval:
        text += f" [{interval[0]:+.4f}, {interval[1]:+.4f}]"
    return text


def format_port_report(rows: Sequence[Mapping[str, Any]]) -> str:
    """The main table in Markdown, then each port's documented deviations.

    Args:
        rows: Rows from :func:`load_port_results`.

    Returns:
        One table per domain, how many gaps have an interval on each side of zero,
        and the deviations.

    Examples:
        >>> from pyhealth.benchmarks import format_port_report
        >>> format_port_report([])
        'No results.\\n'
    """
    if not rows:
        return "No results.\n"
    header = ["Port", "Dataset", "Task", "Metric", "Seeds", "Reported", "Reproduced",
              "Baseline", "Reproduced - reported", "Reproduced - baseline"]  # fmt: skip
    lines = []
    for domain in dict.fromkeys(row["domain"] for row in rows):
        lines += [f"## {domain}", "", "| " + " | ".join(header) + " |"]
        lines.append("|" + " --- |" * len(header))
        for row in rows:
            if row["domain"] != domain:
                continue
            values = [f"{row[k]:.3f}" for k in ("reported", "reproduced", "baseline")]
            cells = [row["port"], row["dataset"], row["task"], row["metric"],
                     str(row["seeds"]), *values, _gap(row, "paper"),
                     _gap(row, "baseline")]  # fmt: skip
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
    for name, label in (("paper", "the reported value"), ("baseline", "the baseline")):
        sides = [row[f"vs_{name}"] for row in rows]
        counts = ", ".join(
            f"{sides.count(side)} {side}" for side in ("better", "worse", "unclear")
        )
        lines.append(
            f"Against {label}: {counts}, {sides.count(None)} without a verdict."
        )
    lines += [
        "",
        "Brackets are 95% intervals. A gap is unclear if its interval holds 0.",
    ]
    notes = {
        (row["port"], row["dataset"], row["task"]): row["deviations"]
        for row in rows
        if row["deviations"]
    }
    if notes:
        lines += ["", "## Deviations from the papers", ""]
        for key, deviations in notes.items():
            lines.append(f"- {', '.join(key)}")
            lines += [f"  - {text}" for text in deviations]
    return "\n".join(lines) + "\n"


def plot_port_report(rows: Sequence[Mapping[str, Any]], path: str | Path) -> int:
    """Draws reproduced minus reported for each port, with 95% intervals.

    Only metrics where more is better are drawn, since they share a 0 to 1 scale.
    Withheld gaps are left out too. Both stay in the table.

    Args:
        rows: Rows from :func:`load_port_results`.
        path: Image file to write.

    Returns:
        The number of rows drawn. No file is written if it is 0.

    Examples:
        >>> from pyhealth.benchmarks import plot_port_report
        >>> plot_port_report([], "rq5_report.png")
        0
    """
    shown = [
        row
        for row in rows
        if row["gap_to_paper"] is not None and _direction(row["metric"]) == "higher"
    ]
    if not shown:
        return 0
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure

    figure = Figure(figsize=(7.5, 1.3 + 0.36 * len(shown)), layout="constrained")
    FigureCanvasAgg(figure)
    axes = figure.add_subplot()
    axes.axvline(0, color="0.6", linewidth=1)
    labels = []
    for y, row in enumerate(shown):
        gap, interval = row["gap_to_paper"], row["gap_to_paper_ci"]
        color = _COLORS.get(row["vs_paper"], "0.35")
        if interval:
            axes.plot(interval, [y, y], color=color, linewidth=2)
        # A hollow marker has no interval yet.
        axes.plot(gap, y, "o", color=color, markerfacecolor=color if interval else "w")
        labels.append(
            f"{row['port']}, {row['dataset']} {row['task']} ({row['metric']})"
        )
        if y and row["domain"] != shown[y - 1]["domain"]:
            axes.axhline(y - 0.5, color="0.85", linewidth=0.8)
    axes.set_yticks(range(len(shown)), labels)
    axes.set_ylim(len(shown) - 0.5, -0.5)
    axes.locator_params(axis="x", nbins=4)
    axes.set_xlabel("Reproduced minus reported")
    axes.spines[["top", "right"]].set_visible(False)
    figure.savefig(path, dpi=200)
    return len(shown)
