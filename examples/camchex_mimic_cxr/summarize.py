"""Combine the per-seed JSON files of run_all.sh into result tables.

Each JSON holds one run of ``mimic4_cxr_study_classification_camchex``.
Runs are grouped by their settings (everything except the seed and device),
and each table cell is the mean and sample standard deviation over seeds.

    python examples/camchex_mimic_cxr/summarize.py camchex_results/*.json
    python examples/camchex_mimic_cxr/summarize.py camchex_results/*.json \\
        --write examples/camchex_mimic_cxr/RESULTS.md

``--write`` replaces the text between the ``results:start`` and
``results:end`` markers of that file; with ``--section iu`` it uses the
``results:iu:start`` and ``results:iu:end`` markers instead, so the public
Indiana University results get their own section:

    python examples/camchex_mimic_cxr/summarize.py iu_results/*.json \\
        --write examples/camchex_mimic_cxr/RESULTS.md --section iu

Synthetic runs are refused unless ``--allow-synthetic`` is given, so
smoke-test numbers cannot end up in the results by mistake. Every table names
the dataset its runs used.
"""

import argparse
import json
import statistics
from pathlib import Path

START = "<!-- results:start -->"
END = "<!-- results:end -->"
DEFAULT_DATASET = "mimic-cxr-jpg"  # run files written before the field existed
IGNORED_SETTINGS = {"seed", "device"}
COLUMNS = [
    ("all", "map", "mAP (all views)"),
    ("all", "auroc", "AUROC (all views)"),
    ("frontal", "map", "mAP (frontal only)"),
    ("frontal", "auroc", "AUROC (frontal only)"),
    ("frontal_minus_all", "map", "Δ mAP"),
    ("frontal_minus_all", "auroc", "Δ AUROC"),
]


def load_runs(paths: list[Path], allow_synthetic: bool) -> list[dict]:
    """Reads the run files and checks they are real, complete runs."""
    runs = []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            run = json.load(handle)
        for key in ("settings", "counts", "results"):
            if key not in run:
                raise ValueError(f"{path} has no '{key}'; is it a run file?")
        if run["settings"]["synthetic"] and not allow_synthetic:
            raise ValueError(
                f"{path} is a synthetic smoke test. Its scores are not results."
            )
        run["settings"].setdefault("dataset", DEFAULT_DATASET)
        run["path"] = str(path)
        runs.append(run)
    if not runs:
        raise ValueError("No run files given.")
    return runs


def group_runs(runs: list[dict]) -> dict[str, list[dict]]:
    """Groups runs whose settings match apart from seed and device."""
    groups: dict[str, list[dict]] = {}
    for run in runs:
        settings = {
            k: v for k, v in run["settings"].items() if k not in IGNORED_SETTINGS
        }
        groups.setdefault(json.dumps(settings, sort_keys=True), []).append(run)
    return groups


def cell(values: list[float | None]) -> str:
    """Formats mean ± sample SD, or the single value, or N/A."""
    values = [v for v in values if v is not None]
    if not values:
        return "N/A"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def describe(settings: dict, models: list[str]) -> str:
    """One-line description of a group's settings."""
    labels = "U-Ones" if settings["uncertain_as_positive"] else "U-Zeros"
    pretrained = "ImageNet" if settings["pretrained"] else "random init"
    text = (
        f"{settings['dataset']}; "
        f"{labels} labels; {settings['backbone']} ({pretrained}); "
        f"{settings['image_size']}px; {settings['epochs']} epochs; "
        f"batch {settings['batch_size']}; lr {settings['lr']}; "
        f"max {settings['max_images']} images"
    )
    if "multi_view_dropout" in models:
        text += f"; view dropout {settings['view_dropout']} (dropout model only)"
    return text


def group_table(runs: list[dict]) -> str:
    """Markdown table for one group of seeds."""
    seeds = sorted(run["settings"]["seed"] for run in runs)
    if len(seeds) != len(set(seeds)):
        raise ValueError("The same seed appears twice in one group: " + str(seeds))
    counts = runs[0]["counts"]
    for run in runs[1:]:
        if run["counts"] != counts:
            raise ValueError("Runs with the same settings saw different data.")
    models = []
    for run in runs:
        for row in run["results"]:
            if row["model"] not in models:
                models.append(row["model"])
    lines = [
        f"**{describe(runs[0]['settings'], models)}**",
        "",
        (
            f"Seeds: {', '.join(map(str, seeds))}. Train studies used: "
            f"{counts['train_used']['studies']} "
            f"({counts['train_used']['patients']} patients). Paired test "
            f"studies (frontal + lateral): {counts['test_paired']['studies']} "
            f"({counts['test_paired']['patients']} patients)."
        ),
        "",
        "| Model | " + " | ".join(title for _, _, title in COLUMNS) + " | Labels |",
        "|---" * (len(COLUMNS) + 2) + "|",
    ]
    for model in models:
        rows = [r for run in runs for r in run["results"] if r["model"] == model]
        if len(rows) != len(runs):
            raise ValueError(f"{model} is missing from some seeds of this group.")
        cells = [cell([r[mode][metric] for r in rows]) for mode, metric, _ in COLUMNS]
        labels = {f"{r['eligible_labels']}/{r['total_labels']}" for r in rows}
        lines.append(f"| {model} | " + " | ".join(cells) + f" | {', '.join(labels)} |")
    return "\n".join(lines)


def summarize(runs: list[dict]) -> str:
    """Markdown for all groups, main U-Zeros comparison first."""
    groups = list(group_runs(runs).values())
    groups.sort(
        key=lambda g: (
            g[0]["settings"]["dataset"] != DEFAULT_DATASET,
            g[0]["settings"]["dataset"],
            g[0]["settings"]["uncertain_as_positive"],
            -len(g),
        )
    )
    note = (
        "Mean ± sample SD over seeds. Scores are macro averages over the labels "
        "with both classes in the paired test set. Δ is frontal-only minus all "
        "views on the same studies."
    )
    return note + "\n\n" + "\n\n".join(group_table(g) for g in groups)


def markers(section: str | None) -> tuple[str, str]:
    """Start and end markers of a results section; ``None`` is the main one."""
    if section is None:
        return START, END
    return f"<!-- results:{section}:start -->", f"<!-- results:{section}:end -->"


def write_between_markers(path: Path, text: str, section: str | None = None) -> None:
    """Replaces the text between one pair of result markers of ``path``."""
    start, end = markers(section)
    content = path.read_text(encoding="utf-8")
    if content.count(start) != 1 or content.count(end) != 1:
        raise ValueError(f"{path} needs exactly one {start} and one {end}.")
    head, rest = content.split(start)
    _, tail = rest.split(end)
    path.write_text(f"{head}{start}\n{text}\n{end}{tail}", encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--write", type=Path, help="Markdown file to update.")
    parser.add_argument(
        "--section", help="Marker section to write, e.g. iu. Default: main."
    )
    parser.add_argument("--allow-synthetic", action="store_true")
    args = parser.parse_args(argv)
    text = summarize(load_runs(args.runs, args.allow_synthetic))
    print(text)
    if args.write is not None:
        write_between_markers(args.write, text, args.section)
        print(f"\nUpdated {args.write}")


if __name__ == "__main__":
    main()
