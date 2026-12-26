"""Run the paired retrospective sepsis benchmark under the offline RQ3 launcher."""

import contextlib
import json
import logging
import os
import runpy
import warnings
from pathlib import Path


def output_paths():
    paths = [Path(os.environ["RQ3_OUT"])]
    if "RQ3_INTERVALS" in os.environ:
        paths.append(Path(os.environ["RQ3_INTERVALS"]))
    protected = [Path(__file__).resolve().parent]
    for k in ("RQ3_MIMIC", "RQ3_EICU"):
        root = Path(os.environ[k])
        if not root.is_absolute():
            raise ValueError
        protected.extend([root, root.resolve()])
    for p in paths:
        if (
            not p.is_absolute()
            or not p.parent.is_dir()
            or p.resolve() != p
            or os.path.lexists(p)
            or any(p.is_relative_to(d) for d in protected)
        ):
            raise ValueError
    if len(set(paths)) != len(paths):
        raise ValueError
    return paths


def publish(paths, results):
    # The launcher controls private staging. Never replace an existing file.
    payloads = [json.dumps(x, indent=2, allow_nan=False) + "\n" for x in results]
    created = []
    try:
        for path, text in zip(paths, payloads, strict=True):
            fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            created.append(path)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(text)
    except BaseException:
        for p in created:
            p.unlink(missing_ok=True)
        raise


def launch():
    if not __debug__:
        raise RuntimeError("Assertions required")
    mode = os.environ["RQ3_MODE"]
    if mode not in ("demo", "full"):
        raise ValueError("Unknown mode")
    paths = output_paths()
    tmp = Path(os.environ["TMPDIR"])
    if not tmp.is_absolute() or not tmp.is_dir():
        raise ValueError("Expected private scratch and a fresh output")
    old = logging.root.manager.disable
    try:
        logging.disable(logging.CRITICAL)
        with (
            open(os.devnull, "w") as null,
            contextlib.redirect_stdout(null),
            contextlib.redirect_stderr(null),
            warnings.catch_warnings(),
        ):
            warnings.simplefilter("ignore")
            module = runpy.run_path(
                str(Path(__file__).with_name("sepsis_core.py")),
            )
            collector = None
            if len(paths) == 2:
                helper = runpy.run_path(
                    str(Path(__file__).with_name("sepsis_intervals.py"))
                )
                collector = helper["Collector"]()
            result = module["main"](mode, tmp, collector)
            reports = [result]
            if collector is not None:
                reports.append(collector.finish(result))
        publish(paths, reports)
    finally:
        logging.disable(old)


if __name__ == "__main__":
    try:
        launch()
    except Exception:  # noqa: BLE001 - Do not expose input values in worker errors.
        raise SystemExit(1) from None
