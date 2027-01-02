"""Native RQ3 AKI transfer for a fresh, offline Python process."""

import json
import logging
import os
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def evaluate(with_intervals):
    mode = os.environ["RQ3_MODE"]
    if mode not in ("demo", "full") or not __debug__:
        raise ValueError
    mimic, eicu, tmp = (
        Path(os.environ[k]) for k in ("RQ3_MIMIC", "RQ3_EICU", "TMPDIR")
    )
    if not all(p.is_absolute() for p in (mimic, eicu, tmp)):
        raise ValueError
    # PyHealth creates a cache under HOME on import.
    for key in (
        "HOME",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "XDG_DATA_HOME",
        "MPLCONFIGDIR",
        "TORCH_HOME",
        "NUMBA_CACHE_DIR",
        "POLARS_TEMP_DIR",
    ):
        os.environ[key] = str(tmp)
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    import numpy
    import polars
    import pyhealth
    import sklearn
    import torch

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    assert polars.thread_pool_size() == 1
    import aki_cohorts
    import aki_scoring

    m = aki_cohorts.mimic(mimic, tmp / "aki-cache")
    e = aki_cohorts.eicu(eicu)
    intervals = None
    if with_intervals:
        from aki_intervals import Intervals

        intervals = Intervals(m, e)
    result = aki_scoring.run(m, e, intervals)
    extra = intervals.finish(mode, result["rows"]) if intervals is not None else None
    assert not torch.cuda.is_initialized()
    result["mode"] = mode
    result["protocol"] = mode + " | " + result["protocol"]
    result["verification"] = {
        "python": sys.version.split()[0],
        "cpu_threads": torch.get_num_threads(),
        **{
            mod.__name__: mod.__version__
            for mod in (torch, pyhealth, polars, numpy, sklearn)
        },
    }
    return [
        json.dumps(obj, allow_nan=False, indent=2) + "\n"
        for obj in (result, extra)
        if obj is not None
    ]


def destinations():
    keys = ["RQ3_OUT"]
    if "RQ3_INTERVALS" in os.environ:
        keys.append("RQ3_INTERVALS")
    paths = [Path(os.environ[k]) for k in keys]
    roots = [Path(os.environ[k]).resolve() for k in ("RQ3_MIMIC", "RQ3_EICU")]
    roots.append(Path(__file__).resolve().parent)
    for p in paths:
        if (
            not p.is_absolute()
            or p.resolve() != p
            or not p.parent.is_dir()
            or p.is_symlink()
            or p.exists()
            or any(p.is_relative_to(root) for root in roots)
        ):
            raise ValueError
    if len(set(paths)) != len(paths):
        raise ValueError
    return paths


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    created = []
    try:
        paths = destinations()
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            payloads = evaluate(len(paths) == 2)
        # Publish the point file last. The parent checks successful worker exit.
        for path, payload in reversed(list(zip(paths, payloads, strict=True))):
            with path.open("x", encoding="utf-8") as stream:
                created.append(path)
                stream.write(payload)
    except BaseException:  # noqa: BLE001 - redact all worker failures
        from contextlib import suppress

        for path in created:
            with suppress(OSError):
                path.unlink()
        raise SystemExit(1) from None
