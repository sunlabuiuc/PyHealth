# Zhaojie Chai (ZhaojieC)
"""Run a single aggregate LOS evaluation in the launcher's private process."""

import json
import logging
import os
import tempfile
import warnings
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

SCOPES = {
    "demo": (
        "Public MIMIC-IV Demo 2.2 and eICU-CRD Demo 2.0.1 only",
        "Patient-level 80/10/10 on the source, full other demo as target",
    ),
    "full": (
        "Full MIMIC-IV and eICU-CRD inputs supplied by the launcher",
        "Patient-level 80/10/10 on the source, all eligible target stays",
    ),
}


def destinations(out, mimic, eicu):
    """Validate fresh local files before opening either dataset."""
    extra = Path(os.environ["RQ3_INTERVALS"])
    assert extra.is_absolute() and extra.suffix == ".json"
    assert ".." not in extra.parts
    paths = []
    roots = (mimic.resolve(), eicu.resolve(), Path(__file__).resolve().parent)
    for path in (out, extra):
        parent = path.parent.resolve(strict=True)
        assert parent.is_dir() and path.name not in ("", ".", "..")
        new = parent / path.name
        assert not new.is_symlink() and not new.exists()
        assert not any(new.is_relative_to(root) for root in roots)
        paths.append(new)
    assert paths[0] != paths[1]
    return paths


def publish(paths, reports):
    """Stage both serialized payloads first. The point file is written last."""

    def exclusive(path, flags):
        return os.open(path, flags | os.O_NOFOLLOW, 0o600)

    payloads = [
        json.dumps(x, allow_nan=False, sort_keys=True, indent=2) + "\n" for x in reports
    ]
    created = []
    try:
        for path, payload in reversed(list(zip(paths, payloads, strict=True))):
            with open(path, "x", encoding="utf-8", opener=exclusive) as stream:
                created.append((path, os.fstat(stream.fileno())))
                stream.write(payload)
    except BaseException:
        for path, original in reversed(created):
            try:
                if os.path.samestat(path.lstat(), original):
                    path.unlink()
            except OSError:
                pass
        raise


def main():
    if not __debug__:
        raise RuntimeError("Assertions are required")
    mode = os.environ["RQ3_MODE"]
    scope, split = SCOPES[mode]
    mimic = Path(os.environ["RQ3_MIMIC"])
    eicu = Path(os.environ["RQ3_EICU"])
    out = Path(os.environ["RQ3_OUT"])
    assert mimic.is_absolute() and eicu.is_absolute() and mimic != eicu
    assert not out.exists() and not out.is_symlink()
    paths = destinations(out, mimic, eicu) if "RQ3_INTERVALS" in os.environ else None

    # Import libraries only after directing caches to the task's private scratch.
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as scratch:
        for key in (
            "HOME",
            "XDG_CACHE_HOME",
            "XDG_DATA_HOME",
            "XDG_CONFIG_HOME",
            "MPLCONFIGDIR",
            "TORCH_HOME",
            "HF_HOME",
            "NUMBA_CACHE_DIR",
            "POLARS_TEMP_DIR",
        ):
            os.environ[key] = scratch
        os.environ["POLARS_MAX_THREADS"] = "1"
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        logging.disable(logging.CRITICAL)
        warnings.filterwarnings("ignore")
        with (
            open(os.devnull, "w") as sink,
            redirect_stdout(sink),
            redirect_stderr(sink),
        ):
            import los_pipeline
            import numpy
            import polars
            import pyhealth
            import torch

            assert Path(los_pipeline.__file__).resolve() == Path(
                __file__
            ).resolve().with_name("los_pipeline.py")
            assert pyhealth.__version__ == "2.2.0" and polars.thread_pool_size() == 1
            torch.set_num_threads(1)
            if torch.get_num_interop_threads() != 1:
                torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            cache = Path(scratch) / "cache"
            if paths is None:
                result = los_pipeline.run(mimic, eicu, cache)
            else:
                import los_intervals

                assert Path(los_intervals.__file__).resolve() == Path(
                    __file__
                ).resolve().with_name("los_intervals.py")
                collector = los_intervals.Intervals()
                result = los_pipeline.run(mimic, eicu, cache, intervals=collector)
            assert not torch.cuda.is_initialized()
            result["scope"], result["split"] = scope, split
            result["provenance"] = {
                "mode": mode,
                "versions": {
                    "numpy": numpy.__version__,
                    "polars": polars.__version__,
                    "pyhealth": pyhealth.__version__,
                    "torch": torch.__version__,
                },
            }
            if paths is not None:
                intervals = collector.finish(result, mode)
    if paths is not None:
        assert not Path(scratch).exists()
        intervals["audit"]["temporary_cache_removed"] = True
        publish(paths, (result, intervals))
        return
    payload = json.dumps(result, allow_nan=False, sort_keys=True, indent=2)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")


if __name__ == "__main__":
    try:
        main()
    except Exception:  # noqa: BLE001 - never expose input values or paths from a loader
        raise SystemExit(1) from None
