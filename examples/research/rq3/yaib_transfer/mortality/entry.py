"""Offline aggregate evaluation in a fresh launcher process."""

import json
import logging
import os
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path


def main():
    mode = os.environ["RQ3_MODE"]
    mimic, eicu, tmp, out = (
        Path(os.environ[key]) for key in ("RQ3_MIMIC", "RQ3_EICU", "TMPDIR", "RQ3_OUT")
    )
    if not __debug__ or mode not in ("demo", "full"):
        raise ValueError
    if not all(p.is_absolute() for p in (mimic, eicu, tmp, out)) or out.exists():
        raise ValueError
    interval = (
        Path(os.environ["RQ3_INTERVALS"]) if "RQ3_INTERVALS" in os.environ else None
    )
    observer = None
    if interval is not None:
        if not interval.is_absolute() or interval.resolve() == out.resolve():
            raise ValueError
        for dest in (out, interval):
            if (
                dest.exists()
                or dest.is_symlink()
                or not dest.parent.is_dir()
                or any(
                    dest.resolve().is_relative_to(root.resolve())
                    for root in (mimic, eicu)
                )
            ):
                raise ValueError
        from rq3_intervals import Collector

        observer = Collector()
    import pyhealth
    from mortality_eval import run

    result = run(mimic, eicu, tmp / "db", mode, observe=observer)
    result["pyhealth"] = pyhealth.__version__
    payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if interval is not None:
        extra = (
            json.dumps(observer.finish(result, mode), indent=2, allow_nan=False) + "\n"
        )
        with interval.open("x", encoding="utf-8") as stream:
            stream.write(extra)
    with out.open("x", encoding="utf-8") as stream:
        stream.write(payload)


if __name__ == "__main__":
    logging.disable(logging.CRITICAL)
    with open(os.devnull, "w") as sink, redirect_stdout(sink), redirect_stderr(sink):
        try:
            main()
        except Exception:  # noqa: BLE001 - protect input details on failure
            raise SystemExit(1) from None
