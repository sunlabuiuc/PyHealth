"""Run only synthetic CLI integration cases from a verified package copy."""

import argparse
import hashlib
import json
import os
import resource
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
MANIFEST = "39b5e6c8d24aa7ad79b9d355e23b8c29b1d3f4dc38b16f38f7b07451f9ccf1e5"
TASKS = ("mortality", "kidney", "los", "aki", "sepsis")
HELPERS = (
    "run.py",
    "intervals.py",
    "paired.py",
    "matrix.py",
    "core.json",
    "transfer.sha256",
    "mortality/rq3_intervals.py",
    "kidney/rq3_intervals.py",
    "los/cluster_los.py",
    "los/los_intervals.py",
    "sepsis/sepsis_intervals.py",
    "aki/cluster_aki.py",
)
ADDITIONS = {"synthetic/" + n for n in ("integration.py", "fixture.py", "README.md")}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pinned(path, value):
    if not path.is_file() or path.is_symlink() or digest(path) != value:
        raise ValueError("Missing or mismatched file")


def manifest(path, count):
    if path.is_symlink():
        raise ValueError("Invalid manifest")
    pairs = [line.split("  ", 1) for line in path.read_text().splitlines()]
    pins = {name: value for value, name in pairs}
    if len(pairs) != count or len(pins) != count:
        raise ValueError("Incomplete manifest")
    return pins


def checked(root, name, value):
    path = root / name
    if not path.is_relative_to(root) or path.resolve(strict=True) != path:
        raise ValueError("Unexpected file location")
    pinned(path, value)
    return path


def verify(source):
    pinned(BASE / "SHA256SUMS", MANIFEST)
    pack = manifest(BASE / "SHA256SUMS", 37)
    tests = manifest(BASE / "SYNTHETIC.sha256", 3)
    if set(tests) != ADDITIONS:
        raise ValueError("Unexpected test files")
    for name, value in (pack | tests).items():
        checked(BASE, name, value)
    transfer = manifest(BASE / "transfer.sha256", 13)
    core = json.loads((BASE / "core.json").read_bytes())
    assert len(core) == 3 and not core.keys() & transfer.keys()
    for name, value in (transfer | core).items():
        checked(source, name, value)
    return pack | tests, transfer | core


def copy_checked(root, dest, name, value):
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        stream.write(checked(root, name, value).read_bytes())
    pinned(dest, value)


def prepare(root, source, package, pins):
    """Assemble a disposable runner without any of the five real entry points."""
    pack, tree = root / "runner", root / "core"
    for name in HELPERS:
        copy_checked(BASE, pack / name, name, package[name])
    for name, value in pins.items():
        copy_checked(source, tree / name, name, value)
    for folder in ("pyhealth", "pyhealth/benchmarks"):
        (tree / folder / "__init__.py").touch(exist_ok=False)
    fixture = "synthetic/fixture.py"
    for task in TASKS:
        copy_checked(BASE, pack / task / "entry.py", fixture, package[fixture])
    (root / "synthetic-only").touch(exist_ok=False)
    # Keep the complete layout and run all input checks on dummy bytes.
    names = json.loads((BASE / "demo.json").read_bytes())
    assert len(names) == 24
    placeholders = {}
    for name in names:
        path = root / name
        assert path.resolve() == path and path.is_relative_to(root)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as stream:
            stream.write(b"synthetic placeholder: " + name.encode())
        placeholders[name] = digest(path)
    (pack / "demo.json").write_text(json.dumps(placeholders))
    return pack, tree


def invocation(root, pack, tree, out, *switches):
    env = {
        k: os.environ[k]
        for k in ("PATH", "LD_LIBRARY_PATH", "LIBRARY_PATH")
        if k in os.environ
    }
    env.update(
        LANG="C.UTF-8",
        HOME=str(root),
        TMPDIR=str(root),
        CUDA_VISIBLE_DEVICES="",
        RQ3_INTERVALS=str(root / "untrusted"),
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-IBS",
            str(pack / "run.py"),
            "--tree",
            str(tree),
            "--mimic",
            str(root / "mimic-iv-demo"),
            "--eicu",
            str(root / "eicu-crd-demo"),
            "--out",
            str(out),
            *switches,
        ],
        env=env,
        cwd=root,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        check=False,
    )
    text = completed.stdout + completed.stderr
    assert b"PRIVATE-CANARY" not in text and str(root).encode() not in text
    assert not (root / "untrusted").exists() and not list(root.glob(".rq3-*"))
    return completed


def preflight(root, pack, tree):
    """Test the unmodified launcher's checks with damaged temporary copies."""
    out = root / "preflight"
    transfer = next(iter(manifest(pack / "transfer.sha256", 13)))
    core = next(iter(json.loads((pack / "core.json").read_bytes())))
    dummy = next(iter(json.loads((pack / "demo.json").read_bytes())))
    for path, missing in (
        (tree / transfer, True),
        (tree / core, False),
        (root / dummy, True),
        (root / dummy, False),
    ):
        saved = path.read_bytes()
        if missing:
            path.unlink()
        else:
            path.write_bytes(saved + b"\n")
        try:
            result = invocation(root, pack, tree, out, "--preflight")
            assert result.returncode == 1 and not out.exists()
            assert b"Input preflight passed" not in result.stdout
            assert b"Stopped safely." in result.stderr
        finally:
            path.write_bytes(saved)
    clean = invocation(root, pack, tree, out, "--preflight")
    assert clean.returncode == 0 and b"Input preflight passed" in clean.stdout
    assert not out.exists() and not (root / "log").exists()
    print(
        "PASS missing or altered source and placeholder files rejected before workers"
    )


def check_intervals(files, audit):
    manifest_ = audit.pop("intervals")
    assert set(manifest_) == set(TASKS)
    counts = Counter()
    for task in TASKS:
        data = files.pop(Path("intervals") / (task + ".json"))
        assert hashlib.sha256(data).hexdigest() == manifest_[task]
        values = json.loads(data)
        assert values["task"] == task and values["mode"] == "demo"
        assert values["minimum_valid"] == 1900 and values["bootstrap_seed"] == 915
        assert values["replicates"] == 2000
        for item in values["rows"]:
            n = item["valid"]
            counts[n] += 1
            for k in ("source", "target", "degradation"):
                assert (item[k]["ci95"] is not None) == (n >= 1900)
                assert (item[k]["mean"] is None) == (n == 0)
    assert counts == {0: 2, 1899: 9, 1900: 9, 2000: 12}


def successful(out, log, enabled):
    assert {p.name for p in log.iterdir()} == set(TASKS) | {
        t + ".points" for t in TASKS
    }
    files = {}
    for path in out.rglob("*"):
        assert not path.is_symlink()
        if path.is_file():
            stat = path.stat()
            assert stat.st_nlink == 1 and not stat.st_mode & 0o077
            contents = path.read_bytes()
            assert b"PRIVATE-CANARY" not in contents
            assert str(out.parent).encode() not in contents
            files[path.relative_to(out)] = contents
    audit = json.loads(files.pop(Path("audit.json")))
    assert audit["paired"] == 94 and audit["planned"] == 96
    assert len(audit["rows"]) == 60 and ("intervals" in audit) == enabled
    if enabled:
        check_intervals(files, audit)
    assert len(files) == 10 and all(p.name == "result.json" for p in files)
    return files, audit, [(log / (task + ".points")).read_bytes() for task in TASKS]


def cases(root, pack, tree):
    sys.path.insert(0, str(pack))
    import run

    assert Path(run.__file__).resolve() == pack / "run.py"
    run.check_source(tree)
    # Trigger a real rename failure after the exclusive reservation.
    reserved = root / "reservation"
    try:
        run.publish(root / "absent-directory", reserved)
    except FileNotFoundError:
        assert not reserved.exists()
    else:
        raise AssertionError
    existing = root / "occupied"
    existing.touch()
    point = root / "points.json"
    for side in (Path("relative"), point, root / "alias" / ".." / point.name, existing):
        try:
            run.destinations(root, point, side)
        except AssertionError:
            continue
        raise AssertionError
    print("PASS path guards and failed directory publication rollback")

    def launch(case, success=True):
        out = root / case
        log = root / "log"
        log.mkdir()
        (root / "case").write_text(case)
        flags = [] if case == "point" else ["--intervals"]
        proc = invocation(root, pack, tree, out, *flags)
        assert b"Input preflight passed" in proc.stdout
        if success:
            assert proc.returncode == 0, case
            result = successful(out, log, bool(flags))
        else:
            assert proc.returncode == 1 and b"Stopped safely." in proc.stderr, case
            assert not out.exists() and not out.is_symlink(), case
            assert (log / "mortality").exists()
            if case == "partial":
                assert not (log / "mortality.points").exists()
            if case == "last":
                assert all((log / (t + ".points")).is_file() for t in TASKS)
            result = None
        log.rename(root / ("logs-" + case))
        return result

    baseline = launch("point")
    assert baseline == launch("dual") == launch("alternate")
    assert digest(root / "dual/intervals/kidney.json") != digest(
        root / "alternate/intervals/kidney.json"
    )
    print("PASS 5 task point files and 10 native files identical across modes")
    print("PASS 60 split rows, 94/96 synthetic pairs, 32 summaries and 5 digests")
    print("PASS valid counts 0/1899/1900/2000, interval-only perturbation")
    negative = (
        "raise",
        "preload",
        "stale",
        "omit",
        "drift",
        "sign",
        "gate",
        "count",
        "reason",
        "serialize",
        "link",
        "duplicate",
        "missing",
        "partial",
        "swap",
        "threshold",
        "badmode",
        "last",
    )
    for name in negative:
        launch(name, False)
    print("PASS 18 rejected cases including partial and final-task failures, no output")
    out = root / "point"
    previous = {f: digest(f) for f in out.rglob("*") if f.is_file()}
    proc = invocation(root, pack, tree, out, "--intervals")
    assert proc.returncode == 1 and b"Input preflight passed" not in proc.stdout
    assert previous == {f: digest(f) for f in out.rglob("*") if f.is_file()}
    print("PASS existing result set preserved")


def main():
    if not (
        __debug__
        and sys.flags.isolated
        and sys.flags.no_site
        and sys.dont_write_bytecode
        and sys.version_info[:2] == (3, 12)
    ):
        raise SystemExit("Use Python 3.12 with -IBS and assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tree", type=Path, required=True, help="Fixed PyHealth checkout"
    )
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    os.umask(0o077)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    try:
        source = args.tree.resolve(strict=True)
        package, pins = verify(source)
    except (ValueError, OSError, AssertionError, RuntimeError):
        raise SystemExit(
            "Rejected missing or mismatched package, test or source file"
        ) from None
    print(
        "PASS verified 38 base files, 3 test files and 16 fixed source files",
        flush=True,
    )
    with tempfile.TemporaryDirectory(prefix="rq3-synthetic-") as path:
        root = Path(path).resolve()
        pack, tree = prepare(root, source, package, pins)
        preflight(root, pack, tree)
        cases(root, pack, tree)
    assert not root.exists()
    verify(source)
    print("PASS private scratch removed and original digests unchanged")


if __name__ == "__main__":
    main()
