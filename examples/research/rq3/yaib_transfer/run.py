"""Offline runner for local, researcher-supplied datasets. Use Python 3.12 -IBS."""

import argparse
import hashlib
import json
import logging
import os
import resource
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import intervals
import paired as p


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inputs(mimic, eicu, mode, stage):
    """Use private aliases only. No changes to the supplied clinical or demo files."""
    pin = json.loads((HERE / "demo.json").read_text())
    assert len(pin) == 24 and mimic != eicu
    for name, expected in pin.items():
        domain, rel = name.split("/", 1)
        if mode == "full" and rel == "LICENSE.txt":
            continue
        root = mimic if domain == "mimic-iv-demo" else eicu
        path = root / rel
        if domain == "eicu-crd-demo":
            found = [x for x in root.iterdir() if x.name.lower() == rel.lower()]
            assert len(found) == 1, "Missing or ambiguous eICU file"
            path = found[0]
        assert path.is_file() and path.stat().st_size
        if mode == "demo":
            assert sha(path) == expected
        elif rel in ("hosp/patients.csv.gz", "patient.csv.gz"):
            assert sha(path) != expected, "Incorrect data mode"
        dest = stage / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.symlink_to(path.resolve())


def check_source(tree):
    pins = (HERE / "transfer.sha256").read_text().splitlines()
    assert len(pins) == 13
    for line in pins:
        digest, name = line.split()
        assert sha(tree / name) == digest
    for name, digest in json.loads((HERE / "core.json").read_text()).items():
        assert sha(tree / name) == digest


def guard(event, args):
    if event in (
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.bind",
    ):
        raise PermissionError("Offline only")


def worker(task, tree, extra):
    sys.addaudithook(guard)
    worker_dir = HERE / task
    sys.path[:0] = [
        str(worker_dir),
        tree,
        *extra,
        str(Path(sys.prefix) / "lib/python3.12/site-packages"),
    ]
    logging.disable(logging.CRITICAL)
    if task == "_write":
        mode = os.environ["RQ3_MODE"]
        src = Path(os.environ["RQ3_STAGE"])
        data = {
            name: p.m.read_json((src / (name + ".json")).open()) for name in p.m.TASKS
        }
        result = p.write_native(data, src / "verified", mode, p.HEAD)
        assert not result["errors"]
    else:
        assert task in p.m.TASKS
        entry = worker_dir / "entry.py"
        sys.argv = [str(entry)]
        runpy.run_path(str(entry), run_name="__main__")
    import pyhealth

    assert Path(pyhealth.__file__).resolve().is_relative_to(Path(tree) / "pyhealth")


def fresh(stage, path):
    assert path.is_absolute() and path.parent == stage and path.resolve() == path
    assert not path.exists() and not path.is_symlink()


def checked(path):
    assert path.is_file() and not path.is_symlink()
    st = path.stat()
    assert st.st_nlink == 1 and st.st_size < 1048576 and not st.st_mode & 0o077
    with path.open() as stream:
        return p.m.read_json(stream)


def destinations(stage, point, side):
    fresh(stage, point)
    fresh(stage, side)
    assert point != side


def sealed_run(name, stage, tree, extra, mode, enabled=False):
    point = stage / (name + ".json")
    side = stage / (name + ".intervals.json")
    destinations(stage, point, side)
    if name == "_write":
        fresh(stage, stage / "verified")
    else:
        assert name in p.m.TASKS

    with tempfile.TemporaryDirectory(dir=stage) as private:
        env = {"PATH": os.environ.get("PATH", "/bin:/usr/bin"), "LANG": "C.UTF-8"}
        for k in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
            if k in os.environ:
                env[k] = os.environ[k]
        for key in [
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "MPLCONFIGDIR",
            "HF_HOME",
            "TORCH_HOME",
            "NUMBA_CACHE_DIR",
            "POLARS_TEMP_DIR",
        ]:
            env[key] = private
        for key in [
            "OPENBLAS_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "RAYON_NUM_THREADS",
            "BLIS_NUM_THREADS",
            "POLARS_MAX_THREADS",
            "NUMEXPR_NUM_THREADS",
            "HF_HUB_OFFLINE",
            "TRANSFORMERS_OFFLINE",
            "HF_HUB_DISABLE_TELEMETRY",
            "OUTDATED_IGNORE",
            "AWS_EC2_METADATA_DISABLED",
        ]:
            env[key] = "1"
        env.update(
            RQ3_STAGE=str(stage),
            RQ3_MODE=mode,
            RQ3_OUT=str(stage / (name + ".json")),
            RQ3_MIMIC=str(stage / "mimic-iv-demo"),
            RQ3_EICU=str(stage / "eicu-crd-demo"),
            CUDA_VISIBLE_DEVICES="",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
        )
        if enabled and name != "_write":
            env["RQ3_INTERVALS"] = str(side)
        cmd = [
            sys.executable,
            "-IBS",
            str(HERE / "run.py"),
            "_worker",
            name,
            str(tree),
            *extra,
        ]
        proc = subprocess.run(
            cmd,
            check=False,
            cwd=private,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        if proc.returncode:
            raise RuntimeError("Worker failed")
    if name != "_write":
        raw = checked(point)
        rows = list(p.rows_for(name, raw))
        assert len(rows) == 12 and len({p.m.validate_row(r) for r in rows}) == 12
        assert all(r["task"] == name for r in rows)
        files = [point]
        if enabled:
            intervals.validate(name, checked(side), mode, raw)
            files.append(side)
        else:
            fresh(stage, side)
        print(name, "verified 6 paired fits", flush=True)
        return {file: sha(file) for file in files}
    return {}


def publish(root, out):
    # Reserve a new empty directory exclusively. POSIX rename replaces only
    # this reservation, on the same trusted filesystem as the private stage.
    out.mkdir(mode=0o700)
    reservation = out.lstat()
    try:
        assert os.path.samestat(reservation, out.lstat())
        root.rename(out)
    except BaseException:
        if os.path.samestat(reservation, out.lstat()):
            out.rmdir()
        raise


def release(stage, out, mode, enabled=False):
    inputs_ = {k: checked(stage / (k + ".json")) for k in p.m.TASKS}
    report = p.combine(inputs_)
    root = stage / "verified"
    check_results(root, report, mode)
    if enabled:
        folder = root / "intervals"
        folder.mkdir(mode=0o700)
        for task, points in inputs_.items():
            result = intervals.validate(
                task, checked(stage / (task + ".intervals.json")), mode, points
            )
            file = folder / (task + ".json")
            with file.open("x") as stream:
                json.dump(result, stream, allow_nan=False, indent=2)
            assert checked(file) == result
    # No free text or row-level output. Only task, direction, seed and aggregate scores.
    all_rows = []
    for task in p.m.TASKS:
        for row in p.rows_for(task, inputs_[task]):
            all_rows.append(
                {
                    k: row[k]
                    for k in ("task", "source", "target", "seed", "split", "metrics")
                }
            )
    gaps = [
        {
            "pair": item["pair"],
            "metric": item["metric"],
            "undefined_on": [s for s in p.m.SPLITS if item[s]["state"] != "OK"],
        }
        for item in report["gaps"]
    ]
    summary = {
        "mode": mode,
        "commit": p.HEAD,
        "paired": report["auditable_comparisons"],
        "planned": report["expected_comparisons"],
        "gaps": gaps,
        "rows": all_rows,
    }
    if enabled:
        summary["intervals"] = {
            task: sha(root / "intervals" / (task + ".json")) for task in p.m.TASKS
        }
    with (root / "audit.json").open("x") as stream:
        stream.write(json.dumps(summary, allow_nan=False, indent=2) + "\n")
    assert checked(root / "audit.json") == json.loads(json.dumps(summary))
    print("Paired comparisons", summary["paired"], "of", summary["planned"], flush=True)
    publish(root, out)


def check_results(root, report, mode):
    assert not root.is_symlink() and root.is_dir()
    expected = set()
    for src, tgt in (p.m.DOMAINS, p.m.DOMAINS[::-1]):
        for name, model in p.LABELS.items():
            file = (
                root
                / "leaderboard/research/rq3"
                / f"{src}_to_{tgt}_{mode}"
                / name
                / model
                / "result.json"
            )
            expected.add(file)
            assert (
                not file.is_symlink() and file.is_file() and file.stat().st_nlink == 1
            )
            assert file.stat().st_size < 32768
            values = p.m.read_json(file.open())
            fields, support = p.paired_data(report, name, src)
            header = {
                "seeds": list(p.m.SEEDS),
                "paired_seeds": support,
                "mode": mode,
                "commit": p.HEAD,
            }
            assert (
                set(values) == {"version", "metrics", "metadata"}
                and values["version"] == p.HEAD
            )
            assert json.dumps(values["metadata"], sort_keys=True) == json.dumps(
                header, sort_keys=True
            )
            assert set(values["metrics"]) == set(fields) and fields
            for k, v in fields.items():
                actual = values["metrics"][k]
                assert set(actual) == {"mean", "std"}
                for stat in v:
                    assert type(actual[stat]) in (int, float)
                    assert abs(actual[stat] - v[stat]) <= 1.01e-10
    content = list(root.rglob("*"))
    directories = {
        parent for f in expected for parent in f.parents if parent.is_relative_to(root)
    }
    assert all(
        not f.is_symlink() and (f in directories or f in expected) for f in content
    )
    assert len(expected) == 10


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for arg in ("tree", "mimic", "eicu", "out"):
        ap.add_argument("--" + arg, required=True, type=Path)
    ap.add_argument("--site", action="append", default=[], type=Path)
    ap.add_argument("--mode", choices=("demo", "full"), default="demo")
    ap.add_argument("--authorized-local-full", action="store_true")
    ap.add_argument(
        "--intervals",
        action="store_true",
        help="Validate and publish all five conditional interval summaries",
    )
    ap.add_argument("--preflight", action="store_true")
    args = ap.parse_args()
    if (args.mode == "full") != args.authorized_local_full:
        ap.error("Full data require explicit authorization. Do not mix modes.")
    tree, mimic, eicu = [
        path.resolve(strict=True) for path in (args.tree, args.mimic, args.eicu)
    ]
    extra = [str(path.resolve(strict=True)) for path in args.site]
    out = args.out.parent.resolve(strict=True) / args.out.name
    fresh(out.parent, out)
    assert not any(
        out.is_relative_to(path)
        for path in (tree, mimic, eicu, HERE, *map(Path, extra))
    )
    check_source(tree)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".rq3-") as tmp:
        stage = Path(tmp)
        inputs(mimic, eicu, args.mode, stage)
        assert all((HERE / k / "entry.py").is_file() for k in p.m.TASKS)
        print("Input preflight passed", args.mode, flush=True)
        if args.preflight:
            return
        stamps = {}
        for task in [*p.m.TASKS, "_write"]:
            print("Checking", task, flush=True)
            stamps.update(
                sealed_run(task, stage, tree, extra, args.mode, args.intervals)
            )
            assert all(
                not f.is_symlink() and f.stat().st_nlink == 1 and sha(f) == digest
                for f, digest in stamps.items()
            )
        release(stage, out, args.mode, args.intervals)


if __name__ == "__main__":
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    if not (
        __debug__
        and sys.flags.isolated
        and sys.flags.no_site
        and sys.dont_write_bytecode
        and sys.version_info[:2] == (3, 12)
    ):
        raise SystemExit("Use Python 3.12 with -IBS, no optimization")
    try:
        if sys.argv[1:2] == ["_worker"]:
            worker(sys.argv[2], sys.argv[3], sys.argv[4:])
        else:
            main()
    except Exception as exc:  # noqa: BLE001 - suppress input details
        raise SystemExit("Stopped safely. " + type(exc).__name__) from None
