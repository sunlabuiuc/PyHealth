"""Portable synthetic checks. No input files, optimization or saved predictions."""

import argparse
import contextlib
import io
import json
import logging
import math
import os
import random
import resource
import runpy
import sys
import sysconfig
import tempfile
import warnings
from pathlib import Path
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
DOMAINS = ("mimic4", "eicu")
SIZES = (50, 60)
SEEDS = (42, 1337, 2024)
ROLES = ("source_test", "target_test")


def rows(n, offset):
    import numpy as np

    for i in reversed(range(n)):
        for j in range(1 + (i % 7 == 0)):
            size = 7 + (i + offset + 2 * j) % 6
            time = np.arange(size)
            values = time[:, None] + np.arange(48)[None, :] + (i % 9) + offset
            yield {
                "patient_id": f"toy-person-{i:03d}",
                "stay_id": f"toy-stay-{i}-{j}",
                "dynamic": {"time": time, "values": values.astype(float)},
                "static": {"values": np.full((1, 4), float(i))},
                "los": {"time": time.copy(), "values": (size - 1 - time)[:, None]},
            }


def fixed(_view):
    import torch

    # A frozen test function replaces all fit calls, including isolation controls.
    model = torch.nn.Linear(6, 1)
    with torch.no_grad():
        model.weight.fill_(0.03125)
        model.bias.fill_(0.25)
    model.requires_grad_(False).eval()
    return model, torch.cat([p.flatten() for p in model.parameters()])[None, :]


def invoke(root, name, dest=None, *, fail=False, mode="demo"):
    out = root / (name + ".json")
    env = {
        "RQ3_MIMIC": str(root / "m"),
        "RQ3_EICU": str(root / "e"),
        "RQ3_MODE": mode,
        "RQ3_OUT": str(out),
        "RQ3_STAGE": str(root),
        "TMPDIR": str(root / "private"),
    }
    sink = io.StringIO()
    with (
        patch.dict(os.environ, env),
        contextlib.redirect_stdout(sink),
        contextlib.redirect_stderr(sink),
    ):
        os.environ.pop("RQ3_INTERVALS", None)
        if dest is not None:
            os.environ["RQ3_INTERVALS"] = str(dest)
        try:
            runpy.run_path(str(HERE / "entry.py"), run_name="__main__")
        except SystemExit as exc:
            if not fail:
                raise
            assert exc.code == 1 and not out.exists()
        else:
            assert not fail and out.is_file()
    assert not sink.getvalue() and not any((root / "private").iterdir())
    if not fail:
        return out.read_bytes()


def synthetic(root, *, dual, mode="demo", sizes=SIZES, name="case", fail=False):
    import los_pipeline as api
    import torch

    restore = api.YAIBLengthOfStayTransfer.restore
    observed = []

    def track(view, part, predictions, **kwargs):
        restored = restore(view, part, predictions, **kwargs)
        # Independent oracle uses only the synthetic, unpadded evaluation bins.
        grouped = {}
        for (_, pid, _), (y, pred) in restored.items():
            grouped.setdefault(pid, []).extend((pred - y).tolist())
        observed.append((part, grouped))
        return restored

    path = root / (name + ".intervals.json") if dual else None
    with (
        patch.object(api, "mimic_rows", side_effect=lambda *_: rows(sizes[0], 0)) as m,
        patch.object(api, "eicu_rows", side_effect=lambda *_: rows(sizes[1], 3)) as e,
        patch.object(api, "fit", side_effect=fixed) as factory,
        patch.object(api, "alternate", wraps=api.alternate) as control,
        patch.object(api.YAIBLengthOfStayTransfer, "restore", track),
        patch.object(api, "evaluate", wraps=api.evaluate) as score,
        patch.object(torch.Tensor, "backward", side_effect=AssertionError) as grad,
    ):
        data = invoke(root, name, path, mode=mode, fail=fail)
        assert m.call_count == e.call_count == 1 and not grad.called
        if sizes == SIZES:
            assert factory.call_count == 12 and control.call_count == 6
            assert score.call_count == len(observed) == 12
    if fail:
        assert not path.exists()
        return None
    report = json.loads(path.read_bytes()) if dual else None
    if dual:
        for f in (path, root / (name + ".json")):
            assert f.stat().st_nlink == 1 and not f.stat().st_mode & 0o077
            payload = f.read_text()
            for marker in ("toy-person-", "toy-stay-", str(root), "secret-marker"):
                assert marker not in payload
    return data, report, observed


def oracle(points, report, observed):
    """Reconstruct every paired interval by directly repeating synthetic hours."""
    import numpy as np

    assert report["bootstrap_seed"] == 915 and report["replicates"] == 2000
    assert report["fit_seeds"] == list(SEEDS) and len(report["results"]) == 4
    assert report["units"] == "hours"
    assert report["audit"]["temporary_cache_removed"]
    assert report["audit"]["verified_hourly_points"] == 24
    assert report["audit"]["max_native_point_delta_hours"] == 0
    runs = json.loads(points)["runs"]
    assert len(runs) == 6
    groups = {}
    for i, r in enumerate(runs):
        d, s = DOMAINS.index(r["source"]), r["seed"]
        assert (d, s) == (i // 3, SEEDS[i % 3])
        for k, role in enumerate(ROLES):
            part, group = observed[2 * i + k]
            assert part == role
            assert sum(map(len, group.values())) == r[role]["valid_hours"]
            groups[d, s, k] = group
    rng = random.Random(915)
    draws = [[], []]
    for _ in range(2000):
        picks = [
            [f"toy-person-{int(rng.random() * n):03d}" for _ in range(n)] for n in SIZES
        ]
        for d in (0, 1):
            pairs = []
            for s in SEEDS:
                rates = []
                for k in (0, 1):
                    errors = [
                        v for pid in picks[d ^ k] for v in groups[d, s, k].get(pid, ())
                    ]
                    if not errors:
                        break
                    rates.append(
                        (
                            sum(map(abs, errors)) / len(errors),
                            math.sqrt(sum(v * v for v in errors) / len(errors)),
                        )
                    )
                if len(rates) != 2:
                    break
                pairs.append(rates)
            if len(pairs) == 3:
                a, b = np.mean(pairs, axis=0)
                draws[d].append((a, b, b - a))
    seen = set()
    for row in report["results"]:
        d = DOMAINS.index(row["source_domain"])
        assert row["target_domain"] == DOMAINS[1 - d]
        m = ("mae", "rmse").index(row["metric"])
        seen.add((d, m))
        valid = len(draws[d])
        assert row["attempted"] == 2000 and row["valid"] == valid
        assert 1900 <= valid < 2000 and row["invalid"] == 2000 - valid
        assert row["invalid_reasons"] == {"source_no_valid_hours": 2000 - valid}
        expected = np.percentile(draws[d], [2.5, 97.5], axis=0, method="linear")
        base = [
            [r[k]["metrics_hours"]["hour_" + row["metric"]] for k in ROLES]
            for r in runs
            if r["source"] == DOMAINS[d]
        ]
        for j, key in enumerate(("source", "target", "degradation")):
            value = math.fsum((a, b, b - a)[j] for a, b in base) / 3
            assert row[key]["estimate"] == value
            np.testing.assert_allclose(
                row[key]["ci95_percentile"], expected[:, j, m], atol=1e-11, rtol=0
            )
    assert len(seen) == 4


def failures(root):
    import cluster_los as ci
    import entry
    import los_intervals
    import los_pipeline as api

    missing = root / "missing.json"
    link = root / "dangling.json"
    link.symlink_to(missing)
    prior = root / "occupied.json"
    prior.write_text("unchanged")
    alias = root / "alias"
    alias.symlink_to(root, target_is_directory=True)
    cases = (
        "",
        "relative.json",
        root / "clash.json",
        alias / "clash.json",
        prior,
        link,
        root / "none" / "x.json",
        root / "m" / "x.json",
        root / "e" / "x.json",
        root / "bad.txt",
    )
    with patch.object(
        api, "mimic_rows", side_effect=ValueError("secret-marker")
    ) as loader:
        for bad in cases:
            invoke(root, "clash", bad, fail=True)
        assert not loader.called
        invoke(root, "load", missing, fail=True)
        assert loader.call_count == 1
    assert link.is_symlink() and not missing.exists()
    # Simulate an output race after preflight and a serialization failure.
    for outputs, reports, expected in (
        ((prior, missing), ({}, {}), FileExistsError),
        ((missing, prior), ({}, {}), FileExistsError),
        ((missing, root / "other.json"), ({}, {"value": float("nan")}), ValueError),
    ):
        try:
            entry.publish(outputs, reports)
        except expected:
            pass
        else:
            raise AssertionError
        assert prior.read_text() == "unchanged" and not missing.exists()
        assert not (root / "other.json").exists()
    data, _, _ = synthetic(root, dual=False, sizes=(1, 1), name="empty")
    assert all(
        r[k]["metrics_hours"] is None for r in json.loads(data)["runs"] for k in ROLES
    )
    synthetic(root, dual=True, sizes=(1, 1), name="fail-empty", fail=True)
    # An aggregate changed between scoring and reporting must block both files.
    original = los_intervals.Intervals.finish

    def drift(collector, result, mode):
        reached.append(True)
        result["runs"][0]["target_test"]["metrics_hours"]["hour_mae"] += 0.01
        return original(collector, result, mode)

    reached = []
    with patch.object(los_intervals.Intervals, "finish", drift):
        synthetic(root, dual=True, name="mismatch", sizes=(10, 10), fail=True)
    assert reached == [True]
    for n in (1899, 1900):
        triple = (1, 2, 1)
        result = ci.summarize(
            triple, [triple] * n, {"source_no_valid_hours": 2000 - n}, 2000
        )
        for k in ci.COLUMNS:
            assert (result[k]["ci95_percentile"] is None) == (n < 1900)


def checks(root):
    for name in ("private", "m", "e"):
        (root / name).mkdir()
    assert "cluster_los" not in sys.modules
    base, _, _ = synthetic(root, dual=False, name="default")
    assert "cluster_los" not in sys.modules and "los_intervals" not in sys.modules
    print("PASS point-only mode without bootstrap imports")
    points, report, observed = synthetic(root, dual=True, name="both")
    assert points == base and "Demo" in report["scope"]
    print("PASS identical point bytes, unchanged fit and score counts, zero training")
    oracle(points, report, observed)
    print("PASS 12 estimates and 24 endpoints against repeated synthetic hours")
    # The mode label only changes metadata. Both loaders still return toy arrays.
    tagged, other, _ = synthetic(root, dual=True, name="label", mode="full")
    assert json.loads(tagged)["provenance"]["mode"] == "full"
    assert other["scope"].startswith("Full ") and other["results"] == report["results"]
    print("PASS label switch on synthetic inputs only")
    failures(root)
    print("PASS path, collision, cleanup, drift, empty support and 95% checks")


def offline(event, _args):
    if event in (
        "socket.connect",
        "socket.getaddrinfo",
        "socket.sendto",
        "socket.bind",
    ):
        raise PermissionError("Offline only")


def main():
    if not (
        __debug__
        and sys.flags.isolated
        and sys.flags.no_site
        and sys.dont_write_bytecode
    ):
        raise SystemExit("Use Python 3.12 -IBS")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--site", action="append", default=[], type=Path)
    args = parser.parse_args()
    sys.addaudithook(offline)
    sys.path[:0] = [
        str(HERE),
        str(args.tree.resolve(strict=True)),
        *(str(p.resolve(strict=True)) for p in args.site),
        sysconfig.get_path("purelib"),
    ]
    os.umask(0o077)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    logging.disable(logging.CRITICAL)
    warnings.filterwarnings("ignore")
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as folder:
        root = Path(folder).resolve()
        for key in [
            "HOME",
            "TMPDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "XDG_DATA_HOME",
            "MPLCONFIGDIR",
            "TORCH_HOME",
            "HF_HOME",
            "NUMBA_CACHE_DIR",
            "POLARS_TEMP_DIR",
        ]:
            os.environ[key] = str(root)
        tempfile.tempdir = str(root)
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
        ]:
            os.environ[key] = "1"
        os.environ.update(
            CUDA_VISIBLE_DEVICES="",
            TORCH_DEVICE_BACKEND_AUTOLOAD="0",
            AWS_EC2_METADATA_DISABLED="true",
        )
        checks(root)
    assert not root.exists()
    print("PASS private scratch removed")


if __name__ == "__main__":
    main()
