"""Independent literal-expansion tests. No patient data or model fit."""

from collections import Counter
from itertools import product
from pathlib import Path
from random import Random

import numpy as np
import sepsis_core as core
import sepsis_intervals as ci


def reject(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Missing rejection")


def run():
    # The first cluster has two separate blocks, with an intervening cluster.
    owners = [0, 0, 1, 2, 0, 0, 2, 1, 1]
    y = np.array([0, 1, 0, 1, 1, 0, 1, 0, 0])
    p = np.array([0, 0.05, 0.05, 0.45, 0.45, 0.45, 1, 0.95, 1])
    r = [0, 1, 2, 3]
    cell = ci.Cell(r, owners, y, p)
    cases = 0
    for cases, m in enumerate(product(range(3), repeat=3), start=1):
        n = np.array([*m, 1])
        idx = np.repeat(np.arange(len(y)), n[owners])
        got = cell.score(n)
        if len(idx):
            raw = core.scores(y[idx], p[idx])["metrics"]
            for k, ref in raw.items():
                if ref is None:
                    assert isinstance(got[k], str)
                else:
                    assert abs(ref - got[k]) < 1e-12
        else:
            assert set(got.values()) == {"empty holdout"}
    for bad in ([0, 1, 2], [-1, 1, 1, 1], [1.5, 1, 0, 0]):
        reject(lambda bad=bad: cell.score(bad))
    for args in [
        ([0, 0], [0], [0], [0.5]),
        ([0], [1], [0], [0.5]),
        ([0], [0], [2], [0.2]),
        ([0], [0], [1], [np.nan]),
        ([0], [0], [1], [1.1]),
        ([0], [], [], []),
    ]:
        reject(lambda args=args: ci.Cell(*args))
    assert ci.percentile([0.0, 4.0], 0.025) == 0.1
    for n in (1899, 1900):
        result = ci.summarize(
            ((0.1, 0.2, 0.1), None), [(0.1, 0.2, 0.1)] * n, Counter(bad=2000 - n), 2000
        )
        assert (result["source"]["ci95"] is None) == (n == 1899)
    scores = {
        (s, r): dict.fromkeys(ci.METRICS, 0.8 if r == "source" else 0.5)
        for s in ci.SEEDS
        for r in ci.ROLES
    }
    for k in ci.METRICS:
        assert np.isclose(
            ci.pair(scores, k)[0][2], 0.3 if k in ci.METRICS[:2] else -0.3
        )
    scores[1337, "target"]["roc_auc"] = "no positives"
    assert ci.pair(scores, "roc_auc")[0] is None
    assert ci.pair(scores, "brier")[0] is not None
    # Check the exact RNG stream and reuse across roles, directions and seeds.
    reg = {"mimic4": tuple(range(3)), "eicu": tuple(range(4))}
    checks = Counter()
    reference = Random(915)

    class Probe:
        def __init__(self, d):
            self.d = d

        def score(self, m):
            if sum(checks.values()) % 12 == 0:
                if checks["mimic4"] == 0:
                    expected.update(
                        {d: np.ones(len(ids), int) for d, ids in reg.items()}
                    )
                else:
                    for d, ids in reg.items():
                        expected[d] = np.bincount(
                            reference.choices(ids, k=len(ids)), minlength=len(ids)
                        )
            assert np.array_equal(m, expected[self.d])
            checks[self.d] += 1
            return dict.fromkeys(ci.METRICS, 0.25)

    expected = {}
    probes = {
        (s, k, r): Probe(s if r == "source" else t)
        for s, t in (ci.DOMAINS, ci.DOMAINS[::-1])
        for k in ci.SEEDS
        for r in ci.ROLES
    }
    audit = ci.bootstrap(reg, probes)
    assert all(checks[d] == 6 * 2001 for d in reg)
    assert audit["eicu"]["ECE"]["degradation"]["ci95"] == [0.0, 0.0]
    reject(lambda: ci.bootstrap(reg, {}))


def fixture(domain, tmp):
    rows = []
    for i in range(20):
        n = 7 + i % 4
        rows.append(
            {
                "patient_id": f"synthetic-person-{i // 2}",
                "stay_id": f"synthetic-stay-{i}",
                "static": {"values": [[1.0, 2.0, 3.0, 4.0]]},
                "dynamic": {
                    "time": list(range(n)),
                    "values": np.full((n, 48), float(i)),
                },
                "sepsis": {
                    "time": list(range(n)),
                    "values": [[int((j + i) % 3 == 0)] for j in range(n)],
                },
            }
        )
    return rows


def integrated():
    import json
    import os
    import runpy
    import tempfile
    from collections import Counter
    from contextlib import redirect_stderr, redirect_stdout
    from io import StringIO
    from unittest.mock import patch

    entry = Path(__file__).resolve().with_name("entry.py")
    real = runpy.run_path
    calls = Counter()

    def frozen(x, y):
        calls["fit_slot"] += 1
        w = np.zeros(x.shape[1])
        w[0] = 0.2
        w.flags.writeable = False
        return w

    def worker(path, *args, **kwargs):
        obj = real(path, *args, **kwargs)
        if Path(path).name == "sepsis_core.py":
            calls["core"] += 1
            env = obj["main"].__globals__
            env["load"] = fixture
            env["fit"] = frozen

            def predict(x):
                calls["predict"] += 1
                return core.expit(x)

            env["expit"] = predict
        if Path(path).name == "sepsis_intervals.py":
            calls["helper"] += 1
        return obj

    with (
        tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as td,
        patch.dict(os.environ),
        patch.object(runpy, "run_path", worker),
    ):
        root = Path(td)
        os.environ.update(
            TMPDIR=td,
            RQ3_MIMIC=str(root / "fake-m"),
            RQ3_EICU=str(root / "fake-e"),
            RQ3_MODE="demo",
        )

        def launch(point, interval=None, fail=False):
            os.environ["RQ3_OUT"] = str(point)
            if interval is None:
                os.environ.pop("RQ3_INTERVALS", None)
            else:
                os.environ["RQ3_INTERVALS"] = str(interval)
            sink = StringIO()
            with redirect_stdout(sink), redirect_stderr(sink):
                try:
                    real(str(entry), run_name="__main__")
                except SystemExit as e:
                    assert fail and e.code == 1
                else:
                    assert not fail
            assert sink.getvalue() == ""

        a, b, c = root / "a.json", root / "b.json", root / "ci.json"
        launch(a)
        assert calls == Counter(core=1, fit_slot=6, predict=18)
        calls.clear()
        launch(b, c)
        assert calls == Counter(core=1, fit_slot=6, predict=18, helper=1)
        assert a.read_bytes() == b.read_bytes()
        assert all(p.stat().st_mode & 0o077 == 0 for p in (a, b, c))
        points = json.loads(b.read_text())
        result = json.loads(c.read_text())
        assert (
            result["weighted_unit_checks"] == 48 and result["exact_E195_pairs"] is None
        )
        assert result["draws"] == 2000 and result["bootstrap_seed"] == 915
        assert result["registry_sizes"] == {"eicu": 10, "mimic4": 10}
        assert "synthetic-" not in c.read_text() + b.read_text()
        for source, summary in result["by_source"].items():
            for metric, stats in summary.items():
                for role in ci.ROLES:
                    scores = [
                        r[role + "_test"]["metrics"][metric]
                        for r in points["pairs"]
                        if r["source"] == source
                    ]
                    assert abs(stats[role]["estimate"] - np.mean(scores)) < 1e-10
                assert stats["valid"] + sum(stats["invalid_reasons"].values()) == 2000
                assert stats["valid"] < 1900 and stats["degradation"]["ci95"] is None
        calls.clear()
        fresh = root / "fresh"
        dangling = root / "link"
        dangling.symlink_to(fresh)
        for invalid in (fresh, a, dangling, "relative", "", root / "fake-m" / "file"):
            launch(fresh, invalid, True)
            assert not fresh.exists()
        assert not calls
        module = real(str(entry))
        try:
            module["publish"]([fresh, a], [{}, {}])
        except FileExistsError:
            assert not fresh.exists() and a.read_bytes() == b.read_bytes()
        else:
            raise AssertionError
        try:
            module["publish"]([fresh], [{"bad": float("nan")}])
        except ValueError:
            assert not fresh.exists()
        else:
            raise AssertionError


if __name__ == "__main__":
    run()
    integrated()
    print(
        "PASS synthetic arithmetic, draws, threshold, both entry modes, single prediction pass, private output and rejection checks"
    )
