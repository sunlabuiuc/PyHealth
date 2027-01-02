"""Synthetic entry tests. No file-backed cohort, fitting optimizer or real records."""

import json
import os
import runpy
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch


def exercise(folder):
    import aki_cohorts as cohorts
    import aki_scoring as sc
    import numpy as np
    import torch

    here = Path(__file__).resolve().parent

    def synthetic(shift):
        rows = []
        npatients = 60 if shift else 10
        for j in range(npatients + 2):
            n = 3 + j % 3
            rows.append(
                {
                    "patient_id": str(j % npatients),
                    "stay_id": str(j),
                    "dynamic": {
                        "time": list(range(n)),
                        "values": np.full((n, 48), float(j + shift)),
                    },
                    "static": {"values": [[50.0, 0.0, 170.0, 70.0]]},
                    "aki": {
                        "time": list(range(n)),
                        "values": [[float(i % 2)] for i in range(n)],
                    },
                }
            )
        return rows

    def fixed(view):
        model = torch.nn.Linear(96, 1, dtype=torch.float64)
        with torch.no_grad():
            model.weight.fill_(0.01)
            model.bias.zero_()
        return model.eval().requires_grad_(False), [0.0, 0.0]

    def invoke(output, extra=None, fail=False):
        env = {
            "RQ3_MIMIC": str(folder / "m"),
            "RQ3_EICU": str(folder / "e"),
            "RQ3_MODE": "demo",
            "RQ3_OUT": str(output),
            "TMPDIR": str(folder),
        }
        if extra is not None:
            env["RQ3_INTERVALS"] = str(extra)
        with patch.dict(os.environ, env):
            if extra is None:
                os.environ.pop("RQ3_INTERVALS", None)
            try:
                runpy.run_path(str(here / "entry.py"), run_name="__main__")
            except SystemExit as exc:
                assert fail and exc.code == 1
            else:
                assert not fail

    with (
        patch.object(cohorts, "mimic", return_value=synthetic(0)) as m,
        patch.object(cohorts, "eicu", return_value=synthetic(1)) as e,
        patch.object(sc, "fit", side_effect=fixed) as fit,
    ):
        first = folder / "plain.json"
        second = folder / "paired.json"
        ci = folder / "ci.json"
        invoke(first)
        assert (
            "aki_intervals" not in sys.modules
            and fit.call_count == 6
            and not ci.exists()
        )
        import aki_intervals
        from cluster_aki import bootstrap

        add = aki_intervals.Intervals.add
        metrics = sc.metrics
        observed = []

        def native(ys, ps):
            result = metrics(ys, ps)
            if not (len(ys) == 1 and len(ys[0]) == 3 and np.all(ys[0] == ys[0][0])):
                observed.append((ys, ps))
            return result

        def collect(self, source, seed, part, rows, ys, ps, scores):
            a, b = observed.pop()
            assert ys is a and ps is b
            return add(self, source, seed, part, rows, ys, ps, scores)

        with (
            patch.object(aki_intervals.c, "bootstrap", wraps=bootstrap) as boot,
            patch.object(sc, "evaluate", wraps=sc.evaluate) as ev,
            patch.object(sc, "metrics", side_effect=native),
            patch.object(aki_intervals.Intervals, "add", collect),
        ):
            invoke(second, ci)
            assert boot.call_count == 1 and ev.call_count == 12 and not observed
        assert m.call_count == e.call_count == 2 and fit.call_count == 12
        assert first.read_bytes() == second.read_bytes()
        point = json.loads(first.read_text())
        report = json.loads(ci.read_text())
        assert len(report["rows"]) == 8 and report["matched_metrics"] == 48
        assert (
            report["fit_seeds"] == [42, 1337, 2024] and report["bootstrap_seed"] == 915
        )
        assert report["replicates"] == 2000 and report["mode"] == "demo"
        for r in report["rows"]:
            vals = [x for x in point["rows"] if x["source"] == r["source_domain"]]
            for role in ("source", "target"):
                avg = np.mean(
                    [
                        x["metrics"][r["metric"]]
                        for x in vals
                        if x["split"] == role + "_test"
                    ]
                )
                assert abs(r[role]["estimate"] - avg) < 1e-10
            if r["source_domain"] == "mimic4":
                assert 0 < r["valid"] < 1900 and r["degradation"]["ci95"] is None
            else:
                assert r["valid"] >= 1900 and len(r["degradation"]["ci95"]) == 2
            assert sum(r["first_invalid"].values()) == r["invalid"] == 2000 - r["valid"]
        link = folder / "link"
        link.symlink_to(folder / "absent")
        new = folder / "new"
        before = ci.read_bytes()
        for bad in (
            "",
            "relative",
            ci,
            new,
            link,
            folder / "m" / "out",
            folder / "missing" / "x",
        ):
            invoke(new, bad, True)
        invoke(first, new, True)
        assert not new.exists() and ci.read_bytes() == before and m.call_count == 2
        with patch.object(
            cohorts, "mimic", side_effect=ValueError("private synthetic exception")
        ):
            invoke(new, folder / "err", True)
            assert not new.exists() and not (folder / "err").exists()
    print(
        "PASS synthetic entry, point parity, six fixed model calls per mode, 12 paired evaluations, same arrays, one bootstrap, retained and suppressed intervals and safe rejection"
    )


if __name__ == "__main__":
    assert __debug__
    with tempfile.TemporaryDirectory(dir=os.environ["TMPDIR"]) as tmp:
        for key in (
            "HOME",
            "MPLCONFIGDIR",
            "XDG_CACHE_HOME",
            "XDG_CONFIG_HOME",
            "TORCH_HOME",
            "TORCHINDUCTOR_CACHE_DIR",
        ):
            os.environ[key] = tmp
        exercise(Path(tmp))
