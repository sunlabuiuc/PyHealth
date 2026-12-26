"""Synthetic entry and interval checks. Run in a disposable Python process."""

import io
import json
import os
import runpy
import sys
import tempfile
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
TASK = "mortality"
calls = []


def fake(mimic, eicu, cache, mode, observe=None):
    calls.append(observe is not None)
    import rq3_intervals as ci

    runs = []
    for i, s in enumerate(ci.DOMAINS):
        t = ci.DOMAINS[1 - i]
        for j, k in enumerate(ci.SEEDS):
            row = {"source": s, "target": t, "seed": k}
            for role, d in zip(ci.ROLES, (s, t), strict=True):
                ids = list(range(12)) + [0, 0]
                if role == "source_test":
                    ids = [x for x in ids if x != (j + 1)]
                ids = ["private-canary-" + str(x) for x in ids]
                y = [int((l + j) % 2) for l in range(len(ids))]
                if TASK == "mortality" and i == 0 and j == 2 and role == "source_test":
                    y = [0] * len(ids)
                p = [
                    (0.05, 0.5, 0.5, 0.95, 0.0, 1.0)[(l + i + j) % 6]
                    for l in range(len(ids))
                ]
                data = ci.cell(TASK, ids, y, p)
                v = ci.score(TASK, data, Counter(set(ids)))
                row[role] = (
                    v
                    if TASK == "kidney"
                    else {
                        "scores": {
                            a: None if isinstance(b, str) else b for a, b in v.items()
                        },
                        "undefined": {a: b for a, b in v.items() if isinstance(b, str)},
                    }
                )
                if observe is not None:
                    observe(s, k, role, [(d, x) for x in ids], y, p)
                    y.clear()
                    p.clear()
            runs.append(row)
    return {"runs": runs}


def invoke(root, dest, extra, ok=True):
    env = {
        "RQ3_MODE": "demo",
        "RQ3_OUT": str(dest),
        "TMPDIR": str(root),
        "RQ3_MIMIC": str(root / "a"),
        "RQ3_EICU": str(root / "b"),
    }
    if extra is not None:
        env["RQ3_INTERVALS"] = str(extra)
    log = io.StringIO()
    with (
        patch.dict(os.environ, env, clear=True),
        redirect_stdout(log),
        redirect_stderr(log),
    ):
        try:
            runpy.run_path(str(HERE / "entry.py"), run_name="__main__")
        except SystemExit as exc:
            assert exc.code == 1 and not ok
        else:
            assert ok
    assert not log.getvalue()


def check():
    import rq3_intervals as ci

    with (
        tempfile.TemporaryDirectory(dir=Path.cwd()) as folder,
        patch.dict(
            sys.modules,
            {
                "pyhealth": SimpleNamespace(__version__="synthetic"),
                TASK + "_eval": SimpleNamespace(run=fake),
            },
        ),
    ):
        root = Path(folder)
        (root / "a").mkdir()
        (root / "b").mkdir()
        old, out, extra = [root / x for x in ("old", "out", "extra")]
        with patch.object(ci, "Collector", side_effect=AssertionError):
            invoke(root, old, None)
        for bad in (
            "",
            "relative",
            old,
            out,
            root / "a" / "bad",
            root / "absent" / "x",
        ):
            invoke(root, out, bad, False)
            assert not out.exists()
        invoke(root, out, extra)
        assert calls == [False, True] and out.read_bytes() == old.read_bytes()
        assert "private-canary" not in extra.read_text() + out.read_text()
        assert str(root) not in extra.read_text() + out.read_text()
        bundle = json.loads(extra.read_text())
        assert bundle["task"] == TASK and bundle["D206_exact"] is None
        assert set(bundle) == {"task", "scope", "D206_exact", "results"}
        for name, rows in bundle["results"].items():
            for metric, row in rows.items():
                assert (
                    row["attempted"] == 2000
                    and row["valid"] + sum(row["invalid_patterns"].values()) == 2000
                )
                if name == "mimic4 to eicu" and metric in ("roc_auc", "pr_auc"):
                    assert row["valid"] == 0 and row["target"]["mean"] is None
                else:
                    assert (
                        row["valid"] >= 1900 and row["target"]["interval"] is not None
                    )
        return bundle


def boundaries():
    import rq3_intervals as ci

    point = (1.0, 2.0, 1.0)
    for n in (1899, 1900):
        row = ci.summarize(point, [point] * n + ["empty evaluation"] * (2000 - n))
        assert (row["source"]["interval"] is not None) == (n == 1900)
    observer = ci.Collector()
    args = ("mimic4", 42, "source_test", [("mimic4", "x")], [1], [0.5])
    observer(*args)
    for bad in (args, ("mimic4", 42, "target_test", *args[3:])):
        try:
            observer(*bad)
        except ValueError:
            continue
        raise AssertionError
    assert ci.pair("roc_auc", [(1, 0)] * 3) == (1, 0, 1)
    assert ci.pair("rmse", [(1, 0)] * 3) == (1, 0, -1)
    assert ci.percentile([0.0, 10.0], 0.025) == 0.25
    assert (
        ci.score(
            "kidney", ci.cell("kidney", [0, 0, 1], [0] * 3, [1, 3, 7]), {0: 2, 1: 1}
        )["mae"]
        == 3
    )
    assert (
        ci.score(
            "mortality", ci.cell("mortality", [0, 1], [0, 1], [0.5, 0.5]), {0: 1, 1: 1}
        )["roc_auc"]
        == 0.5
    )


if __name__ == "__main__":
    assert __debug__
    check()
    boundaries()
    print("Synthetic checks passed")
