# Zhaojie Chai (ZhaojieC)
"""Exercise the local-artifact routes only with in-memory dummy values."""

import json

import pytest

from examples import rq1_replay as replay
from examples.lab_benchmark import key
from tests.core.test_lab_mapping import artifact, files


@pytest.mark.parametrize("kind", ["CLMBR", "HFEHR"])
def test_artifact_runner(kind, tmp_path):
    spec = files(tmp_path, kind, artifact(kind))
    status, model, reserved = replay.lab.local(*spec)
    assert status == "local_file_user_attested"
    rows = [
        {
            "pid": f"dummy-{i}",
            "end": 0,
            "events": [(0, "lab/mock", "1", "unit"), (0, "lab/missing", "1", "unit")],
        }
        for i in range(130)
    ]
    # Two distinct codes times three seeds is below the demo release floor.
    with pytest.raises(ValueError):
        replay.benchmark(
            (rows, {}),
            replay.lab.TASK,
            "synthetic test",
            tmp_path / "tiny",
            "local_" + kind.lower(),
            model,
            reserved,
            spec[1:],
        )
    assert not list((tmp_path / "tiny").rglob("result.json"))
    for row in rows:
        row["events"].extend(
            [(0, "lab/miss2", "1", "unit"), (0, "lab/miss3", "1", "unit")]
        )
    dest = tmp_path / "native"
    replay.benchmark(
        (rows, {}),
        replay.lab.TASK,
        "synthetic test",
        dest,
        "local_" + kind.lower(),
        model,
        reserved,
        spec[1:],
    )
    (path,) = dest.rglob("result.json")
    r = json.loads(path.read_text())
    assert len(r["metrics"]) == 30
    for f in replay.lab.FRACTIONS:
        for m, truth in zip(replay.lab.METRICS, (0.25, 0.25, 1.0), strict=True):
            assert r["metrics"][key("test", f, m)] == {"mean": truth, "std": 0.0}
    assert "dummy-" not in path.read_text()
    assert r["metadata"]["pretrained_coverage"] is None
    assert r["metadata"]["clinical_scores"] is False
    spec[1].write_bytes(b"changed")
    assert replay.lab.local(*spec)[1] is None
