# Zhaojie Chai (ZhaojieC)
"""A local mapping must match the bytes used for the saved result version."""

import json

import pytest

from examples import rq1_replay as replay
from tests.core.test_lab_mapping import artifact, files


def test_replaced_contract(tmp_path):
    """Changing the mapped code preserves total hits but changes held-out rates."""
    spec = files(tmp_path, "CLMBR", artifact("CLMBR"))
    _, lookup, reserved = replay.lab.local(*spec)
    assert lookup is not None
    contract = spec[2]
    config = json.loads(contract.read_text())
    config["items"]["lab/other"] = config["items"].pop("lab/mock")
    contract.write_text(json.dumps(config))
    rows = [
        {
            "pid": f"mock-{i:02}",
            "end": 1,
            "events": [
                (0, "lab/mock", "1" if i < 30 else "7", "unit"),
                (0, "lab/other", "7" if i < 30 else "1", "unit"),
                (0, "lab/x", "1", "unit"),
                (0, "lab/y", "1", "unit"),
            ],
        }
        for i in range(60)
    ]
    output = tmp_path / "results"
    with pytest.raises(ValueError, match="Lookup files changed"):
        replay.benchmark(
            (rows, {}),
            replay.lab.TASK,
            "synthetic",
            output,
            "local_clmbr",
            lookup,
            reserved,
            spec[1:],
        )
    assert not list(output.rglob("result.json"))
