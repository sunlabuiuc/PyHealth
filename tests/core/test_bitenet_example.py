"""Run the supervised BiteNet example against the MIMIC-III demo on CPU."""

import json
from pathlib import Path

import torch

from examples.bitenet_mimic3 import main


def test_readmission_demo(tmp_path, capsys):
    root = Path(__file__).resolve().parents[2] / "test-resources/core/mimic3demo"
    with torch.random.fork_rng(devices=[]):
        main(
            [
                str(root),
                "--task",
                "original",
                "--procedures",
                "--epochs",
                "1",
                "--cache-dir",
                str(tmp_path),
            ]
        )
    report = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert report["split_sizes"] == [11, 1, 2]
    assert report["retained_procedures"] > 0
    assert report["output_width"] == 1
    assert report["metrics"] == {
        "pr_auc": None,
        "reason": "single class in test partition",
    }
