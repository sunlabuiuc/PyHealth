"""Local synthetic CPU diagnostic only; never export as a reproduction."""

import math
from pathlib import Path
from runpy import run_path
from tempfile import TemporaryDirectory

import torch
from pyhealth.reproductions import Experiment, preflight

from pyhealth.datasets import PolypDataset
from pyhealth.metrics import detection_metrics_fn
from pyhealth.models import GLIP
from pyhealth.models.miu_vl import POLYP_MANUAL_PROMPT


def main():
    spec = Experiment(
        paper={
            "title": "Medical Image Understanding with Pretrained Vision Language Models: A Comprehensive Study",
            "citation": "Qin et al., ICLR 2023. https://arxiv.org/abs/2209.15517",
            "dataset": "CVC-300",
            "task": "Zero-shot polyp detection",
            "locator": "Table 3, zero-shot, Ours (Manual), CVC-300",
            "metrics": [{"name": "ap", "reported_value": 0.699}],
        },
        controls={
            "dataset": "PolypDataset",
            "task": "PolypDetection",
            "split": {"strategy": "patient", "ratios": [0.8, 0.1, 0.1]},
            "seeds": [42],
        },
        reproduction={"model": "pyhealth.models.glip.GLIP"},
        baseline={"model": "logistic_regression"},
    )
    try:
        preflight(spec)
    except ValueError as e:
        print("RQ5 incompatibility:", e)
        assert "unsupported output" in str(e)
    else:
        raise AssertionError("Check protocol again: detection accepted")
    torch.manual_seed(42)
    torch.set_num_threads(2)
    tests = Path(__file__).resolve().parents[3] / "tests/core"
    with TemporaryDirectory() as d:
        root = Path(d)
        run_path(str(tests / "test_polyp.py"))["_write_set"](
            root, "CVC-300", [("synthetic.png", [[2, 2, 5, 5]])]
        )
        ds = PolypDataset(
            root=d, subsets=["CVC-300"], cache_dir=str(root / "cache")
        ).set_task()
        assert len(ds) == 1
        image = ds[0]["image"]
        truth = [{"boxes": ds[0]["boxes"]}]
        assert truth == [{"boxes": [[2.0, 2.0, 5.0, 5.0]]}]
        # COCO boxes use x, y, width, height. Moving x keeps the width fixed.
        for x, ap in [(2, 1.0), (20, 0.0)]:
            pred = [{"boxes": [[x, 2.0, 5.0, 5.0]], "scores": [0.9]}]
            assert math.isclose(detection_metrics_fn(truth, pred)["ap"], ap)
        print("PASS: perfect vs disjoint COCO AP controls")
        tokenizer = run_path(str(tests / "test_glip.py"))["_tokenizer"](d)
        model = GLIP(ds, pretrained=False, tokenizer=tokenizer).cpu().eval()
        for prompt in ["polyp", POLYP_MANUAL_PROMPT]:
            with torch.no_grad():
                preds = model(image=[image], prompt=[[prompt]])["y_pred"]
            assert len(preds) == 1 and set(preds[0]["labels"]) <= {0}
            scores = detection_metrics_fn(truth, preds)
            assert all(math.isfinite(s) and 0 <= s <= 1 for s in scores.values())
            print(
                "PASS: synthetic CPU forward and AP/AP50", prompt, "random weights only"
            )


if __name__ == "__main__":
    main()
