import ast
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch


def _load_trainer_methods():
    path = Path(__file__).resolve().parents[2] / "pyhealth" / "trainer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    methods = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "Trainer":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name in ("inference", "evaluate"):
                    methods.append(item)
    assert len(methods) == 2
    mod = ast.Module(body=methods, type_ignores=[])
    ast.fix_missing_locations(mod)

    ns = {
        "Dict": dict,
        "np": np,
        "torch": torch,
        "tqdm": lambda it, **k: it,
        "_label_processor": lambda model: None,
        "model_metrics_kwargs": lambda model, fn: {},
    }
    exec(compile(mod, str(path), "exec"), ns)  # noqa: S102
    return ns["inference"], ns["evaluate"]


def test_trainer_inference_and_evaluate_handle_empty_dataloader():
    inference, evaluate = _load_trainer_methods()

    fake_trainer = SimpleNamespace(
        model=SimpleNamespace(eval=lambda: None),
        metrics=None,
    )

    y_true, y_prob, loss_mean, extra, pids = inference(
        fake_trainer,
        [],
        additional_outputs=["emb"],
        return_patient_ids=True,
    )
    assert y_true.size == 0
    assert y_prob.size == 0
    assert loss_mean == 0.0
    assert extra["emb"].size == 0
    assert pids == []

    scores = evaluate(fake_trainer, [])
    assert scores == {"loss": 0.0}
