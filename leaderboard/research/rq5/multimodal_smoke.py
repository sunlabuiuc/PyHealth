"""Offline synthetic 48-IHM plumbing check. No clinical data or published results."""

import json
import math
import tempfile
from pathlib import Path

import torch
from pyhealth.reproductions.model import ModelReproduction
from sklearn.metrics import (
    auc,
    average_precision_score,
    f1_score,
    precision_recall_curve,
)

from pyhealth import models as ports
from pyhealth.datasets import create_sample_dataset, get_dataloader, split_by_patient


def make_parts():
    generator = torch.Generator().manual_seed(91)
    samples = []
    for i in range(80):
        flags = torch.rand(10, 17, generator=generator) > 0.3
        obs = torch.rand(10, 17, generator=generator)
        notes = torch.randn(4, 32, generator=generator)
        notes_kept = 1 + int(torch.randint(4, (), generator=generator))
        valid = torch.arange(4) < notes_kept
        # Outcome derived from signals; missing observations stay masked.
        label = int(obs[0, 0] + notes[0, 0] * 0.2 > 0.5)
        flags[0, 0] = True
        samples.append(
            {
                "patient_id": f"synthetic-{i:03d}",
                "ts": (obs * flags).tolist(),
                "ts_mask": flags.float().tolist(),
                "ts_tt": torch.rand(10, generator=generator).sort().values.tolist(),
                "text": (notes * valid[:, None]).tolist(),
                "text_tt": (
                    torch.rand(4, generator=generator).sort().values * valid
                ).tolist(),
                "text_mask": valid.float().tolist(),
                "label": label,
            }
        )
    fields = ("ts", "ts_mask", "ts_tt", "text", "text_tt", "text_mask")
    data = create_sample_dataset(
        samples, dict.fromkeys(fields, "tensor"), {"label": "binary"}
    )
    parts = split_by_patient(data, [0.6, 0.2, 0.2], seed=42)
    groups = [set(p.patient_to_index) for p in parts]
    assert len(set.union(*groups)) == sum(map(len, groups)) == 80
    for group in groups:
        assert {s["label"] for s in samples if s["patient_id"] in group} == {0, 1}
    return parts


def main():
    torch.set_num_threads(1)
    parts = make_parts()
    runner = ModelReproduction({"compute": {"device": "cpu"}}, [])
    task = {
        "training": {
            "optimizer": {"target": "torch.optim.Adam", "params": {"lr": 0.0004}},
            "trainer": {"monitor": "f1", "load_best_model_at_last": True},
            "batch_size": 32,
            "epochs": 6,
            "metrics": ["pr_auc", "f1"],
        }
    }
    models = {
        "MultimodalMIMIC": {
            "embed_dim": 32,
            "embed_time": 16,
            "num_time_heads": 4,
            "num_heads": 4,
            "num_layers": 3,
            "cross_layers": 3,
            "tt_max": 16,
            "cross_method": "self_cross",
            "mixup_level": "batch_seq",
        },
        "LogisticRegression": {},
    }
    results = {}
    with tempfile.TemporaryDirectory() as out:
        for name, params in models.items():
            model = {"target": "pyhealth.models." + name, "params": params}
            scores = runner._train_and_test(task, model, 42, parts, Path(out) / name)
            assert all(math.isfinite(v) for v in scores.values())
            assert all(0 <= scores[key] <= 1 for key in ("pr_auc", "f1"))
            # Verify held-out scores after reloading the F1-selected checkpoint.
            fitted = getattr(ports, name)(dataset=parts[0], **params)
            checkpoint = Path(out) / name / "seed42" / "best.ckpt"
            fitted.load_state_dict(
                torch.load(checkpoint, map_location="cpu", weights_only=True)
            )
            fitted.eval()
            batch = next(
                iter(get_dataloader(parts[2], batch_size=len(parts[2]), shuffle=False))
            )
            with torch.no_grad():
                pred = fitted(**batch)
            y = pred["y_true"].flatten().numpy()
            prob = pred["y_prob"].flatten().numpy()
            assert len(y) == len(parts[2])
            assert math.isclose(
                float(average_precision_score(y, prob)), scores["pr_auc"], abs_tol=1e-7
            )
            assert math.isclose(
                float(f1_score(y, prob >= 0.5)), scores["f1"], abs_tol=1e-7
            )
            # Official train.py uses a strict threshold and trapezoidal integration.
            precision, recall, _ = precision_recall_curve(y, prob)
            results[name] = {
                "paper_aupr": float(auc(recall, precision)),
                "paper_f1": float(f1_score(y, prob > 0.5)),
                "pyhealth_average_precision": scores["pr_auc"],
                "loss": scores["loss"],
            }
    print(
        json.dumps(
            {
                "source": "synthetic",
                "seed": 42,
                "split": [len(p) for p in parts],
                "test": results,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
