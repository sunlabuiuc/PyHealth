"""Reduced CPU comparison on public P12. Only aggregate metrics leave memory."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score

from examples.joint_seq_image_physionet2012_mortality import (
    batches,
    raindrop_split,
    to_tensors,
)
from pyhealth.datasets import PhysioNet2012Dataset
from pyhealth.models import JointSeqImage
from pyhealth.tasks import (
    PhysioNet2012Mortality,
    physionet2012_mortality_statistics,
    split_by_record_ids,
)


def summarize(x, times):
    """Per-channel standardized means and coverage, excluding padded steps."""
    valid = torch.isfinite(times).unsqueeze(-1)
    seen = valid & torch.isfinite(x)
    count = seen.sum(1)
    mean = x.masked_fill(~seen, 0).sum(1) / count.clamp_min(1)
    coverage = count / valid.sum(1).clamp_min(1)
    return torch.cat([mean, coverage], dim=1).numpy()


def paired(y, port, baseline, seed):
    if not (y.shape == port.shape == baseline.shape and y.ndim == 1):
        raise ValueError("Expected aligned prediction vectors")
    rng = np.random.default_rng(seed)
    draws = [rng.integers(len(y), size=len(y)) for _ in range(1000)]
    draws = [i for i in draws if np.unique(y[i]).size == 2]
    result = {"valid_draws": len(draws)}
    for key, metric in (
        ("roc_auc", roc_auc_score),
        ("average_precision", average_precision_score),
    ):
        a, b = metric(y, port), metric(y, baseline)
        gaps = [metric(y[i], port[i]) - metric(y[i], baseline[i]) for i in draws]
        result[key] = {
            "port": a,
            "logistic": b,
            "difference": a - b,
            "ci95": np.quantile(gaps, [0.025, 0.975]).tolist(),
        }
    return result


def run(root, split, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    ds = PhysioNet2012Dataset(
        root=str(root), download=True, cache_dir=str(root / f"cache{split}")
    )
    ids = raindrop_split(split, root / "raindrop")
    present = set(ds.unique_patient_ids)
    mean, std = physionet2012_mortality_statistics(
        ds, [i for i in ids[0] if i in present]
    )
    samples = ds.set_task(PhysioNet2012Mortality(mean=mean, std=std, outlier_sd=5.0))
    parts = split_by_record_ids(samples, *ids)
    groups = [set(part.patient_to_index) for part in parts]
    sizes = list(map(len, parts))
    if len(set.union(*groups)) != sum(sizes) or sum(sizes) != 11988:
        raise ValueError("Expected 11,988 unique stays in disjoint partitions")
    train, _, test = parts
    train, test = map(to_tensors, (train, test))
    print("Training", split, sizes, flush=True)
    clf = LogisticRegression(max_iter=1000, random_state=seed)
    clf.fit(
        summarize(train["x"], train["x_time"]), train["mortality"].flatten().numpy()
    )
    baseline = clf.predict_proba(summarize(test["x"], test["x_time"]))[:, 1]
    model = JointSeqImage(
        samples,
        image_size=32,
        image_model=None,
        swin_config={
            "embed_dim": 8,
            "depths": [1, 1],
            "num_heads": [1, 1],
            "window_size": 4,
        },
        hidden_dim=8,
        num_gru_layers=2,
        projection_dims=(16, 8),
        num_clusters=2,
    )
    opt = torch.optim.AdamW(
        [p for n, p in model.named_parameters() if not n.startswith("discriminator.")],
        lr=0.001,
    )
    disc = torch.optim.AdamW(model.discriminator.parameters(), lr=0.001)
    order = torch.randperm(sizes[0], generator=torch.Generator().manual_seed(seed))
    for batch in batches(train, order, 128):
        losses = model.train_step(batch, opt, disc, None)
        if not np.isfinite(list(losses.values())).all():
            raise ValueError("Nonfinite training loss")
    model.eval()
    with torch.no_grad():
        probs = torch.cat(
            [model(**b)["y_prob"] for b in batches(test, torch.arange(sizes[2]), 128)]
        )
    metrics = paired(
        test["mortality"].flatten().numpy(), probs.flatten().numpy(), baseline, seed
    )
    return {"split": split, "seed": seed, "sizes": sizes, "metrics": metrics}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    for split, seed in enumerate([42, 1337], 1):
        print(json.dumps(run(args.root, split, seed), allow_nan=False), flush=True)
