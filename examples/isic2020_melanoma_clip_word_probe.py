# Anish Cheraku (cheraku2) and Dev A. Patel (devap3)
# Agarwal et al., Representing visual classification as a linear combination of words
# https://proceedings.mlr.press/v225/agarwal23a.html
"""Reproduce the melanoma experiment and compare normalization and probe strength.

Run this file without arguments for a fully synthetic ISIC-format example.
For the real cohort, pass --root PATH and optionally --cache features.npz.
See isic2020_melanoma_clip_word_probe.md for setup, assumptions and results.
"""

import argparse
import json
import math
import random
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.nn.functional import normalize

from pyhealth.datasets import ISIC2020Dataset, SubjectSplit
from pyhealth.models import CLIPWordProbe
from pyhealth.tasks import ISIC2020Embeddings

WORDS = (
    "dark",
    "light",
    "round",
    "pointed",
    "large",
    "small",
    "smooth",
    "coarse",
    "transparent",
    "opaque",
    "symmetric",
    "asymmetric",
    "high contrast",
    "low contrast",
    "marker",
)
GT = "ISIC_2020_Training_GroundTruth_v2.csv"
DUP = "ISIC_2020_Training_Duplicates.csv"


def synthetic(root: Path) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Build toy JPEGs, labels and simulated paired vectors, without CLIP."""
    rng = np.random.default_rng(17)
    (root / "train").mkdir(parents=True)
    rows = []
    for i in range(96):
        pid = i // 3
        key = f"toy_{i:03}"
        label = int(i % 3 == 0)
        Image.new("RGB", (8, 8), (i, 10, 20)).save(root / "train" / f"{key}.jpg")
        rows.append(
            {
                "image_name": key,
                "patient_id": f"p{pid}",
                "target": label,
                "sex": "x",
                "age_approx": 50,
                "anatom_site_general_challenge": "unknown",
                "diagnosis": "synthetic",
                "benign_malignant": "malignant" if label else "benign",
                "split": "test" if pid >= 24 else "train",
            }
        )
    frame = pd.DataFrame(rows)
    frame.drop(columns="split").to_csv(root / GT, index=False)
    images = rng.normal(size=(len(rows), 32))
    text = rng.normal(size=(len(WORDS), 32))
    images[:, 0] += 2 * frame.target.to_numpy() - 1
    text[7, 0] += 3
    return frame, images, text


def cohort(root: Path) -> pd.DataFrame:
    """Select patients first, matching published counts without using scores."""
    frame = pd.read_csv(root / GT)
    duplicates = set(pd.read_csv(root / DUP).image_name_2)
    if (
        frame.image_name.duplicated().any()
        or frame.patient_id.isna().any()
        or not frame.target.isin([0, 1]).all()
        or not frame.image_name.str.fullmatch(r"ISIC_[0-9]+").all()
    ):
        raise ValueError("Invalid or duplicate image ID, missing patient or bad label.")
    patients = sorted(frame.patient_id.unique())
    # First seed producing the published 95 test positives on the v2 CSV.
    rng = random.Random(106)
    test = set(rng.sample(patients, math.ceil(0.2 * len(patients))))
    parts = []
    for name, mask in (
        ("train", ~frame.patient_id.isin(test)),
        ("test", frame.patient_id.isin(test)),
    ):
        part = frame.loc[mask]
        positive = part[part.target == 1]
        # Retain all positives, including three within-patient duplicates.
        negative = part[(part.target == 0) & ~part.image_name.isin(duplicates)]
        idx = rng.sample(negative.index.tolist(), 2 * len(positive))
        parts.append(pd.concat([positive, negative.loc[idx]]).assign(split=name))
    if [len(x) for x in parts] != [1467, 285]:
        raise ValueError("Expected the original ordered v2 training metadata.")
    return pd.concat(parts, ignore_index=True)


def features(
    root: Path, ids: np.ndarray, cache: Path | None
) -> tuple[np.ndarray, np.ndarray]:
    """Read a paired cache or encode selected JPEGs with OpenAI ViT-B/32."""
    if cache and cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            if not np.array_equal(data["ids"], ids) or not np.array_equal(
                data["words"], WORDS
            ):
                raise ValueError("Cached image or dictionary order does not match.")
            x, t = data["images"], data["text"]
            if x.shape != (len(ids), 512) or t.shape != (len(WORDS), 512):
                raise ValueError("Invalid CLIP feature dimensions.")
            return x, t
    import clip

    model, transform = clip.load("ViT-B/32", device="cpu", jit=False)
    model.eval()
    batches = []
    with torch.inference_mode():
        t = model.encode_text(clip.tokenize(list(WORDS))).float().numpy()
        for start in range(0, len(ids), 16):
            batch = []
            for key in ids[start : start + 16]:
                with Image.open(root / "train" / f"{key}.jpg") as im:
                    batch.append(transform(im))
            batches.append(model.encode_image(torch.stack(batch)).float().numpy())
    x = np.concatenate(batches)
    if cache:
        np.savez_compressed(cache, ids=ids, images=x, text=t, words=WORDS)
    return x, t


def intervals(y: np.ndarray, p: np.ndarray) -> dict:
    """Image-level 95% DeLong AUROC and adjusted-Wald accuracy intervals."""
    pos, neg = p[y == 1], p[y == 0]
    diff = pos[:, None] - neg[None, :]
    wins = (diff > 0) + 0.5 * (diff == 0)
    variance = wins.mean(1).var(ddof=1) / len(pos) + wins.mean(0).var(ddof=1) / len(neg)
    z = 1.959963984540054
    total = len(p) + z**2
    center = (((p >= 0.5) == y).sum() + z**2 / 2) / total

    def bounds(mean: float, se: float) -> list[float]:
        return [max(0.0, float(mean - z * se)), min(1.0, float(mean + z * se))]

    return {
        "auc_ci": bounds(wins.mean(), math.sqrt(variance)),
        "accuracy_ci": bounds(center, math.sqrt(center * (1 - center) / total)),
    }


def evaluate(
    model: CLIPWordProbe,
    x: torch.Tensor,
    y: torch.Tensor,
    text: torch.Tensor,
    ids: np.ndarray,
    train: np.ndarray,
    test: np.ndarray,
    c: float = 1.0,
) -> dict:
    """Fit on training images and compute test scores plus train-only prototypes."""
    fit = model.fit_probe(x[train], y[train], c)
    with torch.no_grad():
        p = model(x[test])["y_prob"].numpy().ravel()
    reference = fit.predict_proba(x[test].double().numpy())[:, 1]
    np.testing.assert_allclose(p, reference, atol=1e-5, rtol=0)
    truth = y[test].numpy()
    weights, cosine = model.explain(text[:-1])
    extended, extra_cosine = model.explain(text)
    # Rank examples separately for the original and expanded dictionaries.
    basic = model.prototype_scores(x[train], text[:-1])
    marker = model.prototype_scores(x[train], text)[:, -1]
    rank = np.argsort(-marker, kind="stable")
    cut = math.ceil(0.1 * len(train))
    labels = y[train].numpy()[rank]
    prototypes = {
        word: ids[train][np.argsort(-basic[:, j])[:5]].tolist()
        for j, word in enumerate(WORDS[:-1])
    }
    prototypes["marker"] = ids[train][rank[:5]].tolist()
    return dict(
        auroc=roc_auc_score(truth, p),
        accuracy=float(((p >= 0.5) == truth).mean()),
        correct=int(((p >= 0.5) == truth).sum()),
        **intervals(truth, p),
        train_images=len(train),
        test_images=len(test),
        train_positive=int(y[train].sum()),
        test_positive=int(truth.sum()),
        cosine=cosine,
        word_weights=dict(zip(WORDS[:-1], weights.tolist(), strict=True)),
        marker_weight=float(extended[-1]),
        extended_cosine=extra_cosine,
        marker_top=[int(labels[:cut].sum()), cut],
        marker_rest=[int(labels[cut:].sum()), len(rank) - cut],
        max_probability_error=float(abs(p - reference).max()),
        prototypes=prototypes,
    )


def experiment(
    root: Path,
    tmp: Path,
    frame: pd.DataFrame,
    images: np.ndarray,
    words: np.ndarray,
    output: Path,
) -> dict:
    """Join the cached vectors through PyHealth and evaluate fixed contrasts."""
    keys = frame.image_name.to_numpy(dtype=str)
    task = ISIC2020Embeddings(
        dict(zip(keys.tolist(), images, strict=True)), subset=True
    )
    source = ISIC2020Dataset(
        str(root), cache_dir=str(tmp / "cache"), drop_duplicates=False
    )
    split = SubjectSplit(
        [
            frame.loc[frame.split == s, "patient_id"].unique().tolist()
            for s in ("train", "test")
        ]
    )
    parts = source.set_task(task, split=split)
    try:
        rows = [part[i] for part in parts for i in range(len(part))]
        model = CLIPWordProbe(parts[0])
        if len(rows) != len(frame) or {r["image_id"] for r in rows} != set(keys):
            raise ValueError("Missing or repeated image. Verify all selected JPEGs.")
        by_id = {row["image_id"]: row for row in rows}
        x = torch.stack([by_id[k]["embedding"] for k in keys])
        y = torch.cat([by_id[k]["malignant"] for k in keys])
        patients = frame.patient_id.to_numpy()
        if not np.array_equal(y.numpy(), frame.target.to_numpy()) or not np.array_equal(
            [by_id[k]["patient_id"] for k in keys], patients
        ):
            raise ValueError("Task changed patient or label assignments.")
        text = torch.as_tensor(words, dtype=torch.float32)
        train, test = [np.flatnonzero(frame.split == s) for s in ("train", "test")]
        results = {}
        manifest = frame[["image_name", "patient_id", "target", "split"]].copy()
        # Vary only one setting at a time on the primary holdout.
        for tag, c, unit in [
            ("baseline", 1.0, False),
            ("unit", 1.0, True),
            ("c_0.1", 0.1, False),
            ("c_10", 10.0, False),
        ]:
            a, b = (normalize(x), normalize(text)) if unit else (x, text)
            results[tag] = evaluate(model, a, y, b, keys, train, test, c)
        # For stability, repartition the same cohort, without resampling images.
        for seed in range(4):
            grouping = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
            tr, te = next(grouping.split(x, groups=patients))
            if set(patients[tr]) & set(patients[te]):
                raise ValueError("Patient leakage.")
            tag = f"resplit_{seed}"
            manifest[tag] = np.where(np.isin(np.arange(len(x)), te), "test", "train")
            results[tag] = evaluate(model, x, y, text, keys, tr, te)
        # Remove the duplicate positives as a separate sensitivity analysis.
        if (root / DUP).exists():
            drop = frame.image_name.isin(
                pd.read_csv(root / DUP).image_name_2
            ).to_numpy()
            results["deduplicated"] = evaluate(
                model, x, y, text, keys, train[~drop[train]], test[~drop[test]]
            )
        baseline = list(results["baseline"]["word_weights"].values())
        for tag, r in results.items():
            r["rank_correlation"] = float(
                spearmanr(baseline, list(r["word_weights"].values()))[0]
            )
            print(
                f"{tag:15s} AUROC {r['auroc']:.4f}  accuracy {r['accuracy']:.3%}  "
                f"cosine {r['cosine']:.4f}  rank rho {r['rank_correlation']:.3f}"
            )
        manifest.to_csv(output / "splits.csv", index=False)
        return results
    finally:
        for ds in parts:
            ds.close()


def main() -> None:
    """Run a synthetic example by default or analyze a local ISIC training set."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="ISIC 2020 root (default: synthetic)")
    parser.add_argument("--cache", type=Path, help="Optional paired .npz feature cache")
    parser.add_argument("--output", type=Path, default=Path("probe_results"))
    args = parser.parse_args()
    if args.cache and (not args.root or args.cache.suffix != ".npz"):
        parser.error("--cache needs --root and a .npz path")
    args.output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        if args.root:
            root = args.root
            frame = cohort(root)
            images, words = features(
                root, frame.image_name.to_numpy(dtype=str), args.cache
            )
            label = "SIIM-ISIC 2020"
        else:
            root = tmp / "toy"
            frame, images, words = synthetic(root)
            label = "Synthetic data (simulated embeddings)"
        print(label)
        results = experiment(root, tmp, frame, images, words, args.output)
        payload = {"source": label, "results": results}
        (args.output / "metrics.json").write_text(
            json.dumps(payload, indent=2, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
