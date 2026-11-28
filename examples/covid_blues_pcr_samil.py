"""Compare SAMIL learning rates on PyHealth's native COVID-BLUES dataset.

One sampled lung ultrasound image per recorded BLUE point yields a patient
bag. The endpoint is recorded PCR status. The cross-validation splits and
initialization seeds are shared by both learning rates.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import polars as pl
import torch
from PIL import Image
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from examples.samil_view_supervision import Bags, fit, predict, validation_threshold
from pyhealth.datasets import COVIDBLUESDataset, create_sample_dataset
from pyhealth.models import SAMIL

POINTS = ("L1", "L2", "L3", "R1", "R2", "R3")
LEARNING_RATES = (0.0003, 0.003)
SEEDS = (7, 17, 29)


def extract_frames(root: Path, frames_dir: Path) -> int:
    """Write the fifth decodable frame per video into the native loader layout."""
    import av

    videos = sorted((root / "lus_videos").glob("*.mp4"))
    if not videos:
        raise FileNotFoundError(f"No videos under {root / 'lus_videos'}.")
    for path in videos:
        folder = frames_dir / path.stem
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / "000004.png"
        if target.is_file():
            continue
        selected = None
        with av.open(str(path)) as container:
            for index, frame in enumerate(container.decode(video=0)):
                selected = frame
                if index == 4:
                    break
        if selected is None:
            raise ValueError(f"No decodable frames in {path}.")
        staged = target.with_suffix(".tmp")
        selected.to_image().save(staged, format="PNG")
        staged.replace(target)
    return len(videos)


def load_bags(root: Path, cache: Path) -> tuple[Bags, int]:
    """Use the native COVID-BLUES loader to obtain patient events and PCR labels."""
    frames_dir = cache / "fifth-frame"
    videos = extract_frames(root, frames_dir)
    dataset = COVIDBLUESDataset(
        root=str(root),
        frames_dir=str(frames_dir),
        cache_dir=str(cache),
        refresh_metadata=True,
    )
    # The one-frame-per-video table is small enough for local execution.
    try:
        frame_table = dataset.load_data().compute(scheduler="synchronous")
    finally:
        dataset.clean_tmpdir()
    events = pl.from_pandas(frame_table).lazy()
    pixels, labels, masks = [], [], []
    for patient in dataset.iter_patients(df=events.sort("patient_id")):
        records = patient.get_events(event_type="frames")
        answers = {int(float(record.covid)) for record in records}
        if answers not in ({0}, {1}):
            raise ValueError("Each patient must have one valid PCR label.")
        by_point = {}
        for record in sorted(records, key=lambda row: (int(row.repeat), row.video_id)):
            by_point.setdefault(record.blue_point, record.image_path)
        if not by_point:
            raise ValueError("Each patient must have at least one ultrasound frame.")
        bag = np.zeros((len(POINTS), 112, 112), dtype=np.uint8)
        mask = np.zeros(len(POINTS), dtype=bool)
        for index, point in enumerate(POINTS):
            if point in by_point:
                with Image.open(by_point[point]) as image:
                    bag[index] = image.convert("L").resize(
                        (112, 112), Image.Resampling.BILINEAR
                    )
                mask[index] = True
        pixels.append(bag)
        masks.append(mask)
        labels.append(answers.pop())
    mask_tensor = torch.from_numpy(np.stack(masks))
    return Bags(
        torch.from_numpy(np.stack(pixels)),
        torch.tensor(labels),
        torch.zeros(mask_tensor.shape),
        mask_tensor,
    ), videos


def subset(bags: Bags, indices: np.ndarray) -> Bags:
    return Bags(
        bags.frames[indices],
        bags.labels[indices],
        bags.relevance[indices],
        bags.valid[indices] if bags.valid is not None else None,
    )


def experiment(root: Path, cache: Path, epochs: int) -> dict:
    cohort, videos = load_bags(root, cache)
    labels = cohort.labels.numpy()
    schema = create_sample_dataset(
        [{"patient_id": "schema", "outcome": 0}],
        input_schema={},
        output_schema={"outcome": ("multiclass", {"labels": 2})},
    )
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=598)
    results = []
    for (development, test_indices), seed in zip(folds.split(labels, labels), SEEDS):
        train_indices, val_indices = train_test_split(
            development, test_size=0.25, random_state=seed, stratify=labels[development]
        )
        train, val, test = (
            subset(cohort, ids) for ids in (train_indices, val_indices, test_indices)
        )
        runs = []
        for learning_rate in LEARNING_RATES:
            torch.manual_seed(seed)
            model = SAMIL(
                schema,
                attention_weight=0.0,
                pooling="dual",
                channels=(4, 8, 12, 16),
                embedding_dim=32,
                attention_dim=12,
            )
            val_auc, selected_epoch = fit(
                model,
                train,
                val,
                seed,
                epochs,
                calibration=True,
                learning_rate=learning_rate,
            )
            val_prob, _ = predict(model, val)
            threshold = validation_threshold(val.labels.numpy(), val_prob[:, 1])
            test_prob, _ = predict(model, test)
            truth = test.labels.numpy()
            predictions = (test_prob[:, 1] >= threshold).astype(int)
            score = float(balanced_accuracy_score(truth, predictions))
            auc = float(roc_auc_score(truth, test_prob[:, 1]))
            runs.append(
                {
                    "learning_rate": learning_rate,
                    "validation_auroc": val_auc,
                    "selected_epoch": selected_epoch,
                    "threshold": threshold,
                    "test_balanced_accuracy": score,
                    "test_auroc": auc,
                    "confusion_matrix": confusion_matrix(truth, predictions).tolist(),
                }
            )
            print(
                f"Fold {len(results) + 1}, lr={learning_rate:g}, "
                f"epoch={selected_epoch}, balanced accuracy={score:.4f}, "
                f"AUROC={auc:.4f}",
                flush=True,
            )
        results.append(
            {
                "seed": seed,
                "class_counts": {
                    name: part.labels.bincount().tolist()
                    for name, part in (
                        ("train", train),
                        ("validation", val),
                        ("test", test),
                    )
                },
                "runs": runs,
            }
        )
    return {
        "dataset": "PyHealth COVIDBLUESDataset",
        "target": "patient PCR status",
        "patients": len(labels),
        "source_videos": videos,
        "frames_used": int(cohort.valid.sum()),
        "class_counts": np.bincount(labels).tolist(),
        "epochs": epochs,
        "device": "cpu",
        "torch": torch.__version__,
        "folds": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if min(args.epochs, args.threads) < 1:
        parser.error("Epoch and thread counts must be positive.")
    torch.set_num_threads(args.threads)
    result = experiment(args.root, args.cache, args.epochs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    temporary.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
    temporary.replace(args.output)


if __name__ == "__main__":
    main()
