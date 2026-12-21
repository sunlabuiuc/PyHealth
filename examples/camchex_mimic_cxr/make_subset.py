"""Build a reproducible patient subset of MIMIC-CXR-JPG v2.1.0.

The full image set is about 570 GB. This script reads the three small CSV
files, keeps every patient of the official ``validate`` and ``test`` splits
plus a seeded random sample of ``train`` patients, and writes:

- ``<out>/mimic-cxr-2.0.0-{metadata,chexpert,split}.csv.gz``: the same files
  restricted to the chosen patients (and, for images, to PA, AP, LATERAL and
  LL views, the only ones the task uses);
- ``<out>/image_urls.txt``: one PhysioNet URL per image to download;
- ``<out>/subset_summary.json``: patient, study and image counts per split
  and the arguments used, so the subset can be described and rebuilt.

Then download only those images into ``<out>`` (see README.md):

    wget -i <out>/image_urls.txt -x -nH --cut-dirs=3 -c -P <out> \\
        --user <physionet-username> --ask-password

``<out>`` is then a valid ``root`` for ``MIMIC4CXRDataset``.

Run from the PyHealth checkout:

    python examples/camchex_mimic_cxr/make_subset.py \\
        --source /path/to/csvs --out /path/to/mimic-cxr-subset \\
        --train-patients 2000 --seed 0

The script never reads or copies images, and it writes nothing outside
``--out``. Keep ``--out`` in private storage: it holds restricted data.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

BASE_URL = "https://physionet.org/files/mimic-cxr-jpg/2.1.0/"
FILES = {
    "metadata": "mimic-cxr-2.0.0-metadata.csv.gz",
    "chexpert": "mimic-cxr-2.0.0-chexpert.csv.gz",
    "split": "mimic-cxr-2.0.0-split.csv.gz",
}
USED_VIEWS = {"PA", "AP", "LATERAL", "LL"}
SPLITS = ("train", "validate", "test")


def choose_patients(
    split: pd.DataFrame, counts: dict[str, int | None], seed: int
) -> dict[str, list[str]]:
    """Picks patients per official split.

    Args:
        split: The split table, with ``subject_id`` and ``split`` columns.
        counts: Patients to keep per split; ``None`` keeps all of them.
        seed: Seed for the random sample.

    Returns:
        Sorted subject IDs per split.

    Raises:
        ValueError: If a patient is in more than one split, or a split has
            fewer patients than requested.
    """
    per_patient = split.groupby("subject_id")["split"].nunique()
    if (per_patient > 1).any():
        raise ValueError("A patient appears in more than one official split.")
    rng = np.random.default_rng(seed)
    chosen = {}
    for name in SPLITS:
        subjects = sorted(split.loc[split["split"] == name, "subject_id"].unique())
        wanted = counts[name]
        if wanted is None:
            chosen[name] = subjects
            continue
        if wanted > len(subjects):
            raise ValueError(
                f"Asked for {wanted} {name} patients but only {len(subjects)} exist."
            )
        picked = rng.choice(len(subjects), size=wanted, replace=False)
        chosen[name] = sorted(subjects[i] for i in picked)
    return chosen


def image_url(row: pd.Series) -> str:
    """Returns the PhysioNet URL of one image row of the metadata table."""
    subject = str(row["subject_id"])
    return (
        f"{BASE_URL}files/p{subject[:2]}/p{subject}/"
        f"s{row['study_id']}/{row['dicom_id']}.jpg"
    )


def build_subset(
    source: Path, out: Path, counts: dict[str, int | None], seed: int
) -> dict:
    """Writes the subset CSVs, URL list and summary.

    Args:
        source: Folder holding the three original CSV files.
        out: Output folder (created if missing).
        counts: Patients to keep per split; ``None`` keeps all of them.
        seed: Seed for the train sample.

    Returns:
        The summary that is also written to ``subset_summary.json``.
    """
    tables = {}
    for name, file_name in FILES.items():
        path = source / file_name
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Download it first.")
        tables[name] = pd.read_csv(path, dtype=str)

    chosen = choose_patients(tables["split"], counts, seed)
    keep = {subject for subjects in chosen.values() for subject in subjects}

    metadata = tables["metadata"]
    metadata = metadata[
        metadata["subject_id"].isin(keep)
        & metadata["ViewPosition"].fillna("").str.upper().isin(USED_VIEWS)
    ]
    images = set(metadata["dicom_id"])
    chexpert = tables["chexpert"][tables["chexpert"]["subject_id"].isin(keep)]
    split = tables["split"][tables["split"]["dicom_id"].isin(images)]

    out.mkdir(parents=True, exist_ok=True)
    metadata.to_csv(out / FILES["metadata"], index=False, compression="gzip")
    chexpert.to_csv(out / FILES["chexpert"], index=False, compression="gzip")
    split.to_csv(out / FILES["split"], index=False, compression="gzip")
    urls = [image_url(row) for _, row in metadata.iterrows()]
    (out / "image_urls.txt").write_text("\n".join(urls) + "\n")

    split_of_subject = dict(zip(split["subject_id"], split["split"]))
    summary = {
        "arguments": {
            "train_patients": counts["train"],
            "validate_patients": counts["validate"],
            "test_patients": counts["test"],
            "seed": seed,
        },
        "splits": {},
        "images_to_download": len(urls),
    }
    for name in SPLITS:
        rows = metadata[metadata["subject_id"].map(split_of_subject) == name]
        summary["splits"][name] = {
            "patients": len(chosen[name]),
            "studies": int(rows["study_id"].nunique()),
            "images": len(rows),
        }
    with open(out / "subset_summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def parse_count(value: str) -> int | None:
    """Parses a patient count; ``all`` means keep every patient."""
    if value == "all":
        return None
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Patient counts must be positive or 'all'.")
    return number


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--train-patients", type=parse_count, default=2000)
    parser.add_argument("--validate-patients", type=parse_count, default="all")
    parser.add_argument("--test-patients", type=parse_count, default="all")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    counts = {
        "train": args.train_patients,
        "validate": args.validate_patients,
        "test": args.test_patients,
    }
    summary = build_subset(args.source, args.out, counts, args.seed)
    print(json.dumps(summary, indent=2))
    print(f"\nNext: download the images listed in {args.out / 'image_urls.txt'}")


if __name__ == "__main__":
    main()
