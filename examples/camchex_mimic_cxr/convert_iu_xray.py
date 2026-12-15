"""Convert the public Indiana University chest X-ray collection for CaMCheX.

The Indiana University (IU) collection (Demner-Fushman et al., "Preparing a
collection of radiology examinations for distribution and retrieval", JAMIA
2016) is public through the NLM Open-i service and needs no credentialing.
This script rewrites the Kaggle release
(https://www.kaggle.com/datasets/raddar/chest-xrays-indiana-university) into
the MIMIC-CXR-JPG folder layout, so ``MIMIC4CXRDataset``, the
``MIMICCXRStudyClassification`` task, the CaMCheX example and ``run_all.sh``
all run on it unchanged.

Input (``--source``, the unzipped Kaggle download):

- ``indiana_projections.csv``: ``uid``, ``filename``, ``projection``
  (``Frontal`` or ``Lateral``);
- ``indiana_reports.csv``: ``uid`` and ``MeSH`` (``;``-separated terms such
  as ``Cardiomegaly/mild;Pleural Effusion/right``, or ``normal``);
- the PNG images, anywhere below ``--source`` (found by file name).

Output (``--out``):

- ``mimic-cxr-2.0.0-{metadata,chexpert,split}.csv.gz`` and
  ``files/pXX/pSUBJECT/sSTUDY/IMAGE.jpg``, as in MIMIC-CXR-JPG;
- ``dataset_source.json``: the dataset name (which the example records in
  every result file), the label mapping, the arguments and the counts.

How the data is adapted, and why (state these in any write-up):

- Labels. IU has no CheXpert labels. Each report's MeSH terms are mapped to
  CheXpert findings with the fixed table ``TERM_TO_LABEL``; only the term
  before the first ``/`` is used. ``No Finding`` is set only for reports
  whose sole term is ``normal``. Findings no term maps to (Enlarged
  Cardiomediastinum, Pleural Other) are never positive, so the evaluation
  leaves them out. Reports tagged ``No Indexing`` have no usable labels and
  are dropped. There are no uncertain labels, so U-Ones equals U-Zeros here.
- Patients. Each IU report is a separate de-identified patient with one
  study, so patient, study and report are the same thing.
- Split. IU has no official split. Patients are split at random with
  ``--seed`` (default 70% train, 10% validate, 20% test).
- Views. ``Frontal`` becomes ``PA`` and ``Lateral`` becomes ``LATERAL``; the
  task only uses the frontal/lateral distinction. Dates are a fixed
  placeholder because IU has none.
- Images are converted to grayscale JPEG (quality 95).

Run from the PyHealth checkout:

    python examples/camchex_mimic_cxr/convert_iu_xray.py \\
        --source /path/to/kaggle-download --out /path/to/iu-cxr --seed 0

``--out`` is then a valid ``ROOT`` for ``run_all.sh``.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

DATASET_NAME = "iu-cxr (Open-i, Indiana University)"
PROJECTIONS = "indiana_projections.csv"
REPORTS = "indiana_reports.csv"
OUT_FILES = {
    "metadata": "mimic-cxr-2.0.0-metadata.csv.gz",
    "chexpert": "mimic-cxr-2.0.0-chexpert.csv.gz",
    "split": "mimic-cxr-2.0.0-split.csv.gz",
}
CHEXPERT_LABELS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Enlarged Cardiomediastinum",
    "Fracture",
    "Lung Lesion",
    "Lung Opacity",
    "No Finding",
    "Pleural Effusion",
    "Pleural Other",
    "Pneumonia",
    "Pneumothorax",
    "Support Devices",
]
# MeSH main term (lower case) -> CheXpert finding. Deliberately conservative:
# only terms that clearly name the same finding are mapped.
TERM_TO_LABEL = {
    "atelectasis": "Atelectasis",
    "pulmonary atelectasis": "Atelectasis",
    "cardiomegaly": "Cardiomegaly",
    "consolidation": "Consolidation",
    "edema": "Edema",
    "pulmonary edema": "Edema",
    "fractures, bone": "Fracture",
    "nodule": "Lung Lesion",
    "mass": "Lung Lesion",
    "opacity": "Lung Opacity",
    "airspace disease": "Lung Opacity",
    "infiltrate": "Lung Opacity",
    "pleural effusion": "Pleural Effusion",
    "pneumonia": "Pneumonia",
    "pneumothorax": "Pneumothorax",
    "catheters, indwelling": "Support Devices",
    "tube, inserted": "Support Devices",
    "medical device": "Support Devices",
    "implanted medical device": "Support Devices",
}
VIEW_POSITION = {"frontal": "PA", "lateral": "LATERAL"}
SPLITS = ("train", "validate", "test")
SUBJECT_BASE = 20000000  # IU uid 1 -> subject 20000001, unlike MIMIC's 1xxxxxxx
STUDY_BASE = 60000000


def labels_from_mesh(mesh: str) -> list[str] | None:
    """Maps one report's MeSH string to CheXpert findings.

    Args:
        mesh: ``;``-separated MeSH terms, each optionally followed by
            ``/``-separated qualifiers.

    Returns:
        The sorted positive findings, ``["No Finding"]`` for a normal report,
        or ``None`` for a report without usable labels.
    """
    terms = [t.split("/")[0].strip().lower() for t in str(mesh).split(";")]
    terms = [t for t in terms if t]
    if not terms or "no indexing" in terms:
        return None
    if terms == ["normal"]:
        return ["No Finding"]
    return sorted({TERM_TO_LABEL[t] for t in terms if t in TERM_TO_LABEL})


def split_patients(
    subjects: list[str], fractions: tuple[float, float, float], seed: int
) -> dict[str, str]:
    """Assigns each patient to train, validate or test at random.

    Args:
        subjects: Patient IDs.
        fractions: Train, validate and test fractions, summing to 1.
        seed: Seed for the shuffle.

    Returns:
        The split of every patient.
    """
    order = np.random.default_rng(seed).permutation(sorted(subjects))
    n_train = round(fractions[0] * len(order))
    n_validate = round(fractions[1] * len(order))
    split = {}
    for k, subject in enumerate(order):
        if k < n_train:
            split[str(subject)] = "train"
        elif k < n_train + n_validate:
            split[str(subject)] = "validate"
        else:
            split[str(subject)] = "test"
    return split


def read_inputs(source: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reads and checks the two Kaggle CSV files."""
    tables = []
    for name, needed in ((PROJECTIONS, {"uid", "filename", "projection"}),
                         (REPORTS, {"uid", "MeSH"})):
        path = source / name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; is --source the download?")
        table = pd.read_csv(path, dtype=str, keep_default_na=False)
        missing = needed - set(table.columns)
        if missing:
            raise ValueError(
                f"{name} lacks columns {sorted(missing)}; it has {list(table.columns)}"
            )
        tables.append(table)
    return tables[0], tables[1]


def convert(
    source: Path,
    out: Path,
    seed: int = 0,
    fractions: tuple[float, float, float] = (0.7, 0.1, 0.2),
) -> dict:
    """Writes the IU collection in MIMIC-CXR-JPG layout.

    Args:
        source: Folder with the Kaggle CSV files and PNG images.
        out: Output folder; must be empty or new.
        seed: Seed for the patient split.
        fractions: Train, validate and test fractions.

    Returns:
        The summary that is also written to ``dataset_source.json``.
    """
    if abs(sum(fractions) - 1) > 1e-9 or min(fractions) <= 0:
        raise ValueError("Split fractions must be positive and sum to 1.")
    out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()):
        raise ValueError(f"{out} is not empty.")
    projections, reports = read_inputs(source)
    images = {p.name: p for p in source.rglob("*.png")}

    labels_of_uid = {}
    dropped = {"no_usable_labels": 0, "other_projection": 0, "image_missing": 0}
    for row in reports.itertuples():
        labels = labels_from_mesh(row.MeSH)
        if labels is None:
            dropped["no_usable_labels"] += 1
        else:
            labels_of_uid[row.uid] = labels

    kept = []
    for row in projections.itertuples():
        view = VIEW_POSITION.get(row.projection.strip().lower())
        if row.uid not in labels_of_uid:
            continue
        if view is None:
            dropped["other_projection"] += 1
        elif row.filename not in images:
            dropped["image_missing"] += 1
        else:
            kept.append((row.uid, row.filename, view))
    if not kept:
        raise ValueError("No images left to convert; check --source.")

    uids = sorted({uid for uid, _, _ in kept}, key=int)
    subject = {uid: str(SUBJECT_BASE + int(uid)) for uid in uids}
    study = {uid: str(STUDY_BASE + int(uid)) for uid in uids}
    split_of = split_patients([subject[u] for u in uids], fractions, seed)

    meta, split_rows = [], []
    for uid, filename, view in kept:
        sid, stid = subject[uid], study[uid]
        dicom = "".join(c if c.isalnum() else "-" for c in Path(filename).stem)
        folder = out / "files" / f"p{sid[:2]}" / f"p{sid}" / f"s{stid}"
        folder.mkdir(parents=True, exist_ok=True)
        with Image.open(images[filename]) as image:
            gray = image.convert("L")
            gray.save(folder / f"{dicom}.jpg", quality=95)
            rows, columns = gray.height, gray.width
        meta.append({"dicom_id": dicom, "subject_id": sid, "study_id": stid,
                     "PerformedProcedureStepDescription": "CHEST",
                     "ViewPosition": view, "Rows": rows, "Columns": columns,
                     "StudyDate": "21500101", "StudyTime": "120000.000",
                     "ProcedureCodeSequence_CodeMeaning": "",
                     "ViewCodeSequence_CodeMeaning": "",
                     "PatientOrientationCodeSequence_CodeMeaning": ""})
        split_rows.append({"dicom_id": dicom, "study_id": stid,
                           "subject_id": sid, "split": split_of[sid]})
    if len({r["dicom_id"] for r in meta}) != len(meta):
        raise ValueError("Two images map to the same file name.")

    label_rows = []
    for uid in uids:
        row = {"subject_id": subject[uid], "study_id": study[uid]}
        row.update({name: "" for name in CHEXPERT_LABELS})
        row.update({name: "1.0" for name in labels_of_uid[uid]})
        label_rows.append(row)
    for key, rows in (("metadata", meta), ("chexpert", label_rows),
                      ("split", split_rows)):
        pd.DataFrame(rows).to_csv(out / OUT_FILES[key], index=False)

    summary = {
        "dataset": DATASET_NAME,
        "source": "https://openi.nlm.nih.gov/ (Kaggle: raddar/"
                  "chest-xrays-indiana-university)",
        "arguments": {"seed": seed, "fractions": list(fractions)},
        "label_mapping": TERM_TO_LABEL,
        "dropped": dropped,
        "splits": {},
    }
    paired = {u for u in uids if {"PA", "LATERAL"} <= {v for x, _, v in kept if x == u}}
    for name in SPLITS:
        members = [u for u in uids if split_of[subject[u]] == name]
        positives = {label: sum(label in labels_of_uid[u] for u in members)
                     for label in CHEXPERT_LABELS}
        summary["splits"][name] = {
            "patients": len(members),
            "images": sum(split_of[subject[u]] == name for u, _, _ in kept),
            "paired_studies": len(paired.intersection(members)),
            "positives": positives,
        }
    with open(out / "dataset_source.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    return summary


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    parser.add_argument("--source", type=Path, required=True,
                        help="Unzipped Kaggle download.")
    parser.add_argument("--out", type=Path, required=True,
                        help="New folder to write the converted dataset to.")
    parser.add_argument("--seed", type=int, default=0, help="Seed for the split.")
    parser.add_argument("--fractions", type=float, nargs=3, default=(0.7, 0.1, 0.2),
                        metavar=("TRAIN", "VALIDATE", "TEST"))
    args = parser.parse_args(argv)
    summary = convert(args.source, args.out, args.seed, tuple(args.fractions))
    print(json.dumps({k: summary[k] for k in ("dropped", "splits")}, indent=2))
    print(f"\nWrote {args.out}. Use it as ROOT for run_all.sh.")


if __name__ == "__main__":
    main()
