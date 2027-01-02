"""APRICOT-M on eICU: next-4-hour ICU acuity and therapy requirements.

Trains :class:`~pyhealth.models.APRICOTM` (Contreras et al., Nature
Communications 2025, https://doi.org/10.1038/s41467-025-62121-1) on
:class:`~pyhealth.tasks.ICUAcuityEICU` and prints AUROC and AUPRC per outcome.
The MIMIC-IV version is ``examples/apricotm_mimic4_acuity.ipynb``.

Smoke test on the open eICU demo (2,520 ICU stays, no credentials; downloads
about 50 MB). It gives about 30,000 windows, which is slow without a GPU, so
this uses 512 random windows of each part and the last 64 events of each::

    python examples/apricotm_eicu_acuity.py --root eicu-demo --download-demo \
        --epochs 1 --max-windows 512 --max-seq-len 64

With the full, credentialed eICU-CRD, the paper's split: hospitals with at
least 800 ICU stays for development (80% training, 20% validation, by
patient), the others for external validation::

    python examples/apricotm_eicu_acuity.py --root /path/to/eicu-crd/2.0 \
        --split hospital --epochs 100

The paper's development cohort also has University of Florida patients and
its external cohort MIMIC-IV, so its numbers are not directly comparable.
"""

import argparse
import copy
import hashlib
import time
import urllib.request
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import polars as pl
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from pyhealth.datasets import PatientSplit, Split, eICUDataset, get_dataloader
from pyhealth.models import APRICOTM
from pyhealth.tasks import ICUAcuityEICU
from pyhealth.utils import set_seed

DEMO_URL = "https://physionet.org/files/eicu-crd-demo/2.0.1/"
# PyHealth table: file name (the demo spells one of them differently).
FILES = {
    "patient": "patient",
    "lab": "lab",
    "vitalperiodic": "vitalPeriodic",
    "vitalaperiodic": "vitalAperiodic",
    "intakeoutput": "intakeOutput",
    "respiratorycharting": "respiratoryCharting",
    "nursecharting": "nurseCharting",
    "infusiondrug": "infusionDrug",
    "treatment": "treatment",
    "careplangeneral": "carePlanGeneral",
}
DEMO_NAMES = {"infusionDrug": "infusiondrug"}
LABELS = ICUAcuityEICU.LABELS


def download_demo(root):
    """Downloads the demo tables the task needs, those not in ``root`` yet."""
    Path(root).mkdir(parents=True, exist_ok=True)
    for name in FILES.values():
        path = Path(root) / f"{name}.csv.gz"
        if not path.exists():
            url = f"{DEMO_URL}{DEMO_NAMES.get(name, name)}.csv.gz"
            partial = path.with_suffix(".part")
            urllib.request.urlretrieve(url, partial)
            partial.rename(path)


@dataclass(frozen=True)
class HospitalSplit(Split):
    """(train, validation, external): development patients 80/20, then the rest."""

    development: tuple[str, ...]
    external: tuple[str, ...]
    seed: int = 0

    def split_indices(self, patient_to_index):
        def part(patients):
            return {p: patient_to_index[p] for p in patients if p in patient_to_index}

        train, val = PatientSplit((0.8, 0.2), self.seed).split_indices(
            part(self.development)
        )
        external = [i for rows in part(self.external).values() for i in rows]
        return [train, val, np.array(sorted(external), dtype=np.int64)]

    def to_dict(self):
        patients = "|".join([*self.development, "", *self.external])
        return {
            "kind": "eicu_hospital",
            "patients": hashlib.sha256(patients.encode()).hexdigest(),
            "seed": self.seed,
        }


def hospital_split(root, min_stays=800, seed=0):
    """Splits patients by the size of their hospital, as in the paper.

    A hospital's ICU stays are counted from the patient table: adult stays of
    8 hours to 30 days. (The paper also requires the six vital signs, which
    only the measurement tables show, so a hospital near the threshold can
    differ.) A patient with stays in both groups of hospitals is left out.
    """
    path = next(p for p in Path(root).glob("patient.csv*"))
    patients = pl.read_csv(path, infer_schema=False).rename(str.lower)
    age = pl.col("age").str.strip_chars().replace("> 89", "90")
    los = pl.col("unitdischargeoffset").cast(pl.Float64)
    eligible = patients.filter(
        (age.cast(pl.Float64, strict=False) >= 18)
        & los.is_between(8 * 60, 30 * 24 * 60)
    )
    counts = Counter(eligible["hospitalid"])
    large = {hospital for hospital, n in counts.items() if n >= min_stays}
    groups = {}
    for patient, hospital in patients.select("uniquepid", "hospitalid").iter_rows():
        groups.setdefault(patient, set()).add(hospital in large)
    print(f"{len(large)} development hospitals of {len(counts)}")
    return HospitalSplit(
        development=tuple(sorted(p for p, g in groups.items() if g == {True})),
        external=tuple(sorted(p for p, g in groups.items() if g == {False})),
        seed=seed,
    )


@torch.no_grad()
def evaluate(model, part, batch_size):
    """Per outcome: AUROC, AUPRC (NaN without both classes) and positives."""
    model.eval()
    y_true, y_prob = [], []
    for batch in get_dataloader(part, batch_size):
        out = model(**batch)
        y_true.append(out["y_true"].cpu())
        y_prob.append(out["y_prob"].cpu())
    y_true, y_prob = torch.cat(y_true).numpy(), torch.cat(y_prob).numpy()
    scores = {}
    for k, name in enumerate(LABELS):
        y, p = y_true[:, k], y_prob[:, k]
        both = 0 < y.sum() < len(y)
        auroc = roc_auc_score(y, p) if both else float("nan")
        auprc = average_precision_score(y, p) if both else float("nan")
        scores[name] = (auroc, auprc, int(y.sum()))
    return scores


def mean_auroc(scores):
    values = [auroc for auroc, _, _ in scores.values() if not np.isnan(auroc)]
    return float(np.mean(values)) if values else float("nan")


def train(parts, args):
    """Trains with the authors' settings; keeps the best validation epoch."""
    model = APRICOTM(
        parts[0], static_key="static", max_seq_len=args.max_seq_len,
        pos_weight="balanced",
    ).to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4, weight_decay=1e-5)
    loader = get_dataloader(parts[0], args.batch_size, shuffle=True)
    best, best_state, waited = -1.0, copy.deepcopy(model.state_dict()), 0
    for epoch in range(args.epochs):
        model.train()
        start, losses = time.time(), []
        for batch in loader:
            optimizer.zero_grad()
            loss = model(**batch)["loss"]
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val = mean_auroc(evaluate(model, parts[1], args.batch_size))
        print(
            f"epoch {epoch + 1}: loss {np.mean(losses):.3f}, validation mean "
            f"AUROC {val:.3f} ({time.time() - start:.0f}s)", flush=True,
        )
        if val > best:
            best, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        elif (waited := waited + 1) >= args.patience:
            break
    model.load_state_dict(best_state)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--root", required=True, help="folder of the eICU CSV files")
    parser.add_argument("--download-demo", action="store_true")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--split", choices=("patient", "hospital"), default="patient")
    parser.add_argument("--min-hospital-stays", type=int, default=800)
    parser.add_argument("--discharge-home-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--max-seq-len", type=int, default=512)
    parser.add_argument(
        "--max-windows", type=int, default=None,
        help="random windows kept of each part, for a quick smoke test",
    )
    parser.add_argument("--num-workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()

    set_seed(args.seed)
    if args.download_demo:
        download_demo(args.root)
    dataset = eICUDataset(
        root=args.root,
        tables=[table for table in FILES if table != "patient"],
        cache_dir=args.cache_dir,
        num_workers=args.num_workers,
    )
    if args.split == "hospital":
        names = ("train", "validation", "external")
        split = hospital_split(args.root, args.min_hospital_stays, args.seed)
    else:
        names = ("train", "validation", "test")
        split = PatientSplit((0.7, 0.15, 0.15), seed=args.seed)
    task = ICUAcuityEICU(discharge_home_only=args.discharge_home_only)
    parts = dataset.set_task(task, split=split, num_workers=args.num_workers)
    if args.max_windows:
        rng = np.random.default_rng(args.seed)
        parts = [
            part.subset(np.sort(rng.permutation(len(part))[: args.max_windows]))
            for part in parts
        ]
    for name, part in zip(names, parts):
        print(f"{name}: {len(part)} windows, {len(part.patient_to_index)} patients")

    model = train(parts, args)
    print(f"\n{'':20}" + "".join(f"{name:>24}" for name in names[1:]))
    print(f"{'outcome':20}" + f"{'n+   AUROC   AUPRC':>24}" * 2)
    results = [evaluate(model, part, args.batch_size) for part in parts[1:]]
    for label in LABELS:
        row = f"{label:20}"
        for scores in results:
            auroc, auprc, positives = scores[label]
            row += f"{positives:>10}{auroc:>7.2f}{auprc:>7.2f}"
        print(row)


if __name__ == "__main__":
    main()
