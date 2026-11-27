"""Build co-occurrence matrices from a fraction of training patients (fixed vocabulary)."""
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, save_npz

from keep_mimic_preprocessing import load_diagnoses, build_patient_codes

FRACTIONS = [1.0, 0.5, 0.25, 0.10, 0.05]
SEED = 42
root = Path("outputs/keep")

vocab = [str(c) for c in np.load(root / "vocabulary_train.npy", allow_pickle=True)]
idx = {c: i for i, c in enumerate(vocab)}

patient_codes = build_patient_codes(load_diagnoses(), min_occurrences=2)
patients = sorted(patient_codes.index)
order = np.random.default_rng(SEED).permutation(len(patients))


def build(subset):
    pairs = Counter()
    for pid in subset:
        ids = sorted({idx[c] for c in patient_codes[pid] if c in idx})
        for i, j in combinations(ids, 2):
            pairs[(i, j)] += 1
    r, c, v = [], [], []
    for (i, j), n in pairs.items():
        r += [i, j]; c += [j, i]; v += [n, n]
    n = len(vocab)
    return coo_matrix((v, (r, c)), shape=(n, n), dtype="float32").tocsr()


for frac in FRACTIONS:
    k = int(round(frac * len(patients)))
    m = build([patients[i] for i in order[:k]])
    out = root / "sparsity" / f"p{int(frac * 100):03d}"
    out.mkdir(parents=True, exist_ok=True)
    save_npz(out / "cooccurrence_train.npz", m)
    print(f"{frac:.0%}: patients={k:,} nnz={m.nnz:,} codes_with_data={(m.sum(1).A1 > 0).sum():,}/{len(vocab):,}")