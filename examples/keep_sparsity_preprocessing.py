"""Generate nested patient-level co-occurrence subsets for KEEP.

Run from the PyHealth repository root. Existing reproduction files are read-only.
"""
import argparse
import json
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, load_npz, save_npz

from keep_mimic_preprocessing import load_diagnoses, build_patient_codes


def build_fixed_matrix(patient_codes, vocabulary):
    code_to_idx = {code: i for i, code in enumerate(vocabulary)}
    pairs = Counter()
    for codes in patient_codes:
        indices = sorted({code_to_idx[code] for code in codes})
        pairs.update(combinations(indices, 2))
    rows, cols, counts = [], [], []
    for (i, j), count in pairs.items():
        rows.extend((i, j))
        cols.extend((j, i))
        counts.extend((count, count))
    return coo_matrix((counts, (rows, cols)),
                      shape=(len(vocabulary), len(vocabulary)),
                      dtype=np.float32).tocsr()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument("--mimic-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
    args = parser.parse_args()
    root = args.root
    vocabulary = np.load(root / 'vocabulary_train.npy', allow_pickle=False).tolist()
    reference = load_npz(root / 'cooccurrence_train.npz').tocsr()
    ids = sorted(set(pd.read_csv(root / 'train_patient_ids.txt', header=None, dtype=str)[0]))
    reproduction_ids = root / 'reproduction' / 'train_patient_ids.txt'
    if reproduction_ids.exists():
        other = set(pd.read_csv(reproduction_ids, header=None, dtype=str)[0])
        if other != set(ids):
            raise ValueError('Original and reproduction training patient IDs differ.')
    if not ids or len(set(vocabulary)) != len(vocabulary):
        raise ValueError('Empty patient list or duplicate vocabulary entries.')

    diagnoses = load_diagnoses(args.mimic_root, root)
    patient_codes = build_patient_codes(diagnoses, min_occurrences=2)
    observed_vocab = sorted({code for codes in patient_codes for code in codes})
    if observed_vocab != vocabulary:
        raise ValueError('Reconstructed vocabulary differs from saved vocabulary.')
    full = build_fixed_matrix(patient_codes, vocabulary)
    if full.shape != reference.shape or (full != reference).nnz:
        raise ValueError('Reconstructed full matrix differs from the saved matrix.')
    print(f'Full-data matrix verified: {full.shape}, nnz={full.nnz:,}, patients={len(ids):,}')

    shuffled = np.random.default_rng(args.seed).permutation(ids)
    previous = full
    for pct in (50, 25, 10, 5):
        n = max(1, int(len(ids) * pct / 100))
        selected = set(shuffled[:n])
        subset = patient_codes[patient_codes.index.isin(selected)]
        matrix = build_fixed_matrix(subset, vocabulary)
        if matrix.nnz == 0 or (matrix > previous).nnz:
            raise ValueError(f'Invalid nested co-occurrence matrix at {pct}%')
        previous = matrix
        stats = dict(fraction=pct / 100, seed=args.seed,
                     sampled_training_patients=n, total_training_patients=len(ids),
                     patients_with_icd10=int(diagnoses.loc[diagnoses.subject_id.isin(selected), 'subject_id'].nunique()),
                     patients_after_code_filter=len(subset), vocabulary_size=len(vocabulary),
                     active_codes=int(np.count_nonzero(matrix.getnnz(axis=1))),
                     nonzero_entries=int(matrix.nnz), total_cooccurrences=int(matrix.sum()))
        output = root / 'sparsity' / f'{pct:02d}pct'
        output.mkdir(parents=True, exist_ok=True)
        destination = output / 'cooccurrence_train.npz'
        metadata = output / 'preprocessing.json'
        if destination.exists() or metadata.exists():
            raise FileExistsError(f'Existing subset artifacts in {output}; refusing to overwrite.')
        save_npz(destination, matrix)
        metadata.write_text(json.dumps(stats, indent=2), encoding='utf-8')
        print(f'{pct:3d}% | patients={n:,} | ICD-10 patients={stats["patients_with_icd10"]:,} | active codes={stats["active_codes"]:,} | nnz={matrix.nnz:,} | sum={stats["total_cooccurrences"]:,}')


if __name__ == '__main__':
    main()
