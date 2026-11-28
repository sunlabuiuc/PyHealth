
from pathlib import Path
from collections import Counter
from itertools import combinations
import pandas as pd
from scipy.sparse import coo_matrix
import json
import argparse
import numpy as np
from scipy.sparse import save_npz


def load_diagnoses(mimic_root, root):
    path = Path(mimic_root) / "hosp" / "diagnoses_icd.csv.gz"

    df = pd.read_csv(
        path,
        usecols=[
            "subject_id",
            "hadm_id",
            "icd_code",
            "icd_version",
        ],
        dtype={"icd_code": str},
    )

    train_patient_ids = set(
        pd.read_csv(
            Path(root) / "train_patient_ids.txt",
            header=None,
            dtype=str,
        )[0]
    )

    df['subject_id'] = df["subject_id"].astype(str)
    df = df[df["subject_id"].isin(train_patient_ids)].copy()

    print(f"Training diagnosis rows: {len(df):,}")
    print(f"Training patients with diagnoses: {df['subject_id'].nunique():,}")

    df = df[df["icd_version"] == 10].copy()

    # MIMIC stores ICD-10 codes without decimal points.
    df["icd_code"] = (
        df["icd_code"]
        .str.strip()
        .str.upper()
        .str.replace(".", "", regex=False)
    )

    print(f"ICD-10 diagnosis rows: {len(df):,}")
    print(f"Unique patients: {df.subject_id.nunique():,}")
    print(f"Unique codes: {df.icd_code.nunique():,}")

    return df


def build_patient_codes(df, min_occurrences=2):
    """
    Build patient-level code sets.

    A code must appear in at least two distinct admissions
    for the same patient.
    """
    counts = (
        df.groupby(["subject_id", "icd_code"])["hadm_id"]
        .nunique()
        .reset_index(name="count")
    )

    counts = counts[counts["count"] >= min_occurrences]

    patient_codes = (
        counts.groupby("subject_id")["icd_code"]
        .agg(lambda x: sorted(set(x)))
    )

    return patient_codes


def build_cooccurrence(patient_codes):
    """
    Build a sparse, symmetric co-occurrence matrix.
    """
    vocabulary = sorted(
        set(
            code
            for codes in patient_codes
            for code in codes
        )
    )

    code_to_idx = {
        code: i for i, code in enumerate(vocabulary)
    }

    pair_counts = Counter()

    for codes in patient_codes:
        indices = sorted({
            code_to_idx[code] for code in codes
        })

        for i, j in combinations(indices, 2):
            pair_counts[(i, j)] += 1

    rows, cols, values = [], [], []

    for (i, j), count in pair_counts.items():
        rows.extend([i, j])
        cols.extend([j, i])
        values.extend([count, count])

    n = len(vocabulary)

    matrix = coo_matrix(
        (values, (rows, cols)),
        shape=(n, n),
        dtype="float32",
    ).tocsr()

    return matrix, vocabulary


def main():
    parser = argparse.ArgumentParser(description="Build KEEP training co-occurrences and ontology graph")
    parser.add_argument("--mimic-root", type=Path, required=True)
    parser.add_argument("--root", type=Path, default=Path("outputs/keep"))
    args = parser.parse_args()
    from pyhealth.medcode import InnerMap

    diagnoses = load_diagnoses(args.mimic_root, args.root)

    patient_codes = build_patient_codes(
        diagnoses,
        min_occurrences=2,
    )

    # print(
    #     f"Patients after filtering: "
    #     f"{len(patient_codes):,}"
    # )

    matrix, vocabulary = build_cooccurrence(
        patient_codes
    )

    # print(f"Vocabulary size: {len(vocabulary):,}")
    # print(f"Matrix shape: {matrix.shape}")
    # print(f"Nonzero entries: {matrix.nnz:,}")
    # print(f"Total co-occurrences: {matrix.sum():,.0f}")

    icd = InnerMap.load("ICD10CM")

    ontology_codes = {
        code.replace(".", ""): code
        for code in icd.graph.nodes
    }

    matched = [c for c in vocabulary if c in ontology_codes]
    unmatched = [c for c in vocabulary if c not in ontology_codes]

    # print(f"Matched: {len(matched):,} / {len(vocabulary):,}")
    # print(f"Unmatched: {len(unmatched):,}")
    # print("Unmatched examples:", unmatched[:20])

    # Keep matched ICD-10-CM codes and all their ancestors.
    relevant_nodes = set()

    for code in matched:
        ontology_code = ontology_codes[code]
        relevant_nodes.add(ontology_code)
        relevant_nodes.update(icd.get_ancestors(ontology_code))

    subgraph = icd.graph.subgraph(relevant_nodes).copy()
    output = args.root
    output.mkdir(parents=True, exist_ok=True)

    # Explicit node and edge lists preserve isolated nodes without pickle.
    graph = subgraph.to_undirected()
    with (output / "icd10_subgraph_train.json").open("w", encoding="utf-8") as f:
        json.dump({"nodes": list(graph.nodes), "edges": list(graph.edges)}, f)

    # print(f"Relevant ontology nodes: {subgraph.number_of_nodes():,}")
    # print(f"Relevant ontology edges: {subgraph.number_of_edges():,}")

    output = args.root
    output.mkdir(parents=True, exist_ok=True)

    save_npz(output / "cooccurrence_train.npz", matrix)
    np.save(output / "vocabulary_train.npy", vocabulary)

if __name__ == "__main__":
    main()
