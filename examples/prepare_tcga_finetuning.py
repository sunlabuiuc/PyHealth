"""Download open GDC STAR-Counts data and tokenize ordered TPM profiles."""

import argparse
import io
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from huggingface_hub import hf_hub_download
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from transformers import AutoTokenizer

MODEL = "InstaDeepAI/BulkRNABert"
API = "https://api.gdc.cancer.gov"
COHORTS = {
    "BRCA": ["TCGA-BRCA"],
    "BLCA": ["TCGA-BLCA"],
    "GBMLGG": ["TCGA-GBM", "TCGA-LGG"],
    "LUAD": ["TCGA-LUAD"],
    "UCEC": ["TCGA-UCEC"],
}


def session() -> requests.Session:
    """Retry transient network failures, not malformed requests."""
    s = requests.Session()
    retries = Retry(
        total=5, backoff_factor=1, status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods={"GET", "POST"},
    )
    s.mount("https://", HTTPAdapter(max_retries=retries))
    return s


def candidates(s: requests.Session, projects: list[str]) -> list[tuple[str, str, str]]:
    """Return one primary-tumor file per unique TCGA patient."""
    fields = {
        "cases.project.project_id": projects,
        "data_category": ["Transcriptome Profiling"],
        "data_type": ["Gene Expression Quantification"],
        "experimental_strategy": ["RNA-Seq"],
        "analysis.workflow_type": ["STAR - Counts"],
        "access": ["open"],
        "cases.samples.sample_type": ["Primary Tumor"],
    }
    filters = {"op": "and", "content": [
        {"op": "in", "content": {"field": key, "value": val}}
        for key, val in fields.items()
    ]}
    unique = {}
    offset = 0
    while True:
        response = s.post(f"{API}/files", json={
            "filters": filters,
            "fields": "file_id,cases.submitter_id,cases.project.project_id,"
                      "associated_entities.entity_submitter_id",
            "format": "JSON", "size": 1000, "from": offset,
            "sort": "file_id:asc",
        }, timeout=120)
        response.raise_for_status()
        data = response.json()["data"]
        hits = data["hits"]
        for hit in hits:
            if len(hit.get("cases", [])) != 1:
                continue
            case = hit["cases"][0]
            patient = case.get("submitter_id", "")
            project = case.get("project", {}).get("project_id", "")
            # The case can contain several samples. Confirm the associated
            # barcode itself belongs to sample type 01 (primary solid tumor).
            barcodes = [e.get("entity_submitter_id", "") or ""
                        for e in hit.get("associated_entities", [])]
            if not patient or project not in projects:
                continue
            if not any(b.startswith(patient + "-01") for b in barcodes):
                continue
            unique.setdefault(patient, (patient, project, hit["file_id"]))
        offset += len(hits)
        if not hits or offset >= data["pagination"]["total"]:
            break
    return [unique[k] for k in sorted(unique)]


def extract_tpm(
    raw: bytes,
    genes: list[str],
    min_overlap: int = 18_000,
) -> tuple[np.ndarray, int]:
    """Strip ordinary Ensembl versions, align TPMs, and zero-fill missing genes.

    Require at least min_overlap overlapping genes (18,000 by default)
    and exclude nonstandard version suffixes such as PAR_Y.
    """
    frame = pd.read_csv(io.BytesIO(raw), sep="\t", comment="#")
    valid = frame["gene_id"].astype(str).str.fullmatch(r"ENSG\d+(\.\d+)?")
    frame = frame.loc[valid, ["gene_id", "tpm_unstranded"]].copy()
    frame["gene_id"] = frame["gene_id"].str.split(".", regex=False).str[0]
    frame = frame[frame["gene_id"].isin(genes)]
    if frame["gene_id"].duplicated().any():
        raise ValueError("Duplicate reference genes in a GDC profile.")
    values = frame.set_index("gene_id")["tpm_unstranded"]
    overlap = len(values)
    if overlap < min_overlap:
        raise ValueError(
            f"Only {overlap} reference genes overlap; expected >={min_overlap}."
        )
    tpm = values.reindex(genes, fill_value=0.0).to_numpy(dtype=np.float32)
    if not np.isfinite(tpm).all() or (tpm < 0).any():
        raise ValueError("Invalid TPM values.")
    return tpm, overlap


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--per-cohort", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.per_cohort < 10:
        parser.error("Use >=10 per cohort to allow stratified train/val/test splits.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    revision = "4ee84d56647299e0b0143a6f1b91d9905209f6df"
    sample_path = hf_hub_download(MODEL, "data/tcga_sample.csv", revision=revision)
    # The official inference CSV is already in the exact checkpoint gene order.
    genes = [g for g in pd.read_csv(sample_path, nrows=0).columns if g != "identifier"]
    if (len(genes) != 19062 or len(set(genes)) != len(genes)
            or not all(re.fullmatch(r"ENSG\d+", g) for g in genes)):
        raise ValueError("Unexpected official sample gene schema; inspect before proceeding.")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=revision, trust_remote_code=True
    )
    rng = np.random.default_rng(args.seed)
    all_tokens, metadata = [], []
    with session() as s:
        for label, projects in COHORTS.items():
            files = candidates(s, projects)
            print(f"{label}: {len(files)} eligible unique patients", flush=True)
            if len(files) < args.per_cohort:
                raise RuntimeError(f"Not enough eligible patients for {label}.")
            selected = rng.permutation(len(files))[:args.per_cohort]
            for index in selected:
                patient, project, file_id = files[index]
                response = s.get(f"{API}/data/{file_id}", timeout=(15, 180))
                response.raise_for_status()
                tpm, overlap = extract_tpm(response.content, genes)
                ids = tokenizer.batch_encode_plus(
                    np.log10(1.0 + tpm[None, :]), return_tensors="pt"
                )["input_ids"].cpu().numpy()
                if ids.shape != (1, 19062) or ids.min() < 0 or ids.max() >= 64:
                    raise ValueError("Unexpected expression tokens; inspect tokenizer.")
                all_tokens.append(ids[0].astype(np.uint8))
                metadata.append((patient, label, project, file_id, overlap))
                if len(metadata) % 10 == 0:
                    print(f"Prepared {len(metadata)} patients", flush=True)
    meta = pd.DataFrame(metadata, columns=[
        "patient_id", "cancer_type", "project", "file_id", "matched_genes"
    ])
    if meta.patient_id.duplicated().any():
        raise ValueError("Duplicate patients across cohorts.")
    np.savez_compressed(args.output, input_ids=np.stack(all_tokens),
                        patient_ids=meta.patient_id.to_numpy(dtype=str),
                        labels=meta.cancer_type.to_numpy(dtype=str),
                        genes=np.asarray(genes), revision=np.asarray(revision))
    meta.to_csv(args.output.with_suffix(".metadata.csv"), index=False)
    print(meta.groupby("cancer_type").size(), flush=True)
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
