"""Offline tests for TCGA fine-tuning preprocessing."""

import numpy as np
import pytest

from examples.prepare_tcga_finetuning import extract_tpm


def test_extract_tpm_alignment():
    """Verify version stripping, filtering, alignment and zero-filling."""
    raw = (
        "gene_id\ttpm_unstranded\n"
        "ENSG000001.12\t2.5\n"
        "ENSG000002.3\t4.0\n"
        "ENSG000003.1_PAR_Y\t9.0\n"
        "N_unmapped\t100.0\n"
    ).encode()

    genes = [
        "ENSG000002",
        "ENSG000003",
        "ENSG000001",
        "ENSG000004",
    ]

    tpm, overlap = extract_tpm(raw, genes, min_overlap=2)

    assert overlap == 2
    assert tpm.dtype == np.float32
    np.testing.assert_array_equal(
        tpm,
        np.array([4.0, 0.0, 2.5, 0.0], dtype=np.float32),
    )


def test_extract_tpm_insufficient_overlap():
    """Reject profiles below the minimum overlap threshold."""
    raw = (
        "gene_id\ttpm_unstranded\n"
        "ENSG000001.1\t2.5\n"
    ).encode()

    genes = ["ENSG000001", "ENSG000002"]

    with pytest.raises(ValueError, match="reference genes overlap"):
        extract_tpm(raw, genes, min_overlap=2)

    with pytest.raises(ValueError, match="expected >=18000"):
        extract_tpm(raw, genes)


def test_extract_tpm_duplicate_genes():
    """Reject duplicate genes after removing version suffixes."""
    raw = (
        "gene_id\ttpm_unstranded\n"
        "ENSG000001.1\t2.5\n"
        "ENSG000001.2\t4.0\n"
    ).encode()

    with pytest.raises(ValueError, match="Duplicate reference genes"):
        extract_tpm(raw, ["ENSG000001"], min_overlap=1)


@pytest.mark.parametrize("value", ["-1.0", "NaN", "inf", "-inf"])
def test_extract_tpm_invalid_values(value):
    """Reject negative and non-finite TPM values."""
    raw = (
        "gene_id\ttpm_unstranded\n"
        f"ENSG000001.1\t{value}\n"
    ).encode()

    with pytest.raises(ValueError, match="Invalid TPM values"):
        extract_tpm(raw, ["ENSG000001"], min_overlap=1)
