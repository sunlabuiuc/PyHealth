"""Tests for PPMIDataset and ParkinsonsPredictionPPMI (Makarious et al., 2022)."""

from __future__ import annotations

import math
import os
import stat
import tempfile
import unittest
from pathlib import Path

import pandas as pd
import torch

from pyhealth.datasets import (
    PPMIDataset,
    generate_synthetic_ppmi,
    infer_ppmi_modality_columns,
    merge_ppmi_tables,
    write_ppmi_fixture,
)
from pyhealth.tasks import ParkinsonsPredictionPPMI, parse_modality_vector


class TestPPMIUtilities(unittest.TestCase):
    """Tests column partitioning, table merging, and fixture generators."""

    def test_infer_ppmi_modality_columns(self):
        cols = [
            "ID",
            "PHENO",
            "AGE",
            "MALE",
            "UPSIT",
            "InfAJ",
            "clin_moca",
            "PRS90",
            "rs356182_A",
            "geno_lrrk2",
            "ENSG00000000938",
            "rna_snca",
            "PC1",
            "PC10",
            "conf_site",
            "unknown_meta",
        ]
        inferred = infer_ppmi_modality_columns(cols)
        self.assertEqual(
            inferred["clinical"],
            ["age", "male", "upsit", "infaj", "clin_moca"],
        )
        self.assertEqual(
            inferred["genetics"],
            ["prs90", "rs356182_a", "geno_lrrk2"],
        )
        self.assertEqual(
            inferred["transcriptomics"],
            ["ensg00000000938", "rna_snca"],
        )
        self.assertEqual(
            inferred["confounders"],
            ["pc1", "pc10", "conf_site"],
        )

    def test_merge_ppmi_tables_inner_and_left(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pd.DataFrame({"ID": ["a", "b", "c"], "PHENO": [0, 1, 1]}).to_csv(
                p / "pheno.csv", index=False
            )
            pd.DataFrame({"id": ["a", "b"], "AGE": [60, 70]}).to_csv(
                p / "clin.csv", index=False
            )
            pd.DataFrame(
                {"ID": ["a", "b", "c"], "PRS90": [0.1, 0.9, -0.2]}
            ).to_csv(p / "geno.tsv", sep="\t", index=False)

            inner_out = merge_ppmi_tables(
                p / "inner.csv",
                pheno_path=p / "pheno.csv",
                clinical_path=p / "clin.csv",
                genetics_path=p / "geno.tsv",
                how="inner",
            )
            df_inner = pd.read_csv(inner_out)
            self.assertEqual(list(df_inner["ID"]), ["a", "b"])
            self.assertEqual(list(df_inner.columns), ["ID", "PHENO", "AGE", "PRS90"])

            left_out = merge_ppmi_tables(
                p / "left.csv",
                pheno_path=p / "pheno.csv",
                clinical_path=p / "clin.csv",
                genetics_path=p / "geno.tsv",
                how="left",
            )
            df_left = pd.read_csv(left_out)
            self.assertEqual(len(df_left), 3)
            self.assertTrue(pd.isna(df_left.loc[2, "AGE"]))

    def test_merge_ppmi_tables_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            pd.DataFrame({"ID": ["a"], "AGE": [60]}).to_csv(
                p / "no_pheno.csv", index=False
            )
            with self.assertRaises(ValueError):
                merge_ppmi_tables(
                    p / "out.csv", pheno_path=p / "no_pheno.csv"
                )
            with self.assertRaises(ValueError):
                merge_ppmi_tables(
                    p / "out.csv",
                    pheno_path=p / "no_pheno.csv",
                    how="outer",
                )

    def test_parse_modality_vector(self):
        vals = parse_modality_vector("1.5;nan;NA;;-2.25;bad")
        self.assertEqual(len(vals), 6)
        self.assertAlmostEqual(vals[0], 1.5)
        self.assertTrue(math.isnan(vals[1]))
        self.assertTrue(math.isnan(vals[2]))
        self.assertTrue(math.isnan(vals[3]))
        self.assertAlmostEqual(vals[4], -2.25)
        self.assertTrue(math.isnan(vals[5]))
        self.assertEqual(parse_modality_vector(""), [])
        self.assertEqual(parse_modality_vector(None), [])

    def test_generate_synthetic_ppmi_and_pdbp(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            ppmi_path = generate_synthetic_ppmi(
                p / "ppmi", num_patients=40, n_snps=5, n_transcripts=8, n_pcs=3
            )
            pdbp_path = generate_synthetic_ppmi(
                p / "pdbp",
                num_patients=30,
                n_snps=0,
                n_transcripts=4,
                n_pcs=2,
                cohort="pdbp",
                seed=99,
            )
            df_ppmi = pd.read_csv(ppmi_path)
            df_pdbp = pd.read_csv(pdbp_path)
            self.assertEqual(len(df_ppmi), 40)
            self.assertEqual(len(df_pdbp), 30)
            self.assertTrue(df_ppmi["ID"].iloc[0].startswith("PPMI_"))
            self.assertTrue(df_pdbp["ID"].iloc[0].startswith("PDBP_"))
            self.assertEqual(set(df_ppmi["PHENO"].unique()), {0, 1})

            with self.assertRaises(ValueError):
                generate_synthetic_ppmi(p / "bad", num_patients=2)
            with self.assertRaises(ValueError):
                generate_synthetic_ppmi(p / "bad", cohort="unknown")


class TestPPMIDatasetAndTask(unittest.TestCase):
    """Tests PPMIDataset loading, validation, caching, and task schemas."""

    def test_default_task_and_feature_shapes(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_ppmi_fixture(tmp)
            ds = PPMIDataset(root=tmp, cache_dir=str(Path(tmp) / "cache"))
            self.assertEqual(
                ds.available_modalities,
                ("clinical", "genetics", "transcriptomics"),
            )
            self.assertEqual(len(ds.clinical_columns), 6)
            self.assertEqual(len(ds.genetics_columns), 13)  # PRS90 + 12 SNPs
            self.assertEqual(len(ds.transcriptomics_columns), 20)
            self.assertEqual(len(ds.confounder_columns), 5)

            samples = ds.set_task()
            self.assertEqual(len(samples), 24)
            sample = samples[0]
            self.assertEqual(tuple(sample["clinical"].shape), (6,))
            self.assertEqual(tuple(sample["genetics"].shape), (13,))
            self.assertEqual(tuple(sample["transcriptomics"].shape), (20,))
            self.assertIn(int(sample["label"].item()), (0, 1))

            # Missing entries remain NaN in tensors (no load-time imputation).
            has_nan = any(
                torch.isnan(samples[i][mod]).any().item()
                for i in range(len(samples))
                for mod in ("clinical", "genetics", "transcriptomics")
            )
            self.assertTrue(has_nan)

    def test_modality_subsets_and_confounders(self):
        with tempfile.TemporaryDirectory() as tmp:
            write_ppmi_fixture(tmp)
            ds = PPMIDataset(root=tmp, cache_dir=str(Path(tmp) / "cache"))

            clin_only = ds.set_task(
                ParkinsonsPredictionPPMI(modalities=("clinical",))
            )
            self.assertEqual(list(clin_only.input_schema.keys()), ["clinical"])
            self.assertEqual(len(clin_only), 24)

            with_conf = ds.set_task(
                ParkinsonsPredictionPPMI(
                    modalities=("genetics", "transcriptomics"),
                    include_confounders=True,
                )
            )
            self.assertEqual(
                list(with_conf.input_schema.keys()),
                ["genetics", "transcriptomics", "confounders"],
            )
            self.assertEqual(tuple(with_conf[0]["confounders"].shape), (5,))

    def test_readonly_root_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            data_dir = Path(tmp) / "readonly_ppmi"
            cache_dir = Path(tmp) / "writable_cache"
            write_ppmi_fixture(data_dir)
            os.chmod(data_dir, stat.S_IRUSR | stat.S_IXUSR)
            try:
                ds = PPMIDataset(root=str(data_dir), cache_dir=str(cache_dir))
                samples = ds.set_task()
                self.assertEqual(len(samples), 24)
            finally:
                os.chmod(
                    data_dir,
                    stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR,
                )

    def test_invalid_pheno_and_all_missing_rows_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            df = pd.DataFrame(
                {
                    "ID": ["p0", "p1", "p2", "p3"],
                    "PHENO": [0, 1, 9, 1],
                    "AGE": [60.0, 65.0, 70.0, float("nan")],
                    "UPSIT": [35.0, 18.0, 22.0, float("nan")],
                }
            )
            df.to_csv(Path(tmp) / "custom.csv", index=False)
            ds = PPMIDataset(
                root=tmp,
                file_name="custom.csv",
                cache_dir=str(Path(tmp) / "cache"),
            )
            samples = ds.set_task(
                ParkinsonsPredictionPPMI(modalities=("clinical",))
            )
            # p2 has invalid PHENO=9; p3 has all-NaN clinical features.
            self.assertEqual(len(samples), 2)
            pids = {samples[i]["patient_id"] for i in range(len(samples))}
            self.assertEqual(pids, {"p0", "p1"})

    def test_validation_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(FileNotFoundError):
                PPMIDataset(root=str(Path(tmp) / "nonexistent"))
            with self.assertRaises(FileNotFoundError):
                PPMIDataset(root=tmp)

            # Missing PHENO column
            pd.DataFrame({"ID": ["a"], "AGE": [60]}).to_csv(
                Path(tmp) / "ppmi_multimodal.csv", index=False
            )
            with self.assertRaises(ValueError):
                PPMIDataset(root=tmp, cache_dir=str(Path(tmp) / "c1"))

            # No recognized modality columns
            pd.DataFrame({"ID": ["a"], "PHENO": [1], "MISC": [3.0]}).to_csv(
                Path(tmp) / "ppmi_multimodal.csv", index=False
            )
            with self.assertRaises(ValueError):
                PPMIDataset(root=tmp, cache_dir=str(Path(tmp) / "c2"))

            # Explicit column works, missing explicit column raises
            ds = PPMIDataset(
                root=tmp,
                clinical_columns=["MISC"],
                cache_dir=str(Path(tmp) / "c3"),
            )
            self.assertEqual(ds.clinical_columns, ("misc",))
            with self.assertRaises(ValueError):
                PPMIDataset(
                    root=tmp,
                    clinical_columns=["DOES_NOT_EXIST"],
                    cache_dir=str(Path(tmp) / "c4"),
                )

            with self.assertRaises(ValueError):
                ParkinsonsPredictionPPMI(modalities=())
            with self.assertRaises(ValueError):
                ParkinsonsPredictionPPMI(modalities=("mri",))


if __name__ == "__main__":
    unittest.main()
