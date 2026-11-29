# Contributors: Siddhi Jhunjhunwala (NetID: siddhij2, siddhij2@illinois.edu),
#               Kaushal Vyas (NetID: kpvyas2, kpvyas2@illinois.edu)
# Paper: Song et al. (2025), "Multimodal Cancer Modeling in the Age of
#        Foundation Model Embeddings", ML4H, PMLR 297.
#        https://arxiv.org/abs/2505.07683
"""Tests for TCGAPanCancerDataset and TCGAPanCancerSurvivalPrediction.

All tests use tiny synthetic files written to a temporary directory: four
patients, three genes and a handful of report lines. No real TCGA data is
used, and the suite runs in well under a second on a laptop.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd

from pyhealth.datasets.tcga_pancancer import (
    CLINICAL_TABLE,
    EXPRESSION_TABLE,
    GENE_LIST_FILE,
    REPORTS_TABLE,
    TCGAPanCancerDataset,
    prepare_clinical_table,
    prepare_expression_table,
    prepare_reports_table,
)
from pyhealth.tasks.tcga_pancancer_survival import (
    CANCER_TYPE_DIM,
    DEMOGRAPHICS_DIM,
    TCGAPanCancerSurvivalPrediction,
    age_bin_one_hot,
    one_hot,
)

GENES = ["ENSG01", "ENSG02", "ENSG03"]


def write_synthetic_gdc_files(root: Path) -> None:
    """Writes fake GDC clinical, sample sheet, counts and report files.

    Patients:
        P1: BRCA, dead at day 400 (two tumor samples plus a normal sample).
        P2: LUAD, alive, followed up to day 2000.
        P3: BRCA, alive but censored at day 100.
        P4: KIRC, missing sex, so it must be excluded.
    The newer dotted GDC column style is used, with a repeated row for P1 to
    mimic one row per diagnosis.
    """
    clinical = pd.DataFrame(
        {
            "cases.submitter_id": ["P1", "P1", "P2", "P3", "P4"],
            "project.project_id": [
                "TCGA-BRCA", "TCGA-BRCA", "TCGA-LUAD", "TCGA-BRCA", "TCGA-KIRC",
            ],
            "demographic.gender": ["female", "female", "male", "female", "'--"],
            "demographic.race": ["white", "white", "asian", "'--", "white"],
            "demographic.ethnicity": [
                "not hispanic or latino",
                "not hispanic or latino",
                "not reported",
                "hispanic or latino",
                "not reported",
            ],
            "demographic.vital_status": ["Dead", "Dead", "Alive", "Alive", "Alive"],
            "demographic.days_to_death": ["400", "400", "'--", "'--", "'--"],
            "diagnoses.days_to_last_follow_up": ["300", "350", "2000", "100", "50"],
            "diagnoses.age_at_diagnosis": [
                str(55 * 365), str(55 * 365), str(85 * 365), str(30 * 365), "'--",
            ],
            "demographic.age_at_index": ["55", "55", "85", "30", "62"],
        }
    )  # fmt: skip
    clinical.to_csv(root / "clinical.tsv", sep="\t", index=False)

    sheet = pd.DataFrame(
        {
            "File ID": ["f1", "f2", "f3", "f4", "f5"],
            "File Name": ["a.tsv", "b.tsv", "c.tsv", "d.tsv", "e.tsv"],
            "Case ID": ["P1", "P1", "P1", "P2", "P3"],
            "Sample Type": [
                "Primary Tumor",
                "Primary Tumor",
                "Solid Tissue Normal",
                "Primary Tumor",
                "Metastatic",
            ],
        }
    )
    sheet.to_csv(root / "gdc_sample_sheet.tsv", sep="\t", index=False)

    tpm_by_file = {
        "a.tsv": [1.0, 10.0, 5.0],
        "b.tsv": [3.0, 30.0, 5.0],
        "c.tsv": [999.0, 999.0, 999.0],  # normal tissue, must be ignored
        "d.tsv": [0.0, 1.0, 5.0],
        "e.tsv": [7.0, 100.0, 5.0],
    }
    rna_dir = root / "rna_seq"
    for i, (name, tpm) in enumerate(tpm_by_file.items()):
        folder = rna_dir / f"uuid{i}"  # gdc-client nests files in folders
        folder.mkdir(parents=True)
        counts = pd.DataFrame(
            {
                "gene_id": ["N_unmapped"] + GENES + ["ENSG_LNC"],
                "gene_name": ["N_unmapped", "G1", "G2", "G3", "L1"],
                "gene_type": [
                    None, "protein_coding", "protein_coding", "protein_coding",
                    "lncRNA",
                ],
                "unstranded": [0, 1, 2, 3, 4],
                "tpm_unstranded": [None] + tpm + [50.0],
            }
        )  # fmt: skip
        with open(folder / name, "w") as f:
            f.write("# gene-model: GENCODE v36\n")
            counts.to_csv(f, sep="\t", index=False)

    reports = pd.DataFrame(
        {
            "patient_filename": ["P1.uuid-a", "P1.uuid-b", "P2.uuid-c"],
            "text": ["Invasive ductal carcinoma.", "Lymph nodes negative.", "Adeno."],
        }
    )
    reports.to_csv(root / "TCGA_Reports.csv", index=False)


class StubEvent:
    """Minimal stand-in for a PyHealth Event (attributes in ``attr_dict``)."""

    def __init__(self, **attrs: Any) -> None:
        self.attr_dict = attrs

    def __getitem__(self, key: str) -> Any:
        return self.attr_dict[key]


class StubPatient:
    """Minimal stand-in for a PyHealth Patient, used for fast task tests."""

    def __init__(self, patient_id: str, tables: Dict[str, Dict[str, Any]]) -> None:
        self.patient_id = patient_id
        self._tables = tables

    def get_events(self, event_type: Optional[str] = None, **_: Any) -> List[Any]:
        attrs = self._tables.get(event_type)
        return [StubEvent(**attrs)] if attrs is not None else []


def make_patient(
    survival_days: float = 400.0,
    event: int = 1,
    with_expression: bool = True,
    with_report: bool = False,
) -> StubPatient:
    """Builds a stub patient with string-valued attributes, as loaded from CSV."""
    tables: Dict[str, Dict[str, Any]] = {
        "clinical": {
            "project_id": "TCGA-BRCA",
            "gender": "female",
            "race": "white",
            "ethnicity": "not hispanic or latino",
            "age_at_diagnosis_years": "55.0",
            "survival_days": str(survival_days),
            "event": str(event),
        }
    }
    if with_expression:
        tables["expression"] = {"n_samples": "1", "expression": "3.0,2.0,1.0"}
    if with_report:
        tables["reports"] = {"report_text": "Invasive carcinoma."}
    return StubPatient("P1", tables)


class TestPrepareTables(unittest.TestCase):
    """Tests the raw GDC parsing functions directly."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())
        write_synthetic_gdc_files(self.root)

    def tearDown(self) -> None:
        shutil.rmtree(self.root)

    def test_clinical_dedup_and_exclusions(self) -> None:
        df = prepare_clinical_table(self.root / "clinical.tsv")
        # P4 has no sex, so only three patients remain, one row each.
        self.assertEqual(df["patient_id"].tolist(), ["P1", "P2", "P3"])

    def test_clinical_survival_and_event(self) -> None:
        df = prepare_clinical_table(self.root / "clinical.tsv").set_index("patient_id")
        self.assertEqual(df.loc["P1", "event"], 1)
        self.assertEqual(df.loc["P1", "survival_days"], 400)  # days_to_death
        self.assertEqual(df.loc["P2", "event"], 0)
        self.assertEqual(df.loc["P2", "survival_days"], 2000)  # last follow-up
        self.assertAlmostEqual(df.loc["P1", "age_at_diagnosis_years"], 55, places=0)

    def test_clinical_missing_race_recoded(self) -> None:
        df = prepare_clinical_table(self.root / "clinical.tsv").set_index("patient_id")
        self.assertEqual(df.loc["P3", "race"], "not reported")

    def test_clinical_project_filter(self) -> None:
        df = prepare_clinical_table(self.root / "clinical.tsv", projects=["TCGA-LUAD"])
        self.assertEqual(df["patient_id"].tolist(), ["P2"])

    def test_clinical_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            prepare_clinical_table(self.root / "nope.tsv")

    def test_expression_averages_tumor_samples_only(self) -> None:
        df = prepare_expression_table(
            self.root / "gdc_sample_sheet.tsv",
            self.root / "rna_seq",
            ["P1", "P2", "P3"],
            gene_list=GENES,
        ).set_index("patient_id")
        self.assertEqual(df.loc["P1", "n_samples"], 2)  # normal sample dropped
        values = [float(v) for v in df.loc["P1", "expression"].split(",")]
        # Mean of log2(1+1) and log2(3+1) for the first gene.
        self.assertAlmostEqual(values[0], 1.5, places=3)

    def test_expression_variance_ranking_and_protein_coding(self) -> None:
        df = prepare_expression_table(
            self.root / "gdc_sample_sheet.tsv",
            self.root / "rna_seq",
            ["P1", "P2", "P3"],
            n_genes=2,
        )
        genes = df.attrs["genes"]
        self.assertEqual(len(genes), 2)
        self.assertNotIn("ENSG_LNC", genes)  # non-coding gene excluded
        self.assertNotIn("ENSG03", genes)  # constant gene has zero variance
        self.assertEqual(genes[0], "ENSG02")  # most variable first

    def test_expression_bad_n_genes_raises(self) -> None:
        with self.assertRaises(ValueError):
            prepare_expression_table(
                self.root / "gdc_sample_sheet.tsv", self.root / "rna_seq", ["P1"], 0
            )

    def test_reports_joined_per_patient(self) -> None:
        df = prepare_reports_table(self.root / "TCGA_Reports.csv", ["P1", "P2"])
        df = df.set_index("patient_id")
        self.assertIn("Lymph nodes negative.", df.loc["P1", "report_text"])
        self.assertEqual(len(df), 2)


class TestTaskLogic(unittest.TestCase):
    """Tests sample generation with stub patients (no dataset needed)."""

    def test_time_to_event_sample(self) -> None:
        task = TCGAPanCancerSurvivalPrediction()
        samples = task(make_patient())
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["duration"], [400.0])
        self.assertEqual(sample["event"], [1.0])
        self.assertEqual(len(sample["demographics"]), DEMOGRAPHICS_DIM)
        self.assertEqual(len(sample["cancer_type"]), CANCER_TYPE_DIM)
        self.assertEqual(sample["expression"], [3.0, 2.0, 1.0])
        self.assertEqual(task.output_schema, {"duration": "tensor", "event": "tensor"})

    def test_concat_features_and_time_divisor(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(
            features=["demographics", "expression"],
            concat_features=True,
            time_divisor=100.0,
        )
        sample = task(make_patient())[0]
        self.assertEqual(task.input_schema, {"features": "tensor"})
        self.assertEqual(len(sample["features"]), DEMOGRAPHICS_DIM + 3)
        self.assertEqual(sample["features"][-3:], [3.0, 2.0, 1.0])
        self.assertEqual(sample["duration"], [4.0])

    def test_non_positive_duration_skipped(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(features=["demographics"])
        self.assertEqual(task(make_patient(survival_days=0.0)), [])

    def test_n_genes_truncates(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(features=["expression"], n_genes=2)
        self.assertEqual(task(make_patient())[0]["expression"], [3.0, 2.0])

    def test_horizon_labels(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(label_type="horizon", horizon_days=365)
        self.assertEqual(task(make_patient(300, 1))[0]["label"], 1)  # died early
        self.assertEqual(task(make_patient(800, 1))[0]["label"], 0)  # died later
        self.assertEqual(task(make_patient(800, 0))[0]["label"], 0)  # alive
        self.assertEqual(task(make_patient(100, 0)), [])  # censored early
        self.assertEqual(task.output_schema, {"label": "binary"})

    def test_missing_expression_skips_patient(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(features=["demographics", "expression"])
        self.assertEqual(task(make_patient(with_expression=False)), [])

    def test_report_feature(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(features=["report"])
        self.assertEqual(task.input_schema, {"report": "text"})
        self.assertEqual(task(make_patient(with_report=True))[0]["report"],
                         "Invasive carcinoma.")
        self.assertEqual(task(make_patient(with_report=False)), [])

    def test_encoders(self) -> None:
        self.assertEqual(age_bin_one_hot(19.9), [1.0, 0.0, 0.0, 0.0, 0.0])
        self.assertEqual(age_bin_one_hot(80.0), [0.0, 0.0, 0.0, 0.0, 1.0])
        self.assertEqual(one_hot("MALE", ["female", "male"]), [0.0, 1.0])
        self.assertEqual(one_hot(None, ["a", "b", "other"]), [0.0, 0.0, 1.0])

    def test_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(features=["histology"])
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(label_type="horizon")
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(label_type="classification")
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(n_genes=0)
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(features=["report"], concat_features=True)
        with self.assertRaises(ValueError):
            TCGAPanCancerSurvivalPrediction(time_divisor=0)


class TestDatasetIntegration(unittest.TestCase):
    """End-to-end test through BaseDataset and set_task."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.root = Path(tempfile.mkdtemp())
        write_synthetic_gdc_files(cls.root)
        cls.dataset = TCGAPanCancerDataset(
            root=str(cls.root),
            tables=["clinical", "expression", "reports"],
            gene_list=GENES,
            cache_dir=str(cls.root / "cache"),
        )
        cls.dataset.unique_patient_ids
        cls.dataset.get_patient("P1")

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.root)

    def test_processed_files_written(self) -> None:
        for name in (CLINICAL_TABLE, EXPRESSION_TABLE, REPORTS_TABLE, GENE_LIST_FILE):
            self.assertTrue((self.root / name).exists(), name)

    def test_patients_loaded(self) -> None:
        self.assertEqual(sorted(self.dataset.unique_patient_ids), ["P1", "P2", "P3"])

    def test_patient_events(self) -> None:
        patient = self.dataset.get_patient("P1")
        self.assertEqual(len(patient.get_events(event_type="clinical")), 1)
        self.assertEqual(len(patient.get_events(event_type="expression")), 1)

    def test_task_on_real_patient(self) -> None:
        task = TCGAPanCancerSurvivalPrediction(features=["demographics", "expression"])
        samples = task(self.dataset.get_patient("P2"))
        self.assertEqual(samples[0]["event"], [0.0])
        self.assertEqual(samples[0]["duration"], [2000.0])
        self.assertEqual(len(samples[0]["expression"]), len(GENES))

    def test_invalid_table_raises(self) -> None:
        with self.assertRaises(ValueError):
            TCGAPanCancerDataset(
                root=str(self.root),
                tables=["histology"],
                cache_dir=str(self.root / "cache"),
            )


class TestNewGDCFormats(unittest.TestCase):
    """Column layouts used by newer GDC exports (2026 data releases)."""

    def setUp(self) -> None:
        self.root = Path(tempfile.mkdtemp())

    def tearDown(self) -> None:
        shutil.rmtree(self.root, ignore_errors=True)

    def _write_clinical(self) -> Path:
        clinical = pd.DataFrame(
            {
                "cases.submitter_id": ["Q1", "Q2", "Q3"],
                "project.project_id": ["TCGA-KIRC", "TCGA-KIRC", "TCGA-LGG"],
                "demographic.sex_at_birth": ["male", "female", "unknown"],
                "demographic.race": ["white", "white", "white"],
                "demographic.ethnicity": ["'--", "'--", "'--"],
                "demographic.vital_status": ["Alive", "Dead", "Alive"],
                "demographic.days_to_death": ["'--", "500", "'--"],
                "diagnoses.days_to_last_follow_up": ["'--", "'--", "800"],
                "diagnoses.age_at_diagnosis": [str(60 * 365)] * 3,
            }
        )
        path = self.root / "clinical.tsv"
        clinical.to_csv(path, sep="\t", index=False)
        return path

    def test_sex_at_birth_and_unknown_sex_dropped(self) -> None:
        df = prepare_clinical_table(self._write_clinical())
        self.assertNotIn("Q3", set(df["patient_id"]))  # sex "unknown"
        row = df.set_index("patient_id").loc["Q2"]
        self.assertEqual(row["gender"], "female")
        self.assertEqual(row["survival_days"], 500)

    def test_empty_old_column_falls_back_to_new_one(self) -> None:
        pd.DataFrame(
            {
                "cases.submitter_id": ["Q4"],
                "project.project_id": ["TCGA-KIRC"],
                "demographic.gender": ["'--"],
                "demographic.sex_at_birth": ["male"],
                "demographic.vital_status": ["Dead"],
                "demographic.days_to_death": ["100"],
                "diagnoses.age_at_diagnosis": [str(50 * 365)],
            }
        ).to_csv(self.root / "both.tsv", sep="\t", index=False)
        df = prepare_clinical_table(self.root / "both.tsv")
        self.assertEqual(df.set_index("patient_id").loc["Q4", "gender"], "male")

    def test_follow_up_file_recovers_censored_patients(self) -> None:
        path = self._write_clinical()
        without = prepare_clinical_table(path)
        self.assertNotIn("Q1", set(without["patient_id"]))
        pd.DataFrame(
            {
                "cases.submitter_id": ["Q1", "Q1"],
                "follow_ups.days_to_follow_up": ["300", "900"],
            }
        ).to_csv(self.root / "follow_up.tsv", sep="\t", index=False)
        with_fu = prepare_clinical_table(
            path, follow_up_path=self.root / "follow_up.tsv"
        )
        row = with_fu.set_index("patient_id").loc["Q1"]
        self.assertEqual(row["survival_days"], 900)  # latest follow-up
        self.assertEqual(row["event"], 0)

    def test_tissue_type_sample_sheet(self) -> None:
        pd.DataFrame(
            {
                "File Name": ["t.tsv", "n.tsv"],
                "Case ID": ["Q1", "Q1"],
                "Tissue Type": ["Tumor", "Normal"],
            }
        ).to_csv(self.root / "sheet.tsv", sep="\t", index=False)
        rna = self.root / "rna"
        rna.mkdir()
        for name, tpm in (("t.tsv", 3.0), ("n.tsv", 999.0)):
            pd.DataFrame(
                {
                    "gene_id": ["ENSG01"],
                    "gene_type": ["protein_coding"],
                    "tpm_unstranded": [tpm],
                }
            ).to_csv(rna / name, sep="\t", index=False)
        out = prepare_expression_table(self.root / "sheet.tsv", rna, ["Q1"], n_genes=1)
        self.assertEqual(int(out.loc[0, "n_samples"]), 1)  # normal ignored
        self.assertAlmostEqual(float(out.loc[0, "expression"]), 2.0)  # log2(3+1)


if __name__ == "__main__":
    unittest.main()
