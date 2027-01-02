import unittest
from types import SimpleNamespace
from unittest.mock import patch
import sys

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    UDC,
    ConditionAwareCalibration,
    SharedEMACodebook,
    TaskAwareContrastiveLoss,
    UDCDisentangledAligner,
    extract_sapbert_embeddings,
)
from pyhealth.tasks import (
    RareDiseaseDiagnosisEICU,
    RareDiseaseDiagnosisMIMIC3,
    RareDiseaseDiagnosisMIMIC4,
    RareDiseaseDrugRecommendationEICU,
    RareDiseaseDrugRecommendationMIMIC3,
    RareDiseaseDrugRecommendationMIMIC4,
    compute_rare_disease_metrics,
    split_common_rare_codes,
)


class _DummyPatient:
    def __init__(self, patient_id: str, tables: dict[str, list[SimpleNamespace]]) -> None:
        self.patient_id = patient_id
        self._tables = tables

    def get_events(self, event_type: str, filters=None):
        events = list(self._tables.get(event_type, []))
        if filters:
            for attr, op, val in filters:
                if op == "==":
                    events = [e for e in events if getattr(e, attr, None) == val]
        return events


class TestUDCRareDiseaseFramework(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": ["401.9", "250.00", "428.0"],
                "procedures": ["38.93"],
                "drugs": ["metformin", "lisinopril"],
                "labels": ["428.0", "401.9"],
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": ["401.9", "496"],
                "procedures": ["96.71"],
                "drugs": ["albuterol"],
                "labels": ["401.9", "496"],
            },
            {
                "patient_id": "p2",
                "visit_id": "v2",
                "conditions": ["250.00", "710.0"],
                "procedures": ["38.93"],
                "drugs": ["metformin"],
                "labels": ["250.00", "710.0"],
            },
            {
                "patient_id": "p3",
                "visit_id": "v3",
                "conditions": ["401.9", "250.00"],
                "procedures": ["38.93"],
                "drugs": ["lisinopril"],
                "labels": ["401.9", "250.00"],
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={
                "conditions": "sequence",
                "procedures": "sequence",
                "drugs": "sequence",
            },
            output_schema={"labels": "multilabel"},
            dataset_name="test_udc_rare_disease",
        )
        self.model = UDC(
            dataset=self.dataset,
            embedding_dim=16,
            hidden_dim=16,
            n_codebooks=2,
            codebook_size=8,
            temporal_model="transformer",
            num_layers=1,
        )
        self.aligner = UDCDisentangledAligner(
            pcf_dim=16,
            plm_dim=32,
            hidden_dim=16,
            n_codebook=2,
            n_embeddings=8,
            num_heads=2,
        )

    def test_shared_ema_codebook_updates(self):
        cb = SharedEMACodebook(n_embeddings=8, n_codebook=2, embedding_dim=16)
        before = cb.codebooks.clone()
        out = cb(torch.randn(6, 16), torch.randn(6, 16))
        self.assertEqual(out["pcf_quantized"].shape, (6, 16))
        self.assertEqual(out["plm_quantized"].shape, (6, 16))
        self.assertGreater(float(out["pcf_perplexity"]), 0.0)
        self.assertFalse(torch.allclose(before, cb.codebooks))

    def test_shared_ema_codebook_unused_entries_stay_bounded(self):
        torch.manual_seed(0)
        cb = SharedEMACodebook(n_embeddings=16, n_codebook=2, embedding_dim=8)
        initial = cb.codebooks.clone()
        # Feed repeated identical inputs so most codebook entries remain unassigned
        fixed_pcf = torch.ones(4, 8) * 0.5
        fixed_plm = torch.ones(4, 8) * 0.5
        for _ in range(10):
            cb(fixed_pcf, fixed_plm)
        self.assertTrue(torch.isfinite(cb.codebooks).all())
        self.assertLess(float(cb.codebooks.abs().max()), 5.0)
        unused_mask = cb.ema_count <= cb.epsilon
        self.assertTrue(unused_mask.any())
        self.assertTrue(torch.allclose(cb.codebooks[unused_mask], initial[unused_mask]))

    def test_condition_aware_calibration_handles_empty_mask(self):
        cal = ConditionAwareCalibration(pcf_dim=16, plm_dim=32, hidden_dim=16, num_heads=2)
        mask = torch.tensor(
            [
                [True, True, False],
                [False, False, False],
                [True, False, False],
                [True, True, True],
            ]
        )
        out = cal(
            torch.randn(4, 16),
            torch.randn(4, 32),
            torch.randn(4, 16),
            torch.randn(4, 16),
            torch.randn(4, 16),
            torch.randn(4, 16),
            torch.randn(4, 3, 16),
            torch.randn(4, 3, 32),
            mask,
        )
        self.assertTrue(torch.isfinite(out["pcf_recon_loss"]))
        self.assertTrue(torch.isfinite(out["plm_recon_loss"]))

    def test_task_aware_contrastive_loss(self):
        loss_fn = TaskAwareContrastiveLoss(embedding_dim=16)
        a = torch.randn(4, 16, requires_grad=True)
        b = torch.randn(4, 16, requires_grad=True)
        loss = loss_fn(a, b, a.detach() + 0.05, b.detach() + 0.05)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(a.grad)

    def test_staged_training_and_rare_embedding_replacement(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        # Stage 1: Existing UDC forward/backward
        out = self.model(**batch)
        self.assertIn("loss", out)
        out["loss"].backward()

        # Stage 2: Disentangled aligner over per-disease PCF & PLM embeddings
        cond_emb = UDCDisentangledAligner._find_embedding_layer(self.model, "conditions")
        n_codes = cond_emb.num_embeddings
        plm_emb = torch.randn(n_codes, 32)
        drl = self.aligner(
            cond_emb.weight.detach(),
            plm_emb,
            pcf_cond=torch.randn(n_codes, 2, 16),
            plm_cond=torch.randn(n_codes, 2, 32),
            cond_mask=torch.ones(n_codes, 2, dtype=torch.bool),
        )
        self.assertTrue(torch.isfinite(drl["loss"]))
        self.assertTrue(torch.isfinite(drl["vq_to_pcf_loss"]))
        drl["loss"].backward()
        self.assertIsNotNone(self.aligner.vq_to_pcf.weight.grad)
        self.assertGreater(float(self.aligner.vq_to_pcf.weight.grad.abs().sum()), 0.0)

        # Stage 3: Replace rare-disease embeddings in UDC
        rare_idx = [n_codes - 1]
        before_row = cond_emb.weight.data[rare_idx].clone()
        n_updated = self.aligner.replace_rare_embeddings(
            self.model, "conditions", rare_idx, plm_emb[rare_idx], blend_alpha=1.0
        )
        self.assertEqual(n_updated, 1)
        self.assertFalse(torch.allclose(before_row, cond_emb.weight.data[rare_idx]))

    def test_extract_sapbert_embeddings_mocked(self):
        class _FakeTokenizer:
            @classmethod
            def from_pretrained(cls, name):
                return cls()

            def __call__(self, texts, **kwargs):
                class _Batch(dict):
                    def to(self, dev):
                        return self

                return _Batch({"input_ids": torch.ones(len(texts), 4, dtype=torch.long)})

        class _FakeEncoder:
            @classmethod
            def from_pretrained(cls, name):
                return cls()

            def to(self, dev):
                return self

            def eval(self):
                return self

            def __call__(self, **kwargs):
                bsz = kwargs["input_ids"].shape[0]
                return SimpleNamespace(last_hidden_state=torch.ones(bsz, 4, 12))

        fake_tf = SimpleNamespace(AutoTokenizer=_FakeTokenizer, AutoModel=_FakeEncoder)
        with patch.dict(sys.modules, {"transformers": fake_tf}):
            embs = extract_sapbert_embeddings(["sepsis", "heart failure", ""], batch_size=2)
        self.assertEqual(embs.shape, torch.Size([3, 12]))

    def test_task_partition_and_evaluate_helpers(self):
        task = RareDiseaseDiagnosisMIMIC3(eta=0.20)
        split = task.partition_codes(self.samples)
        self.assertEqual(len(split["rare_codes"]), 1)
        label_vocab = self.dataset.output_processors["labels"].label_vocab
        n_cls = len(label_vocab)
        y_true = np.eye(n_cls, dtype=np.float32)
        y_prob = y_true * 0.8 + 0.1
        metrics = task.evaluate_rare_common(
            y_true, y_prob, self.samples, label_vocab, k_values=(2,)
        )
        self.assertIn("rare_acc@2", metrics)
        self.assertIn("common_acc@2", metrics)

        # Unseen vocabulary codes (0 training occurrences) must fall into rare_codes
        vocab_with_unseen = {"A": 0, "B": 1, "C": 2, "D": 3, "UNSEEN": 4}
        train_only = [
            {"labels": ["A", "B"]},
            {"labels": ["A", "B"]},
            {"labels": ["A", "C"]},
            {"labels": ["A", "D"]},
        ]
        split_unseen = task.partition_codes(train_only, vocab=vocab_with_unseen.keys())
        self.assertIn("UNSEEN", split_unseen["rare_codes"])
        self.assertEqual(split_unseen["counts"]["UNSEEN"], 0)
        y_t = np.array([[0, 0, 0, 0, 1]], dtype=np.float32)
        y_p = np.array([[0.9, 0.8, 0.3, 0.2, 0.1]], dtype=np.float32)
        m_unseen = task.evaluate_rare_common(
            y_t, y_p, train_only, vocab_with_unseen, k_values=(2,)
        )
        self.assertEqual(m_unseen["rare_acc@2"], 0.0)
        with self.assertRaises(ValueError):
            RareDiseaseDiagnosisMIMIC3(eta=1.5)

    def test_common_rare_split_and_metrics(self):
        split = split_common_rare_codes(self.samples, label_key="labels", eta=0.20)
        self.assertEqual(len(split["rare_codes"]), 1)
        self.assertTrue(split["rare_codes"].isdisjoint(split["common_codes"]))

        y_true = np.array([[1, 0, 1, 0], [0, 1, 0, 1], [1, 1, 0, 0]])
        y_prob = np.array([[0.9, 0.1, 0.8, 0.2], [0.2, 0.85, 0.1, 0.7], [0.8, 0.75, 0.2, 0.1]])
        rare_mask = np.array([False, False, True, True])
        m = compute_rare_disease_metrics(y_true, y_prob, rare_mask=rare_mask, k_values=(2,))
        self.assertAlmostEqual(m["acc@2"], 1.0, places=5)
        self.assertAlmostEqual(m["pres@2"], 1.0, places=5)
        self.assertGreater(m["auroc"], 0.99)
        self.assertIn("rare_acc@2", m)
        self.assertIn("common_auprc", m)

        # Full-vocabulary top-K ranking ensures rare_acc@K / rare_pres@K are
        # non-trivial even when n_rare <= K (here 2 rare codes, K=2).
        y_nontriv = np.array(
            [
                [0, 0, 0, 0, 1, 1],  # both rare codes true; only 1 lands in full top-2 -> 0.5
                [0, 0, 0, 0, 1, 0],  # 1 rare code true; neither lands in full top-2 -> 0.0
            ],
            dtype=np.float32,
        )
        p_nontriv = np.array(
            [
                [0.95, 0.20, 0.10, 0.05, 0.85, 0.30],  # full top-2 = {0, 4} -> 1/2 rare hit
                [0.95, 0.90, 0.20, 0.10, 0.40, 0.05],  # full top-2 = {0, 1} -> 0/1 rare hit
            ],
            dtype=np.float32,
        )
        rm_nontriv = np.array([False, False, False, False, True, True])
        m_nt = compute_rare_disease_metrics(
            y_nontriv, p_nontriv, rare_mask=rm_nontriv, k_values=(2,)
        )
        self.assertAlmostEqual(m_nt["rare_acc@2"], 0.25, places=5)
        self.assertAlmostEqual(m_nt["rare_pres@2"], 0.25, places=5)

    def test_mimic3_mimic4_eicu_tasks(self):
        m3_patient = _DummyPatient(
            "p1",
            {
                "admissions": [SimpleNamespace(hadm_id="1"), SimpleNamespace(hadm_id="2")],
                "diagnoses_icd": [
                    SimpleNamespace(hadm_id="1", icd9_code="401.9"),
                    SimpleNamespace(hadm_id="2", icd9_code="428.0"),
                ],
                "procedures_icd": [SimpleNamespace(hadm_id="1", icd9_code="38.93")],
                "prescriptions": [SimpleNamespace(hadm_id="1", ndc="0001")],
            },
        )
        s3 = RareDiseaseDiagnosisMIMIC3(eta=0.20)(m3_patient)
        self.assertEqual(len(s3), 1)
        self.assertEqual(s3[0]["labels"], ["428.0"])

        m4_patient = _DummyPatient(
            "p2",
            {
                "admissions": [SimpleNamespace(hadm_id="10"), SimpleNamespace(hadm_id="20")],
                "diagnoses_icd": [
                    SimpleNamespace(hadm_id="10", icd_code="I10"),
                    SimpleNamespace(hadm_id="20", icd_code="I50"),
                ],
                "procedures_icd": [SimpleNamespace(hadm_id="10", icd_code="02HV")],
                "prescriptions": [SimpleNamespace(hadm_id="10", ndc="0002")],
            },
        )
        s4 = RareDiseaseDiagnosisMIMIC4(eta=0.20)(m4_patient)
        self.assertEqual(len(s4), 1)
        self.assertEqual(s4[0]["labels"], ["I50"])

        eicu_patient = _DummyPatient(
            "p3",
            {
                "patient": [
                    SimpleNamespace(patientunitstayid="100"),
                    SimpleNamespace(patientunitstayid="200"),
                ],
                "diagnosis": [
                    SimpleNamespace(patientunitstayid="100", icd9code="401.9"),
                    SimpleNamespace(patientunitstayid="200", icd9code="584.9"),
                ],
                "treatment": [SimpleNamespace(patientunitstayid="100", treatmentstring="vent")],
                "medication": [SimpleNamespace(patientunitstayid="100", drugname="furosemide")],
            },
        )
        se = RareDiseaseDiagnosisEICU(eta=0.20)(eicu_patient)
        self.assertEqual(len(se), 1)
        self.assertEqual(se[0]["labels"], ["584.9"])

        self.assertEqual(RareDiseaseDrugRecommendationMIMIC3(eta=0.20).eta, 0.20)
        self.assertEqual(RareDiseaseDrugRecommendationMIMIC4(eta=0.20).eta, 0.20)
        self.assertEqual(RareDiseaseDrugRecommendationEICU(eta=0.20).eta, 0.20)

    def test_mimic4_icd_version_filter(self):
        m4_mixed = _DummyPatient(
            "p_v10",
            {
                "admissions": [SimpleNamespace(hadm_id="1"), SimpleNamespace(hadm_id="2")],
                "diagnoses_icd": [
                    SimpleNamespace(hadm_id="1", icd_code="4019", icd_version=9),
                    SimpleNamespace(hadm_id="1", icd_code="I10", icd_version=10),
                    SimpleNamespace(hadm_id="1", icd_code="NOVERSION", icd_version=None),
                    SimpleNamespace(hadm_id="2", icd_code="4280", icd_version=9),
                    SimpleNamespace(hadm_id="2", icd_code="I50", icd_version=10),
                ],
                "procedures_icd": [
                    SimpleNamespace(hadm_id="1", icd_code="3893", icd_version=9),
                    SimpleNamespace(hadm_id="1", icd_code="02HV", icd_version=10),
                ],
                "prescriptions": [SimpleNamespace(hadm_id="1", ndc="0001")],
            },
        )
        samples = RareDiseaseDiagnosisMIMIC4(eta=0.20, icd_version=10)(m4_mixed)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["conditions"], ["I10", "NOVERSION"])
        self.assertEqual(samples[0]["procedures"], ["02HV"])
        self.assertEqual(samples[0]["labels"], ["I50"])

    def test_eicu_comma_separated_icd9code_splitting(self):
        eicu_multi = _DummyPatient(
            "p_eicu_multi",
            {
                "patient": [
                    SimpleNamespace(patientunitstayid="10"),
                    SimpleNamespace(patientunitstayid="20"),
                ],
                "diagnosis": [
                    SimpleNamespace(patientunitstayid="10", icd9code="038.9, A41.9"),
                    SimpleNamespace(patientunitstayid="10", icd9code="401.9, 250.00"),
                    SimpleNamespace(patientunitstayid="20", icd9code="I10, E11.9"),
                ],
                "treatment": [SimpleNamespace(patientunitstayid="10", treatmentstring="vent")],
                "medication": [SimpleNamespace(patientunitstayid="10", drugname="heparin")],
            },
        )
        samples = RareDiseaseDiagnosisEICU(eta=0.20)(eicu_multi)
        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0]["conditions"], ["038.9", "401.9", "250.00"])
        self.assertEqual(samples[0]["labels"], ["I10", "E11.9"])

    def test_eicu_out_of_order_stays_chronological(self):
        """Verifies out-of-order eICU stays are sorted chronologically."""
        eicu_unordered = _DummyPatient(
            "p_eicu_order",
            {
                "patient": [
                    SimpleNamespace(
                        patientunitstayid="300",
                        hospitaldischargeyear=2015,
                        patienthealthsystemstayid=20,
                        unitvisitnumber=2,
                    ),
                    SimpleNamespace(
                        patientunitstayid="100",
                        hospitaldischargeyear=2014,
                        patienthealthsystemstayid=10,
                        unitvisitnumber=1,
                    ),
                    SimpleNamespace(
                        patientunitstayid="200",
                        hospitaldischargeyear=2015,
                        patienthealthsystemstayid=20,
                        unitvisitnumber=1,
                    ),
                ],
                "diagnosis": [
                    SimpleNamespace(patientunitstayid="100", icd9code="401.9"),
                    SimpleNamespace(patientunitstayid="200", icd9code="428.0"),
                    SimpleNamespace(patientunitstayid="300", icd9code="584.9"),
                ],
                "treatment": [
                    SimpleNamespace(patientunitstayid="100", treatmentstring="t1"),
                    SimpleNamespace(patientunitstayid="200", treatmentstring="t2"),
                ],
                "medication": [
                    SimpleNamespace(patientunitstayid="100", drugname="d1"),
                    SimpleNamespace(patientunitstayid="200", drugname="d2"),
                ],
            },
        )
        samples = RareDiseaseDiagnosisEICU(eta=0.20)(eicu_unordered)
        self.assertEqual(len(samples), 2)
        self.assertEqual(samples[0]["visit_id"], "100")
        self.assertEqual(samples[0]["conditions"], ["401.9"])
        self.assertEqual(samples[0]["labels"], ["428.0"])
        self.assertEqual(samples[1]["visit_id"], "200")
        self.assertEqual(samples[1]["conditions"], ["401.9", "428.0"])
        self.assertEqual(samples[1]["labels"], ["584.9"])

    def test_drug_recommendation_subclass_partition_and_evaluate(self):
        """Verifies partition_codes and evaluate_rare_common on drug subclasses."""
        drug_samples = [
            {"drugs": ["D1", "D2"]},
            {"drugs": ["D1", "D2"]},
            {"drugs": ["D1", "D3"]},
            {"drugs": ["D1", "D4"]},
            {"drugs": ["D1", "D5"]},
        ]
        task = RareDiseaseDrugRecommendationMIMIC4(eta=0.20)
        split = task.partition_codes(drug_samples)
        self.assertEqual(len(split["rare_codes"]), 1)
        vocab = {"D1": 0, "D2": 1, "D3": 2, "D4": 3, "D5": 4}
        y_true = np.eye(5, dtype=np.float32)
        y_prob = y_true * 0.8 + 0.1
        metrics = task.evaluate_rare_common(
            y_true, y_prob, drug_samples, vocab, k_values=(2,)
        )
        self.assertIn("rare_acc@2", metrics)
        self.assertIn("common_acc@2", metrics)


if __name__ == "__main__":
    unittest.main()
