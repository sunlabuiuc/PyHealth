import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import ClinicalFusion, GatedModalityFusion


class TestClinicalFusion(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "codes": ["I50", "E11"],
                "notes": ["shortness", "of", "breath", "edema"],
                "labs": [[1.0, 2.0], [1.2, 2.3]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "codes": ["J06"],
                "notes": ["stable", "discharge", "home"],
                "labs": [[0.1, 0.2], [0.2, 0.3]],
                "label": 0,
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"codes": "sequence", "notes": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_clinical_fusion",
        )

    def test_gated_fusion_module(self):
        fusion = GatedModalityFusion(num_modalities=2, hidden_dim=16)
        out = fusion([torch.randn(2, 16), torch.randn(2, 16)])
        self.assertEqual(out.shape, torch.Size([2, 16]))

    def test_all_three_fusion_modes_and_label_processor_outputs(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        for mode in ("early", "late", "gated"):
            model = ClinicalFusion(
                dataset=self.dataset, embedding_dim=24, hidden_dim=24, fusion_mode=mode
            )
            out = model(**batch, embed=True)
            self.assertIn("loss", out)
            self.assertIn("y_prob", out)
            self.assertIn("y_true", out)
            self.assertIn("embed", out)
            self.assertEqual(out["y_prob"].shape, torch.Size([2, 1]))
            self.assertTrue(torch.all((out["y_prob"] >= 0.0) & (out["y_prob"] <= 1.0)))
            self.assertTrue(torch.isfinite(out["loss"]))
            out["loss"].backward()

    def test_forward_from_embedding_keyword_parity(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        for mode in ("early", "late", "gated"):
            model = ClinicalFusion(
                dataset=self.dataset,
                embedding_dim=24,
                hidden_dim=24,
                fusion_mode=mode,
                dropout=0.0,
            )
            model.eval()
            with torch.no_grad():
                o1 = model(**batch, embed=True)
                embs = model.embedding_model({k: batch[k] for k in model.feature_keys})
                o2 = model.forward_from_embedding(**embs, label=batch["label"], embed=True)
            self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))
            self.assertTrue(torch.allclose(o1["embed"], o2["embed"], atol=1e-5))

    def test_padding_invariance_packed_gru(self):
        model = ClinicalFusion(
            dataset=self.dataset,
            embedding_dim=16,
            hidden_dim=16,
            fusion_mode="gated",
            dropout=0.0,
        )
        model.eval()
        codes_short = torch.randn(1, 2, 16)
        notes_short = torch.randn(1, 3, 16)
        labs_short = torch.randn(1, 2, 16)

        codes_pad = torch.zeros(1, 6, 16)
        codes_pad[:, :2, :] = codes_short
        notes_pad = torch.zeros(1, 8, 16)
        notes_pad[:, :3, :] = notes_short
        labs_pad = torch.zeros(1, 5, 16)
        labs_pad[:, :2, :] = labs_short

        with torch.no_grad():
            o_short = model.forward_from_embedding(
                codes=codes_short, notes=notes_short, labs=labs_short
            )["logit"]
            o_pad = model.forward_from_embedding(
                codes=codes_pad, notes=notes_pad, labs=labs_pad
            )["logit"]
        self.assertTrue(torch.allclose(o_short, o_pad, atol=1e-5))

    def test_interior_gap_compaction_packed_gru(self):
        model = ClinicalFusion(
            dataset=self.dataset,
            embedding_dim=16,
            hidden_dim=16,
            fusion_mode="early",
            dropout=0.0,
        )
        model.eval()
        codes_clean = torch.randn(1, 3, 16)
        notes_clean = torch.randn(1, 2, 16)
        labs_clean = torch.randn(1, 2, 16)

        # Insert zero (invalid) interior timesteps between valid timesteps
        codes_gapped = torch.zeros(1, 5, 16)
        codes_gapped[:, 0, :] = codes_clean[:, 0, :]
        codes_gapped[:, 2, :] = codes_clean[:, 1, :]
        codes_gapped[:, 4, :] = codes_clean[:, 2, :]

        notes_gapped = torch.zeros(1, 4, 16)
        notes_gapped[:, 1, :] = notes_clean[:, 0, :]
        notes_gapped[:, 3, :] = notes_clean[:, 1, :]

        labs_gapped = torch.zeros(1, 4, 16)
        labs_gapped[:, 0, :] = labs_clean[:, 0, :]
        labs_gapped[:, 2, :] = labs_clean[:, 1, :]

        with torch.no_grad():
            o_clean = model.forward_from_embedding(
                codes=codes_clean, notes=notes_clean, labs=labs_clean
            )["logit"]
            o_gapped = model.forward_from_embedding(
                codes=codes_gapped, notes=notes_gapped, labs=labs_gapped
            )["logit"]
        self.assertTrue(torch.allclose(o_clean, o_gapped, atol=1e-5))

    def test_unequal_length_continuous_labs_forward_vs_embedding_parity(self):
        var_samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "codes": ["I50", "E11"],
                "notes": ["shortness", "edema"],
                "labs": [[1.0, 2.0], [1.2, 2.3]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "codes": ["J06", "R51", "N18"],
                "notes": ["stable", "discharge", "home", "followup"],
                "labs": [[0.1, 0.2], [0.2, 0.3], [0.3, 0.4], [0.4, 0.5], [0.5, 0.6]],
                "label": 0,
            },
        ]
        ds = create_sample_dataset(
            samples=var_samples,
            input_schema={"codes": "sequence", "notes": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_cf_varlen_labs",
        )
        single_batch = next(iter(get_dataloader(ds, batch_size=1, shuffle=False)))
        full_batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        for mode in ("early", "late", "gated"):
            model = ClinicalFusion(
                dataset=ds,
                embedding_dim=16,
                hidden_dim=16,
                fusion_mode=mode,
                dropout=0.0,
            )
            model.eval()
            with torch.no_grad():
                o_single = model(**single_batch, embed=True)
                o_fwd = model(**full_batch, embed=True)
                embs = model.embedding_model({k: full_batch[k] for k in model.feature_keys})
                o_emb = model.forward_from_embedding(**embs, label=full_batch["label"], embed=True)
            self.assertTrue(torch.allclose(o_fwd["logit"], o_emb["logit"], atol=1e-5))
            self.assertTrue(torch.allclose(o_fwd["embed"], o_emb["embed"], atol=1e-5))
            self.assertTrue(torch.allclose(o_single["logit"], o_emb["logit"][:1], atol=1e-5))

    def test_late_mode_averages_per_modality_logits(self):
        model = ClinicalFusion(
            dataset=self.dataset,
            embedding_dim=16,
            hidden_dim=16,
            fusion_mode="late",
            dropout=0.0,
        )
        model.eval()
        batch = next(iter(get_dataloader(self.dataset, batch_size=2, shuffle=False)))
        with torch.no_grad():
            out = model(**batch)
            embs = model.embedding_model({k: batch[k] for k in model.feature_keys})
            expected_logits = torch.stack(
                [
                    model.modality_heads[k](model._encode_modality(k, embs[k]))
                    for k in model.feature_keys
                ],
                dim=0,
            ).mean(dim=0)
        self.assertTrue(torch.allclose(out["logit"], expected_logits, atol=1e-6))

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            ClinicalFusion(dataset=self.dataset, fusion_mode="invalid")


if __name__ == "__main__":
    unittest.main()
