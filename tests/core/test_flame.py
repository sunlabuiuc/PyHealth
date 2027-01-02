import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import FLAME


class TestFLAME(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": ["I10", "E11"],
                "procedures": ["38.93"],
                "drugs": ["metformin", "lisinopril"],
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": ["I50", "J44"],
                "procedures": ["96.71"],
                "drugs": ["furosemide", "albuterol"],
            },
            {
                "patient_id": "p2",
                "visit_id": "v2",
                "conditions": ["E11"],
                "procedures": ["38.93"],
                "drugs": ["metformin"],
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"conditions": "sequence", "procedures": "sequence"},
            output_schema={"drugs": "multilabel"},
            dataset_name="test_flame",
        )
        self.model = FLAME(
            dataset=self.dataset,
            embedding_dim=32,
            hidden_dim=32,
            num_heads=4,
            dropout=0.0,
        )

    def test_multilabel_listwise_forward_backward_and_loss_value(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("listwise_loss", out)
        self.assertIn("embed", out)
        self.assertEqual(out["y_prob"].shape, torch.Size([2, self.model.num_drugs]))
        self.assertEqual(out["embed"].shape, torch.Size([2, 32]))
        self.assertTrue(torch.all((out["y_prob"] >= 0.0) & (out["y_prob"] <= 1.0)))

        # Verify exact ListNet listwise loss computation
        y_true = out["y_true"].float()
        p_true = y_true / y_true.sum(dim=-1, keepdim=True)
        expected_lw = -(p_true * torch.log_softmax(out["logit"], dim=-1)).sum(dim=-1).mean()
        self.assertTrue(torch.allclose(out["listwise_loss"], expected_lw, atol=1e-5))
        out["loss"].backward()

    def test_forward_from_embedding_parity(self):
        self.model.eval()
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            o1 = self.model(**batch, embed=True)
            embs = self.model.embedding_model({k: batch[k] for k in self.model.feature_keys})
            o2 = self.model.forward_from_embedding(**embs, drugs=batch["drugs"], embed=True)
            o3 = self.model.forward_from_embedding(
                **{k: (v,) for k, v in embs.items()}, drugs=batch["drugs"], embed=True
            )
        self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o1["logit"], o3["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o1["embed"], o2["embed"], atol=1e-5))

    def test_padding_invariance(self):
        self.model.eval()
        c_short = torch.randn(1, 2, 32)
        p_short = torch.randn(1, 1, 32)

        c_pad = torch.zeros(1, 6, 32)
        c_pad[:, :2, :] = c_short
        p_pad = torch.zeros(1, 4, 32)
        p_pad[:, :1, :] = p_short

        with torch.no_grad():
            o_short = self.model.forward_from_embedding(
                conditions=c_short, procedures=p_short, embed=True
            )
            o_pad = self.model.forward_from_embedding(
                conditions=c_pad, procedures=p_pad, embed=True
            )
        self.assertTrue(torch.allclose(o_short["logit"], o_pad["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o_short["embed"], o_pad["embed"], atol=1e-5))

    def test_ddi_adj_constructor_and_override(self):
        n = self.model.num_drugs
        ddi = torch.ones(n, n) - torch.eye(n)
        model_ddi = FLAME(
            dataset=self.dataset,
            embedding_dim=32,
            hidden_dim=32,
            num_heads=4,
            ddi_adj=ddi,
            ddi_weight=0.2,
            dropout=0.0,
        )
        model_ddi.eval()
        batch = next(iter(get_dataloader(self.dataset, batch_size=2, shuffle=False)))
        with torch.no_grad():
            out_with = model_ddi(**batch)
            self.assertIn("ddi_loss", out_with)
            self.assertGreater(out_with["ddi_loss"].item(), 0.0)
            out_override = self.model(**batch, ddi_adj=ddi)
            self.assertIn("ddi_loss", out_override)
            self.assertGreater(out_override["ddi_loss"].item(), 0.0)


if __name__ == "__main__":
    unittest.main()
