import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import RecurrentPromptGenerator, RePrompT


class TestRePrompT(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": ["I50", "N18", "E11"],
                "labs": [[1.2, 0.8], [1.4, 0.9]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": ["J06", "R51"],
                "labs": [[0.2, 0.3], [0.25, 0.35]],
                "label": 0,
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"conditions": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_reprompt",
        )
        self.model = RePrompT(
            dataset=self.dataset,
            embedding_dim=32,
            hidden_dim=32,
            num_prompts=4,
            num_heads=4,
            dropout=0.0,
        )

    def test_initialization_and_prompt_generator(self):
        gen = RecurrentPromptGenerator(input_dim=16, prompt_dim=16, num_prompts=4)
        out = gen(torch.randn(2, 5, 16))
        self.assertEqual(out.shape, torch.Size([2, 4, 16]))
        self.assertEqual(self.model.num_prompts, 4)
        self.assertFalse(self.model.freeze_backbone)

    def test_frozen_backbone_option(self):
        frozen_model = RePrompT(
            dataset=self.dataset,
            embedding_dim=16,
            hidden_dim=16,
            num_prompts=4,
            num_heads=4,
            freeze_backbone=True,
        )
        self.assertTrue(all(not p.requires_grad for p in frozen_model.backbone.parameters()))
        self.assertTrue(all(p.requires_grad for p in frozen_model.prompt_gen.parameters()))
        batch = next(iter(get_dataloader(self.dataset, batch_size=2, shuffle=False)))
        out = frozen_model(**batch)
        out["loss"].backward()
        self.assertIsNotNone(frozen_model.prompt_gen.base_prompts.grad)

    def test_forward_backward_loss_probs_and_interpretability(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("y_prob", out)
        self.assertIn("y_true", out)
        self.assertEqual(out["embed"].shape, torch.Size([2, 32]))
        self.assertEqual(out["y_prob"].shape, torch.Size([2, 1]))
        self.assertTrue(torch.all((out["y_prob"] >= 0.0) & (out["y_prob"] <= 1.0)))
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()

        self.model.eval()
        with torch.no_grad():
            o1 = self.model(**batch, embed=True)
            embs = self.model.embedding_model({k: batch[k] for k in self.model.feature_keys})
            o2 = self.model.forward_from_embedding(**embs, label=batch["label"], embed=True)
            o3 = self.model.forward_from_embedding(
                **{k: (v,) for k, v in embs.items()}, label=batch["label"], embed=True
            )
        self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o1["logit"], o3["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o1["embed"], o2["embed"], atol=1e-5))

    def test_padding_invariance(self):
        self.model.eval()
        c_short = torch.randn(1, 2, 32)
        l_short = torch.randn(1, 2, 32)

        c_pad = torch.zeros(1, 6, 32)
        c_pad[:, :2, :] = c_short
        l_pad = torch.zeros(1, 5, 32)
        l_pad[:, :2, :] = l_short

        with torch.no_grad():
            o_short = self.model.forward_from_embedding(
                conditions=c_short, labs=l_short, embed=True
            )
            o_pad = self.model.forward_from_embedding(
                conditions=c_pad, labs=l_pad, embed=True
            )
        self.assertTrue(torch.allclose(o_short["logit"], o_pad["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o_short["embed"], o_pad["embed"], atol=1e-5))

    def test_end_to_end_forward_padded_tensor_invariance(self):
        var_samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": ["I50", "E11"],
                "labs": [[1.2, 0.8], [1.4, 0.9]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": ["J06", "R51", "N18", "I50"],
                "labs": [[0.2, 0.3], [0.25, 0.35], [0.3, 0.4], [0.35, 0.45], [0.4, 0.5]],
                "label": 0,
            },
        ]
        ds = create_sample_dataset(
            samples=var_samples,
            input_schema={"conditions": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_reprompt_varlen",
        )
        model = RePrompT(
            dataset=ds,
            embedding_dim=16,
            hidden_dim=16,
            num_prompts=4,
            num_heads=4,
            dropout=0.0,
        )
        model.eval()
        single_batch = next(iter(get_dataloader(ds, batch_size=1, shuffle=False)))
        full_batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        with torch.no_grad():
            o_single = model(**single_batch, embed=True)
            o_batched = model(**full_batch, embed=True)
            embs = model.embedding_model({k: full_batch[k] for k in model.feature_keys})
            o_emb = model.forward_from_embedding(**embs, label=full_batch["label"], embed=True)
        self.assertTrue(torch.allclose(o_single["logit"], o_batched["logit"][:1], atol=1e-5))
        self.assertTrue(torch.allclose(o_single["embed"], o_batched["embed"][:1], atol=1e-5))
        self.assertTrue(torch.allclose(o_batched["logit"], o_emb["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o_batched["embed"], o_emb["embed"], atol=1e-5))

    def test_4d_padded_nested_float_invariance_and_5d_deep_nested(self):
        nested_samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "conditions": [["I50", "E11"]],
                "labs": [[[1.2, 0.8], [1.4, 0.9]]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "conditions": [["J06"], ["R51", "N18", "I50"]],
                "labs": [[[0.2, 0.3], [0.22, 0.32]], [[0.25, 0.35], [0.3, 0.4]]],
                "label": 0,
            },
        ]
        ds = create_sample_dataset(
            samples=nested_samples,
            input_schema={"conditions": "nested_sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_reprompt_4d_nested",
        )
        model = RePrompT(
            dataset=ds,
            embedding_dim=16,
            hidden_dim=16,
            num_prompts=4,
            num_heads=4,
            dropout=0.0,
        )
        model.eval()
        single_batch = next(iter(get_dataloader(ds, batch_size=1, shuffle=False)))
        full_batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        with torch.no_grad():
            o_single = model(**single_batch, embed=True)
            o_batched = model(**full_batch, embed=True)
            embs = model.embedding_model({k: full_batch[k] for k in model.feature_keys})
            o_emb = model.forward_from_embedding(**embs, label=full_batch["label"], embed=True)
        self.assertTrue(torch.allclose(o_single["logit"], o_batched["logit"][:1], atol=1e-5))
        self.assertTrue(torch.allclose(o_single["embed"], o_batched["embed"][:1], atol=1e-5))
        self.assertTrue(torch.allclose(o_batched["logit"], o_emb["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o_batched["embed"], o_emb["embed"], atol=1e-5))

        # 5-D deep nested embedding tensor [B, V, G, C, D] reduces cleanly with padding invariance
        c_5d = torch.randn(1, 2, 2, 2, 16)
        c_5d_pad = torch.zeros(1, 4, 3, 3, 16)
        c_5d_pad[:, :2, :2, :2, :] = c_5d
        l_4d = torch.randn(1, 2, 2, 16)
        l_4d_pad = torch.zeros(1, 4, 3, 16)
        l_4d_pad[:, :2, :2, :] = l_4d
        with torch.no_grad():
            o_5d = model.forward_from_embedding(conditions=c_5d, labs=l_4d, embed=True)
            o_5d_pad = model.forward_from_embedding(conditions=c_5d_pad, labs=l_4d_pad, embed=True)
        self.assertTrue(torch.allclose(o_5d["logit"], o_5d_pad["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o_5d["embed"], o_5d_pad["embed"], atol=1e-5))

    def test_2d_static_feature_path(self):
        static_samples = [
            {"patient_id": "p0", "visit_id": "v0", "demographics": [65.0, 1.0], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "demographics": [42.0, 0.0], "label": 0},
        ]
        ds = create_sample_dataset(
            samples=static_samples,
            input_schema={"demographics": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_reprompt_2d_static",
        )
        model = RePrompT(
            dataset=ds,
            embedding_dim=16,
            hidden_dim=16,
            num_prompts=4,
            num_heads=4,
            dropout=0.0,
        )
        model.eval()
        batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        with torch.no_grad():
            out = model(**batch, embed=True)
            embs = model.embedding_model({"demographics": batch["demographics"]})
            out_emb = model.forward_from_embedding(**embs, label=batch["label"], embed=True)
        self.assertEqual(tuple(out["y_prob"].shape), (2, 1))
        self.assertTrue(torch.allclose(out["logit"], out_emb["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(out["embed"], out_emb["embed"], atol=1e-5))


if __name__ == "__main__":
    unittest.main()
