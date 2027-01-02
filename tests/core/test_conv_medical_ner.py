import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import (
    ConvolutionMedicalNer,
    MultiScaleEntityCNN,
    TemporalConvEncoder,
)


class TestConvolutionMedicalNer(unittest.TestCase):
    def setUp(self):
        self.samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "entities": ["sepsis", "hypotension", "lactate_high", "vasopressor"],
                "vitals": [[1.0, 2.0], [1.5, 2.5], [1.2, 2.1]],
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "entities": ["headache", "mild_fever"],
                "vitals": [[0.2, 0.4], [0.3, 0.5], [0.25, 0.45]],
                "label": 0,
            },
            {
                "patient_id": "p2",
                "visit_id": "v2",
                "entities": ["pneumonia", "hypoxia", "intubation"],
                "vitals": [[1.4, 2.8], [1.6, 2.9], [1.5, 2.7]],
                "label": 1,
            },
            {
                "patient_id": "p3",
                "visit_id": "v3",
                "entities": ["stable", "routine_check"],
                "vitals": [[0.1, 0.2], [0.15, 0.25], [0.1, 0.2]],
                "label": 0,
            },
        ]
        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema={"entities": "sequence", "vitals": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test_conv_ner",
        )
        self.model = ConvolutionMedicalNer(
            dataset=self.dataset,
            embedding_dim=32,
            num_filters=16,
            ts_hidden_dim=32,
        )

    def test_submodule_shapes(self):
        cnn = MultiScaleEntityCNN(embedding_dim=16, num_filters=8, kernel_sizes=(1, 3))
        x = torch.randn(2, 5, 16)
        self.assertEqual(cnn(x).shape, torch.Size([2, 16]))

        enc = TemporalConvEncoder(input_dim=16, hidden_dim=16)
        self.assertEqual(enc(x).shape, torch.Size([2, 16]))

    def test_forward_backward_and_embed(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        out = self.model(**batch, embed=True)
        self.assertIn("loss", out)
        self.assertIn("y_prob", out)
        self.assertIn("embed", out)
        self.assertEqual(out["y_prob"].shape[0], 2)
        out["loss"].backward()

    def test_forward_from_embedding_matches_forward(self):
        self.model.eval()
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        with torch.no_grad():
            o1 = self.model(**batch)
            embs = self.model.embedding_model({k: batch[k] for k in self.model.feature_keys})
            o2 = self.model.forward_from_embedding(**embs, label=batch["label"])
            o3 = self.model.forward_from_embedding(
                **{k: (v,) for k, v in embs.items()}, label=batch["label"]
            )
        self.assertTrue(torch.allclose(o1["logit"], o2["logit"], atol=1e-5))
        self.assertTrue(torch.allclose(o1["logit"], o3["logit"], atol=1e-5))

    def test_missing_modality_graceful_handling(self):
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        no_vitals = {k: v for k, v in batch.items() if k != "vitals"}
        out1 = self.model(**no_vitals)
        self.assertEqual(out1["logit"].shape, torch.Size([2, 1]))
        out1["loss"].backward()

        no_entities = {k: v for k, v in batch.items() if k != "entities"}
        out2 = self.model(**no_entities)
        self.assertEqual(out2["logit"].shape, torch.Size([2, 1]))

    def test_multiclass_and_multilabel_modes(self):
        mc_samples = [
            {"patient_id": f"p{i}", "visit_id": f"v{i}", "entities": ["a", "b"], "vitals": [[0.1, 0.2], [0.2, 0.3]], "label": i % 3}
            for i in range(4)
        ]
        mc_ds = create_sample_dataset(
            samples=mc_samples,
            input_schema={"entities": "sequence", "vitals": "tensor"},
            output_schema={"label": "multiclass"},
            dataset_name="test_conv_ner_mc",
        )
        mc_model = ConvolutionMedicalNer(dataset=mc_ds, embedding_dim=16, num_filters=8, ts_hidden_dim=16)
        mc_batch = next(iter(get_dataloader(mc_ds, batch_size=2)))
        mc_out = mc_model(**mc_batch)
        self.assertEqual(mc_out["y_prob"].shape, torch.Size([2, 3]))
        self.assertTrue(torch.allclose(mc_out["y_prob"].sum(dim=-1), torch.ones(2), atol=1e-4))
        mc_out["loss"].backward()

        ml_samples = [
            {"patient_id": "p0", "visit_id": "v0", "entities": ["a", "b"], "vitals": [[0.1, 0.2], [0.2, 0.3]], "label": ["d0", "d1"]},
            {"patient_id": "p1", "visit_id": "v1", "entities": ["b", "c"], "vitals": [[0.3, 0.4], [0.4, 0.5]], "label": ["d1", "d2"]},
            {"patient_id": "p2", "visit_id": "v2", "entities": ["a"], "vitals": [[0.2, 0.1], [0.1, 0.2]], "label": ["d0"]},
        ]
        ml_ds = create_sample_dataset(
            samples=ml_samples,
            input_schema={"entities": "sequence", "vitals": "tensor"},
            output_schema={"label": "multilabel"},
            dataset_name="test_conv_ner_ml",
        )
        ml_model = ConvolutionMedicalNer(dataset=ml_ds, embedding_dim=16, num_filters=8, ts_hidden_dim=16)
        ml_batch = next(iter(get_dataloader(ml_ds, batch_size=2)))
        ml_out = ml_model(**ml_batch)
        self.assertEqual(ml_out["y_prob"].shape, torch.Size([2, 3]))
        ml_out["loss"].backward()

    def test_nested_4d_input_and_padding_invariance(self):
        nested_samples = [
            {"patient_id": "p0", "visit_id": "v0", "codes": [["a", "b"], ["c"]], "label": 1},
            {"patient_id": "p1", "visit_id": "v1", "codes": [["a", "b", "c", "d", "e"], ["b", "c", "d"], ["a"]], "label": 0},
        ]
        ds = create_sample_dataset(
            samples=nested_samples,
            input_schema={"codes": "nested_sequence"},
            output_schema={"label": "binary"},
            dataset_name="test_conv_ner_nested",
        )
        model = ConvolutionMedicalNer(dataset=ds, embedding_dim=16, num_filters=8, ts_hidden_dim=16, dropout=0.0)
        model.eval()
        # Verify nested 4-D embedding is invariant to extra zero-padded codes and visits
        x_base = torch.randn(1, 2, 2, 16)
        x_padded = torch.zeros(1, 4, 5, 16)
        x_padded[:, :2, :2, :] = x_base
        with torch.no_grad():
            o_base = model.forward_from_embedding(codes=x_base)["logit"]
            o_pad = model.forward_from_embedding(codes=x_padded)["logit"]
        self.assertTrue(torch.allclose(o_base, o_pad, atol=1e-5))

    def test_padded_timeseries_invariance(self):
        from datetime import datetime, timedelta

        t0 = datetime(2020, 1, 1)
        ts_samples = [
            {
                "patient_id": "p0",
                "visit_id": "v0",
                "entities": ["sepsis", "fever"],
                "vitals": (
                    [t0 + timedelta(hours=i) for i in range(2)],
                    [[1.0, 2.0], [1.5, 2.5]],
                ),
                "label": 1,
            },
            {
                "patient_id": "p1",
                "visit_id": "v1",
                "entities": ["stable"],
                "vitals": (
                    [t0 + timedelta(hours=i) for i in range(5)],
                    [[0.2, 0.4], [0.3, 0.5], [0.4, 0.6], [0.5, 0.7], [0.6, 0.8]],
                ),
                "label": 0,
            },
        ]
        ds = create_sample_dataset(
            samples=ts_samples,
            input_schema={"entities": "sequence", "vitals": "timeseries"},
            output_schema={"label": "binary"},
            dataset_name="test_conv_ner_ts_pad",
        )
        model = ConvolutionMedicalNer(
            dataset=ds, embedding_dim=16, num_filters=8, ts_hidden_dim=16, dropout=0.0
        )
        model.eval()
        single_batch = next(iter(get_dataloader(ds, batch_size=1, shuffle=False)))
        full_batch = next(iter(get_dataloader(ds, batch_size=2, shuffle=False)))
        with torch.no_grad():
            o_single = model(**single_batch)["logit"]
            o_batched = model(**full_batch)["logit"][:1]
        self.assertTrue(torch.allclose(o_single, o_batched, atol=1e-5))


if __name__ == "__main__":
    unittest.main()
