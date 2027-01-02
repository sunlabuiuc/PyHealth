import tempfile
import unittest
from unittest.mock import patch

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import HALO


class TestHALO(unittest.TestCase):
    """Test cases for the HALO synthetic-EHR generator."""

    def setUp(self):
        """Set up a synthetic generative dataset (no labels) and a tiny model."""
        self.samples = [
            {"patient_id": "patient-0", "visits": [["A05B", "A05C"], ["A11D"], ["C129"]]},
            {"patient_id": "patient-1", "visits": [["A05B"], ["A04A", "B035"]]},
            {"patient_id": "patient-2", "visits": [["C129", "A11D"], ["A05C"], ["A04A"]]},
            {"patient_id": "patient-3", "visits": [["B035"], ["A05B", "C129"]]},
        ]

        # Generative task: one nested-sequence input feature, no output labels.
        self.input_schema = {"visits": "nested_multihot"}
        self.output_schema = {}

        self.dataset = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test_halo",
        )

        # Small model; embed_dim must be divisible by n_heads.
        self.model = HALO(
            dataset=self.dataset,
            embed_dim=16,
            n_heads=2,
            n_layers=2,
            n_ctx=8,
            batch_size=2,
            epochs=1,
        )

    def test_model_initialization(self):
        """Vocab sizes are derived from the processor; generation is unconditional."""
        self.assertIsInstance(self.model, HALO)
        self.assertEqual(self.model.feature_keys, ["visits"])
        self.assertEqual(self.model.label_keys, [])

        proc_vocab = self.dataset.input_processors["visits"].vocab_size()
        self.assertEqual(self.model.config.code_vocab_size, proc_vocab)
        self.assertEqual(self.model.config.label_vocab_size, 0)
        self.assertEqual(self.model.config.total_vocab_size, proc_vocab + 3)

    def test_forward_input_format(self):
        """The standard dataloader pads the visit dimension into a 3D tensor."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))
        self.assertIsInstance(batch["visits"], torch.Tensor)
        self.assertEqual(batch["visits"].dim(), 3)  # (B, max_visits, vocab_size)

    def test_encode_truncates_past_context(self):
        """A patient with more visits than n_ctx-2 is cut, not wrapped."""
        many = [{"patient_id": "long", "visits": [["A05B"]] * 20}]
        dataset = create_sample_dataset(
            samples=many + self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test_halo_long",
        )
        model = HALO(
            dataset=dataset,
            embed_dim=16,
            n_heads=2,
            n_layers=2,
            n_ctx=8,
            batch_size=2,
            epochs=1,
        )
        batch = next(iter(get_dataloader(dataset, batch_size=2)))
        ehr, mask = model._encode_visits(batch["visits"])
        self.assertEqual(ehr.shape[1], 8)
        self.assertEqual(mask.shape[1], 7)

    def test_model_forward(self):
        """Forward returns a finite scalar loss and a probability tensor."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        with torch.no_grad():
            ret = self.model(**batch)

        self.assertIn("loss", ret)
        self.assertIn("y_prob", ret)
        self.assertEqual(ret["loss"].dim(), 0)
        self.assertTrue(torch.isfinite(ret["loss"]).all())
        # y_prob: (B, n_ctx - 1, total_vocab_size)
        self.assertEqual(ret["y_prob"].shape[0], 2)
        self.assertEqual(ret["y_prob"].shape[1], self.model.config.n_ctx - 1)
        self.assertEqual(
            ret["y_prob"].shape[2], self.model.config.total_vocab_size
        )

    def test_model_backward(self):
        """Backward populates gradients on model parameters."""
        loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
        batch = next(iter(loader))

        ret = self.model(**batch)
        ret["loss"].backward()

        has_gradient = any(
            param.requires_grad and param.grad is not None
            for param in self.model.parameters()
        )
        self.assertTrue(has_gradient, "No parameters have gradients after backward")

    def test_generate(self):
        """generate() returns the requested number of decoded synthetic patients."""
        synthetic = self.model.generate(num_samples=4, random_sampling=True)

        self.assertEqual(len(synthetic), 4)
        for i, patient in enumerate(synthetic):
            self.assertEqual(patient["patient_id"], f"synthetic_{i}")
            self.assertIsInstance(patient["visits"], list)
            for visit in patient["visits"]:
                self.assertIsInstance(visit, list)
                for code in visit:
                    self.assertIsInstance(code, str)
                    self.assertNotIn(code, ("<pad>", "<unk>"))

    def test_generate_matches_training_layout(self):
        """A model that memorized one patient generates exactly that patient."""
        visits = [["A05B", "A05C"], ["A11D"], ["C129"]]
        dataset = create_sample_dataset(
            samples=[{"patient_id": f"p{i}", "visits": visits} for i in range(4)],
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            dataset_name="test_halo_layout",
        )
        torch.manual_seed(0)
        with tempfile.TemporaryDirectory() as tmp:
            model = HALO(
                dataset=dataset,
                embed_dim=16,
                n_heads=2,
                n_layers=1,
                n_ctx=8,
                batch_size=4,
                epochs=150,
                lr=1e-2,
                save_dir=tmp,
            )
            model.train_model(dataset, device="cpu")
            synthetic = model.generate(2, random_sampling=False, device="cpu")

        for patient in synthetic:
            self.assertEqual([sorted(v) for v in patient["visits"]], visits)

    def test_generate_stops_at_context_limit(self):
        """Without an end token, a patient gets the n_ctx - 2 visits that fit."""

        def sample_one_code(ehr, random_sampling):
            ehr[:, -1, 2] = 1
            return ehr

        with patch.object(self.model.halo_model, "sample", sample_one_code):
            synthetic = self.model.generate(num_samples=1, device="cpu")

        self.assertEqual(len(synthetic[0]["visits"]), self.model.config.n_ctx - 2)

    def _build_model(self, save_dir):
        return HALO(
            dataset=self.dataset,
            embed_dim=16,
            n_heads=2,
            n_layers=2,
            n_ctx=8,
            batch_size=2,
            epochs=1,
            save_dir=save_dir,
        )

    def test_train_and_generate_accept_device_arg(self):
        """train_model/generate accept an explicit device arg (CPU always works)."""
        with tempfile.TemporaryDirectory() as tmp:
            model = self._build_model(tmp)
            model.train_model(self.dataset, device="cpu")
            self.assertEqual(next(model.parameters()).device.type, "cpu")

            synthetic = model.generate(num_samples=2, device="cpu")
            self.assertEqual(len(synthetic), 2)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_train_and_generate_on_cuda(self):
        """When CUDA is available, the device arg moves training/generation to GPU."""
        with tempfile.TemporaryDirectory() as tmp:
            model = self._build_model(tmp)
            model.train_model(self.dataset, device="cuda")
            self.assertTrue(next(model.parameters()).is_cuda)

            # forward should now run on CUDA without an explicit move.
            loader = get_dataloader(self.dataset, batch_size=2, shuffle=False)
            batch = next(iter(loader))
            with torch.no_grad():
                ret = model(**batch)
            self.assertTrue(ret["y_prob"].is_cuda)
            self.assertTrue(torch.isfinite(ret["loss"]).all())

            synthetic = model.generate(num_samples=2, device="cuda")
            self.assertEqual(len(synthetic), 2)


if __name__ == "__main__":
    unittest.main()
