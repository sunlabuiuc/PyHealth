"""Unit tests for the SIReNs representative-note model.

All tests run offline on synthetic notes: the encoder is a one-layer BERT
with random weights built from a tiny vocabulary written to a temporary
directory, so the whole file runs in well under a second.
"""

import math
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import SIReNs

WORDS = [
    "chest", "pain", "troponin", "stent", "knee", "fracture", "cast",
    "fall", "fever", "cough", "discharged", "home", "stable",
]
NOTES = [
    ("chest pain troponin stent", 1),
    ("chest pain stent discharged home", 1),
    ("knee fracture cast", 0),
    ("fall knee fracture discharged stable", 0),
]
HIDDEN = 8


def _make_dataset(output_schema=None):
    samples = [
        {"patient_id": f"p{i}", "note": text, "cohort": label}
        for i, (text, label) in enumerate(NOTES)
    ]
    if output_schema is None:
        output_schema = {"cohort": "binary"}
    return create_sample_dataset(
        samples=samples,
        input_schema={"note": "text"},
        output_schema=output_schema,
        dataset_name="test_sirens",
        in_memory=True,
    )


class SIReNsTestCase(unittest.TestCase):
    """Builds a tiny offline encoder, tokenizer and dataset once."""

    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.mkdtemp()
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + WORDS
        vocab_file = Path(cls.tmpdir) / "vocab.txt"
        vocab_file.write_text("\n".join(vocab))
        cls.tokenizer = BertTokenizerFast(vocab_file=str(vocab_file))
        cls.config = BertConfig(
            vocab_size=len(vocab),
            hidden_size=HIDDEN,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=16,
            max_position_embeddings=32,
        )
        cls.dataset = _make_dataset()

    @classmethod
    def tearDownClass(cls):
        cls.dataset.close()
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def model(self, **kwargs):
        torch.manual_seed(0)
        encoder = BertModel(self.config, add_pooling_layer=False)
        return SIReNs(
            self.dataset, encoder=encoder, tokenizer=self.tokenizer, **kwargs
        )

    def separable_embeddings(self):
        """Six vectors: cohort A near +1, cohort B near -1."""
        torch.manual_seed(1)
        a = 1.0 + 0.1 * torch.randn(3, HIDDEN)
        b = -1.0 + 0.1 * torch.randn(3, HIDDEN)
        return torch.cat([a, b]), torch.tensor([1, 1, 1, 0, 0, 0])


class TestInit(SIReNsTestCase):
    def test_defaults(self):
        model = self.model()
        self.assertEqual(model.scorer, "mean_diff")
        self.assertEqual(model.hidden_dim, HIDDEN)
        self.assertEqual(model.max_length, 32)  # capped at the encoder limit
        self.assertFalse(bool(model.is_fitted))

    def test_frozen_encoder_has_no_trainable_weights(self):
        model = self.model()
        self.assertFalse(any(p.requires_grad for p in model.encoder.parameters()))
        model = self.model(freeze_encoder=False)
        self.assertTrue(all(p.requires_grad for p in model.encoder.parameters()))

    def test_rejects_bad_arguments(self):
        with self.assertRaises(ValueError):
            self.model(scorer="cosine")
        with self.assertRaises(ValueError):
            self.model(max_chunks=0)
        with self.assertRaises(ValueError):
            self.model(max_length=2)
        with self.assertRaises(ValueError):
            self.model(l2_weight=-1.0)
        with self.assertRaises(ValueError):
            SIReNs(self.dataset, encoder=BertModel(self.config))

    def test_rejects_non_binary_label(self):
        dataset = _make_dataset({"cohort": "multiclass"})
        try:
            with self.assertRaises(ValueError):
                SIReNs(
                    dataset,
                    encoder=BertModel(self.config),
                    tokenizer=self.tokenizer,
                )
        finally:
            dataset.close()


class TestEncode(SIReNsTestCase):
    def test_shape(self):
        out = self.model().encode([text for text, _ in NOTES])
        self.assertEqual(out.shape, (len(NOTES), HIDDEN))
        self.assertTrue(torch.isfinite(out).all())

    def test_empty_input(self):
        self.assertEqual(self.model().encode([]).shape, (0, HIDDEN))

    def test_padding_does_not_change_vectors(self):
        model = self.model()
        alone = model.encode(["knee fracture"])
        batched = model.encode(["knee fracture", "chest pain troponin stent fall"])
        torch.testing.assert_close(alone[0], batched[0], atol=1e-5, rtol=1e-5)

    def test_chunked_pooling_reads_the_whole_note(self):
        long_note = " ".join(WORDS * 4)  # 52 words, several 8-token windows
        truncated = self.model(max_length=8).encode([long_note])
        whole = self.model(max_length=8, max_chunks=None).encode([long_note])
        two = self.model(max_length=8, max_chunks=2).encode([long_note])
        self.assertEqual(whole.shape, (1, HIDDEN))
        self.assertFalse(torch.allclose(truncated, whole))
        self.assertFalse(torch.allclose(two, whole))


class TestFitAndScore(SIReNsTestCase):
    def test_mean_diff_centroids_and_ranking(self):
        emb, labels = self.separable_embeddings()
        model = self.model().fit(emb, labels)
        torch.testing.assert_close(model.mu_a, emb[:3].mean(0))
        torch.testing.assert_close(model.mu_b, emb[3:].mean(0))
        scores = model.score(emb)
        self.assertTrue((scores[:3] > 0).all() and (scores[3:] < 0).all())
        self.assertAlmostEqual(scores.std().item(), 1.0, places=4)

    def test_probe_separates_cohorts(self):
        emb, labels = self.separable_embeddings()
        model = self.model(scorer="probe").fit(emb, labels)
        scores = model.score(emb)
        self.assertTrue((scores[:3] > 0).all() and (scores[3:] < 0).all())

    def test_mean_diff_needs_fit(self):
        with self.assertRaises(RuntimeError):
            self.model().score(torch.zeros(2, HIDDEN))

    def test_fit_rejects_bad_inputs(self):
        model = self.model()
        emb, labels = self.separable_embeddings()
        with self.assertRaises(ValueError):
            model.fit(emb, torch.ones(6))  # one cohort only
        with self.assertRaises(ValueError):
            model.fit(emb[:, :3], labels)  # wrong width
        with self.assertRaises(ValueError):
            model.fit(emb, labels[:4])  # length mismatch


class TestForward(SIReNsTestCase):
    def batch(self):
        loader = get_dataloader(self.dataset, batch_size=4, shuffle=False)
        return next(iter(loader))

    def test_output_keys_and_shapes(self):
        model = self.model(scorer="probe")
        out = model(**self.batch())
        self.assertEqual(set(out), {"loss", "y_prob", "y_true", "logit"})
        self.assertEqual(out["logit"].shape, (4, 1))
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertEqual(out["y_true"].shape, (4, 1))
        self.assertEqual(out["loss"].dim(), 0)
        self.assertTrue(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all())

    def test_without_labels(self):
        batch = self.batch()
        batch.pop("cohort")
        out = self.model(scorer="probe")(**batch)
        self.assertEqual(set(out), {"y_prob", "logit"})

    def test_gradients_reach_the_probe_only_when_frozen(self):
        model = self.model(scorer="probe")
        model(**self.batch())["loss"].backward()
        self.assertIsNotNone(model.probe.weight.grad)
        self.assertTrue(all(p.grad is None for p in model.encoder.parameters()))

    def test_gradients_reach_an_unfrozen_encoder(self):
        model = self.model(scorer="probe", freeze_encoder=False)
        model(**self.batch())["loss"].backward()
        grads = [p.grad for p in model.encoder.parameters() if p.grad is not None]
        self.assertTrue(grads)

    def test_mean_diff_after_fit(self):
        model = self.model()
        batch = self.batch()
        model.fit(model.encode(batch["note"]), batch["cohort"])
        out = model(**batch)
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()
        self.assertIsNotNone(model.scale.grad)


class TestSelection(SIReNsTestCase):
    def test_select_representative(self):
        scores = torch.tensor([0.2, 3.0, -1.0, 1.5, -2.0, 0.0])
        top, bottom = SIReNs.select_representative(scores, k=2)
        self.assertEqual(top, [1, 3])
        self.assertEqual(bottom, [4, 2])

    def test_select_representative_caps_k(self):
        top, bottom = SIReNs.select_representative(torch.arange(5.0), k=10)
        self.assertEqual(len(top), 2)
        self.assertEqual(len(bottom), 2)
        self.assertFalse(set(top) & set(bottom))

    def test_select_representative_rejects_bad_k(self):
        with self.assertRaises(ValueError):
            SIReNs.select_representative(torch.arange(4.0), k=0)

    def test_select_random(self):
        labels = torch.tensor([1, 0, 1, 0, 1, 0])
        top, bottom = SIReNs.select_random(labels, k=2, seed=3)
        self.assertTrue(all(labels[i] == 1 for i in top))
        self.assertTrue(all(labels[i] == 0 for i in bottom))
        self.assertEqual((top, bottom), SIReNs.select_random(labels, k=2, seed=3))

    def test_evidence_contrast(self):
        feature = torch.tensor([1, 1, 0, 0])
        self.assertEqual(SIReNs.evidence_contrast(feature, [0, 1], [2, 3]), 1.0)
        self.assertEqual(SIReNs.evidence_contrast(feature, [2], [0]), -1.0)
        self.assertTrue(math.isnan(SIReNs.evidence_contrast(feature, [], [0])))

    def test_build_explanation_prompt(self):
        prompt = SIReNs.build_explanation_prompt(
            ["chest  pain\nstent", "x" * 50], ["knee fracture"], max_chars=20
        )
        self.assertIn("[A1] chest pain stent\n", prompt)
        self.assertIn("[A2] " + "x" * 20 + " ...", prompt)
        self.assertIn("[B1] knee fracture", prompt)
        self.assertIn("Group A", prompt)


if __name__ == "__main__":
    unittest.main()
