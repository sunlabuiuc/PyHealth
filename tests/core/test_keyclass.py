"""Unit tests for KeyClass weakly-supervised clinical text classifier.

Uses synthetic clinical notes and a tiny locally-saved BertModel in a
temporary directory so all tests run in milliseconds without network access
or real datasets.
"""

import tempfile
import unittest

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
import torch
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import KeyClass
from pyhealth.models.keyclass import (
    aggregate_generative,
    aggregate_majority_vote,
    extract_candidate_keywords,
    is_negated,
)


def _create_tiny_local_bert(save_dir: str) -> str:
    """Creates and saves a tiny BERT encoder + tokenizer locally."""
    vocab_tokens = [
        "[PAD]",
        "[UNK]",
        "[CLS]",
        "[SEP]",
        "chest",
        "pain",
        "and",
        "dyspnea",
        "routine",
        "annual",
        "checkup",
        "normal",
        "radiating",
        "to",
        "arm",
        "healthy",
        "follow",
        "up",
        "cardiac",
        "ischemia",
        "cough",
        "fever",
        "pneumonia",
        "infiltrate",
        "respiratory",
        "other",
        "angina",
        "patient",
        "denies",
        "severe",
        "with",
    ]
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    tok_backend = Tokenizer(WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        model_max_length=64,
    )
    tokenizer.save_pretrained(save_dir)

    config = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        max_position_embeddings=64,
    )
    model = BertModel(config)
    model.save_pretrained(save_dir)
    return save_dir


def _make_dataset(mode: str = "binary"):
    if mode == "binary":
        samples = [
            {
                "patient_id": "p0",
                "text": "severe chest pain and dyspnea",
                "label": 1,
            },
            {
                "patient_id": "p1",
                "text": "routine annual checkup normal",
                "label": 0,
            },
            {
                "patient_id": "p2",
                "text": "chest pain radiating to arm",
                "label": 1,
            },
            {
                "patient_id": "p3",
                "text": "healthy routine follow up",
                "label": 0,
            },
        ]
        output_schema = {"label": "binary"}
    elif mode == "multiclass":
        samples = [
            {
                "patient_id": "p0",
                "text": "chest pain cardiac ischemia",
                "label": "cardiac",
            },
            {
                "patient_id": "p1",
                "text": "cough fever pneumonia infiltrate",
                "label": "respiratory",
            },
            {
                "patient_id": "p2",
                "text": "routine healthy checkup",
                "label": "other",
            },
        ]
        output_schema = {"label": "multiclass"}
    else:
        samples = [
            {
                "patient_id": "p0",
                "text": "chest pain and cough",
                "label": ["cardiac", "respiratory"],
            },
            {
                "patient_id": "p1",
                "text": "cough and fever",
                "label": ["respiratory"],
            },
            {
                "patient_id": "p2",
                "text": "chest pain angina",
                "label": ["cardiac"],
            },
        ]
        output_schema = {"label": "multilabel"}

    return create_sample_dataset(
        samples=samples,
        input_schema={"text": "text"},
        output_schema=output_schema,
        dataset_name=f"test_keyclass_{mode}",
        in_memory=True,
    )


class TestKeyClassHelpers(unittest.TestCase):
    def test_extract_candidate_keywords(self):
        texts = [
            "chest pain and dyspnea",
            "chest pain with hypertension",
            "routine checkup",
        ]
        kws = extract_candidate_keywords(texts, ngram_range=(1, 2), min_freq=2)
        self.assertIn("chest", kws)
        self.assertIn("chest pain", kws)
        self.assertNotIn("routine", kws)

    def test_negation_filter(self):
        neg_text = "Patient denies chest pain today."
        idx_neg = neg_text.lower().index("chest pain")
        self.assertTrue(is_negated(neg_text, idx_neg, window_tokens=5))

        pos_text = "Patient denies fever. Reports chest pain today."
        idx_pos = pos_text.lower().index("chest pain")
        self.assertFalse(is_negated(pos_text, idx_pos, window_tokens=5))

    def test_aggregators_shapes_and_probabilities(self):
        lf_mat = torch.tensor([[0, 0, -1], [1, -1, 1], [-1, -1, -1]])
        mv = aggregate_majority_vote(lf_mat, num_classes=2)
        gen = aggregate_generative(lf_mat, num_classes=2)
        self.assertEqual(mv.shape, (3, 2))
        self.assertEqual(gen.shape, (3, 2))
        torch.testing.assert_close(mv.sum(dim=1), torch.ones(3))
        torch.testing.assert_close(gen.sum(dim=1), torch.ones(3))
        # All-abstain row falls back to uniform.
        torch.testing.assert_close(mv[2], torch.tensor([0.5, 0.5]))

    def test_multilabel_aggregators(self):
        lf_mat = torch.tensor(
            [
                [[1, 1], [-1, -1]],
                [[-1, -1], [1, -1]],
            ]
        )
        mv = aggregate_majority_vote(lf_mat, num_classes=2, multilabel=True)
        gen = aggregate_generative(lf_mat, num_classes=2, multilabel=True)
        self.assertEqual(mv.shape, (2, 2))
        self.assertEqual(gen.shape, (2, 2))
        self.assertTrue((gen >= 0.0).all() and (gen <= 1.0).all())


class TestKeyClassModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.tiny_bert = _create_tiny_local_bert(cls._tmpdir.name)
        cls.ds_binary = _make_dataset("binary")
        cls.ds_multi = _make_dataset("multiclass")
        cls.ds_multilabel = _make_dataset("multilabel")

    @classmethod
    def tearDownClass(cls):
        cls.ds_binary.close()
        cls.ds_multi.close()
        cls.ds_multilabel.close()
        cls._tmpdir.cleanup()

    def test_validation_errors(self):
        with self.assertRaises(ValueError):
            KeyClass(self.ds_binary, model_name=self.tiny_bert, aggregation="bad")
        with self.assertRaises(ValueError):
            KeyClass(self.ds_binary, model_name=self.tiny_bert, pooling="bad")
        with self.assertRaises(ValueError):
            KeyClass(
                self.ds_binary,
                model_name=self.tiny_bert,
                class_descriptions=["only_one"],
            )

    def test_forward_and_gradients_binary(self):
        model = KeyClass(
            self.ds_binary,
            model_name=self.tiny_bert,
            class_descriptions=["normal routine", "cardiac chest pain"],
        )
        out = model(
            text=["chest pain", "routine checkup"],
            label=torch.tensor([[1.0], [0.0]]),
        )
        self.assertEqual(out["logit"].shape, (2, 1))
        self.assertEqual(out["y_prob"].shape, (2, 1))
        self.assertIn("loss", out)
        out["loss"].backward()
        self.assertIsNotNone(model.fc.weight.grad)

    def test_forward_multiclass_and_multilabel(self):
        m_cls = KeyClass(self.ds_multi, model_name=self.tiny_bert)
        out_cls = m_cls(
            text=["chest pain", "cough fever"],
            label=torch.tensor([0, 1]),
        )
        self.assertEqual(out_cls["logit"].shape, (2, 3))
        self.assertEqual(out_cls["y_prob"].shape, (2, 3))

        m_ml = KeyClass(self.ds_multilabel, model_name=self.tiny_bert)
        out_ml = m_ml(
            text=["chest pain and cough"],
            label=torch.tensor([[1.0, 1.0]]),
        )
        self.assertEqual(out_ml["logit"].shape, (1, 2))
        self.assertEqual(out_ml["y_prob"].shape, (1, 2))

    def test_freeze_encoder(self):
        model = KeyClass(
            self.ds_binary,
            model_name=self.tiny_bert,
            freeze_encoder=True,
        )
        self.assertTrue(
            all(not p.requires_grad for p in model.encoder.parameters())
        )
        self.assertTrue(model.fc.weight.requires_grad)

    def test_weak_supervision_pipeline_with_negation(self):
        texts = [
            "severe chest pain and dyspnea",
            "chest pain with angina",
            "routine healthy checkup",
            "denies chest pain, routine checkup",
        ]
        model_no_neg = KeyClass(
            self.ds_binary,
            model_name=self.tiny_bert,
            class_descriptions=["healthy routine", "cardiac chest pain"],
            min_keyword_freq=1,
            top_k_keywords=5,
            use_negation_filter=False,
        )
        model_no_neg.extract_keywords(
            texts, candidate_keywords=["chest pain", "routine"]
        )
        lf_raw = model_no_neg.apply_labeling_functions(
            ["patient denies chest pain"]
        )

        model_neg = KeyClass(
            self.ds_binary,
            model_name=self.tiny_bert,
            class_descriptions=["healthy routine", "cardiac chest pain"],
            min_keyword_freq=1,
            top_k_keywords=5,
            use_negation_filter=True,
        )
        model_neg.labeling_functions_ = model_no_neg.labeling_functions_
        lf_filtered = model_neg.apply_labeling_functions(
            ["patient denies chest pain"]
        )
        self.assertLessEqual(
            int((lf_filtered != -1).sum()), int((lf_raw != -1).sum())
        )

        summary = model_neg.fit_weak_supervision(
            texts,
            epochs=1,
            batch_size=2,
            candidate_keywords=["chest pain", "routine"],
        )
        self.assertEqual(summary["num_samples"], 4)
        self.assertEqual(len(summary["losses"]), 1)
        self.assertEqual(summary["soft_labels"].shape, (4, 2))


if __name__ == "__main__":
    unittest.main()
