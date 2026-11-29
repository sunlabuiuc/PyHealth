"""Tests for the OC-Distill model, on tiny synthetic data.

The text encoder is a randomly initialized one-layer BERT with a 15-word
vocabulary, saved to a temporary directory, so nothing is downloaded and
every test runs in milliseconds.

Paper: *OC-Distill: Ontology-aware Contrastive Learning with Cross-Modal
Distillation for ICU Risk Prediction* (Liang et al., MLHC 2026),
https://arxiv.org/abs/2604.16878

Contributor: Jinyang Jin (NetID: jj39)
"""

import os
import shutil
import tempfile
import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import OCDistill, OCDistillTeacher
from pyhealth.models.oc_distill import (
    VitalsNormalizer,
    VitalsTransformerEncoder,
    augment_vitals,
    code_similarity_matrix,
    ontology_weighted_nt_xent,
    patient_similarity,
)
from pyhealth.trainer import Trainer

# Toy ICD hierarchy: two chapters below the root.
TREE = {
    "4280": ["4280", "428", "390-459.99", "001-999.99"],
    "4281": ["4281", "428", "390-459.99", "001-999.99"],
    "4019": ["4019", "401", "390-459.99", "001-999.99"],
    "5849": ["5849", "584", "580-629.99", "001-999.99"],
}
CODES = [["4280", "5849"], ["4281"], ["4019"], ["5849"], [], ["4280", "4019"]]
T, N_VITALS = 6, 2
SMALL = {"hidden_dim": 16, "n_heads": 2, "n_layers": 1, "max_len": T, "dropout": 0.0}


def _samples(label_key="mortality", n_classes=2):
    samples = []
    for i, codes in enumerate(CODES):
        values = [[60.0 + i + t, 1.0 + 0.1 * i] for t in range(T)]
        masks = [[1.0, float(t % 2)] for t in range(T)]
        samples.append(
            {
                "patient_id": f"p{i}",
                "vitals": [v + m for v, m in zip(values, masks)],
                "notes": "patient stable" if i % 2 else "patient in shock",
                "icd_codes": codes,
                label_key: i % n_classes,
            }
        )
    return samples


def _dataset(label_key="mortality", label_type="binary", n_classes=2):
    return create_sample_dataset(
        samples=_samples(label_key, n_classes),
        input_schema={"vitals": "tensor", "notes": "text", "icd_codes": "sequence"},
        output_schema={label_key: label_type},
    )


def _student(dataset, **kwargs):
    return OCDistill(
        dataset,
        embedding_dim=16,
        proj_dim=8,
        proj_hidden_dim=16,
        **{**SMALL, **kwargs},
    )


class _TinyBertCase(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from transformers import BertConfig, BertModel, BertTokenizer

        cls.tmp = tempfile.mkdtemp()
        words = [
            "[PAD]",
            "[UNK]",
            "[CLS]",
            "[SEP]",
            "[MASK]",
            "patient",
            "stable",
            "in",
            "shock",
            "fever",
            "a",
            "b",
            "c",
            "d",
            "e",
        ]
        vocab = os.path.join(cls.tmp, "vocab.txt")
        with open(vocab, "w") as f:
            f.write("\n".join(words))
        BertTokenizer(vocab).save_pretrained(cls.tmp)
        config = BertConfig(
            vocab_size=len(words),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
            max_position_embeddings=32,
        )
        BertModel(config).save_pretrained(cls.tmp)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def _teacher(self, dataset, **kwargs):
        return OCDistillTeacher(
            dataset,
            text_model_name=self.tmp,
            max_text_length=8,
            **{**SMALL, **kwargs},
        )


class TestBuildingBlocks(unittest.TestCase):
    def test_encoder_output_shape_and_parameter_count(self):
        encoder = VitalsTransformerEncoder(24, hidden_dim=32, n_heads=4, output_dim=8)
        self.assertEqual(encoder(torch.randn(3, 48, 24)).shape, (3, 8))
        # The paper's configuration has about 19.3M parameters with the head.
        paper = VitalsTransformerEncoder(24)
        n = sum(p.numel() for p in paper.parameters())
        self.assertTrue(19.0e6 < n < 19.6e6, n)

    def test_normalizer_uses_observed_values_only(self):
        normalizer = VitalsNormalizer(2)
        series = torch.tensor(
            [[1.0, 100.0, 1.0, 0.0], [3.0, 5.0, 1.0, 1.0], [5.0, 7.0, 1.0, 1.0]]
        )
        normalizer.fit([series])
        torch.testing.assert_close(normalizer.mean, torch.tensor([3.0, 6.0]))
        out = normalizer(series.unsqueeze(0))[0]
        torch.testing.assert_close(out[:, 2:], series[:, 2:])  # masks unchanged
        torch.testing.assert_close(out[1:, 1], torch.tensor([-1.0, 1.0]))

    def test_augment_vitals(self):
        torch.manual_seed(0)
        x = torch.cat([torch.randn(4, 10, 3), torch.ones(4, 10, 3)], dim=-1)
        same = augment_vitals(
            x, 3, jitter_sigma=0.0, time_mask_p=0.0, feature_mask_p=0.0
        )
        torch.testing.assert_close(same, x)
        dropped = augment_vitals(
            x, 3, jitter_sigma=0.0, time_mask_p=0.0, feature_mask_p=1.0
        )
        self.assertEqual(dropped.abs().sum().item(), 0.0)
        timed = augment_vitals(
            x, 3, jitter_sigma=0.0, time_mask_p=1.0, feature_mask_p=0.0
        )
        self.assertEqual(timed.abs().sum().item(), 0.0)
        jittered = augment_vitals(
            x, 3, jitter_sigma=1.0, time_mask_p=0.0, feature_mask_p=0.0
        )
        torch.testing.assert_close(jittered[..., 3:], x[..., 3:])
        self.assertFalse(torch.allclose(jittered[..., :3], x[..., :3]))


class TestContrastiveLoss(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.z1, self.z2 = torch.randn(5, 8), torch.randn(5, 8)

    def test_zero_similarity_is_simclr(self):
        plain = ontology_weighted_nt_xent(self.z1, self.z2)
        weighted = ontology_weighted_nt_xent(
            self.z1, self.z2, similarity=torch.zeros(5, 5), gamma=5.0
        )
        torch.testing.assert_close(plain, weighted)

    def test_matches_reference_formula(self):
        z = torch.nn.functional.normalize(torch.cat([self.z1, self.z2]), dim=1)
        logits = z @ z.T / 0.5
        sim = torch.rand(5, 5)
        weight = (1 - sim).pow(2.0)
        expected = []
        for i in range(10):
            j = (i + 5) % 10
            neg = sum(
                weight[i % 5, k % 5] * logits[i, k].exp()
                for k in range(10)
                if k not in (i, j)
            )
            expected.append(-(logits[i, j] - (logits[i, j].exp() + neg).log()))
        loss = ontology_weighted_nt_xent(self.z1, self.z2, 0.5, sim, 2.0)
        torch.testing.assert_close(loss, torch.stack(expected).mean())

    def test_fully_similar_negatives_are_ignored(self):
        loss = ontology_weighted_nt_xent(
            self.z1, self.z2, similarity=torch.ones(5, 5), gamma=1.0
        )
        self.assertAlmostEqual(loss.item(), 0.0, places=6)

    def test_gradients_flow(self):
        z1 = self.z1.clone().requires_grad_()
        ontology_weighted_nt_xent(z1, self.z2, similarity=torch.rand(5, 5)).backward()
        self.assertTrue(torch.isfinite(z1.grad).all() and z1.grad.abs().sum() > 0)


class TestSimilarity(unittest.TestCase):
    def test_code_similarity(self):
        sim = code_similarity_matrix([None, "4280", "4281", "4019", "5849"], TREE.get)
        # 4280 vs 4281 share {428, 390-459.99} of 4 nodes.
        self.assertAlmostEqual(sim[1, 2].item(), 2 / 4)
        self.assertAlmostEqual(sim[1, 3].item(), 1 / 5)
        self.assertEqual(sim[1, 4].item(), 0.0)
        self.assertEqual(sim[1, 1].item(), 1.0)
        self.assertEqual(sim[0].abs().sum().item(), 0.0)

    def test_patient_similarity_ontology(self):
        vocab = [None, None, "4280", "4281", "4019", "5849"]
        code_sim = code_similarity_matrix(vocab, TREE.get)
        codes = torch.tensor([[2, 5], [3, 0], [0, 0]])
        sim = patient_similarity(codes, "ontology", code_sim)
        # A = {4280, 5849}, B = {4281}: best matches 0.5, 0 and 0.5.
        self.assertAlmostEqual(sim[0, 1].item(), 0.5 * ((0.5 + 0.0) / 2 + 0.5))
        torch.testing.assert_close(sim, sim.T)
        self.assertAlmostEqual(sim[0, 0].item(), 1.0)
        self.assertEqual(sim[2].abs().sum().item(), 0.0)  # no codes

    def test_patient_similarity_flat_and_errors(self):
        codes = torch.tensor([[2, 5], [2, 1], [0, 0]])  # 1 is <unk>: ignored
        sim = patient_similarity(codes, "flat")
        self.assertAlmostEqual(sim[0, 1].item(), 0.5)
        self.assertEqual(sim[2].abs().sum().item(), 0.0)
        with self.assertRaises(ValueError):
            patient_similarity(codes, "ontology")
        with self.assertRaises(ValueError):
            patient_similarity(codes, "cosine")


class TestStudent(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset()
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=6)))

    def test_instantiation(self):
        model = _student(self.dataset)
        self.assertEqual((model.input_dim, model.n_value_channels), (4, 2))
        self.assertEqual(model.head.net[-1].out_features, 1)
        self.assertEqual(model.code_vocabulary()[:2], [None, None])
        self.assertIn("4280", model.code_vocabulary())
        with self.assertRaises(ValueError):
            _student(self.dataset, distill_temperature=0)
        with self.assertRaises(ValueError):
            _student(self.dataset, codes_key="missing")

    def test_forward_shapes_and_backward(self):
        model = _student(self.dataset)
        out = model(**self.batch, embed=True)
        self.assertEqual(out["y_prob"].shape, (6, 1))
        self.assertEqual(out["logit"].shape, (6, 1))
        self.assertEqual(out["embed"].shape, (6, 16))
        self.assertTrue(((out["y_prob"] >= 0) & (out["y_prob"] <= 1)).all())
        out["loss"].backward()
        self.assertIsNotNone(model.encoder.input_proj.weight.grad)
        self.assertIsNone(model.projector.net[0].weight.grad)  # pretraining only

    def test_forward_without_labels(self):
        model = _student(self.dataset)
        batch = {k: v for k, v in self.batch.items() if k != "mortality"}
        self.assertNotIn("loss", model(**batch))

    def test_pos_weight(self):
        model = _student(self.dataset, pos_weight=3.0)
        logits = torch.zeros(2, 1)
        y = torch.tensor([[1.0], [0.0]])
        expected = (
            3.0 * torch.log(torch.tensor(2.0)) + torch.log(torch.tensor(2.0))
        ) / 2
        torch.testing.assert_close(model._hard_loss(logits, y), expected)

    def test_multiclass(self):
        dataset = _dataset("los", "multiclass", n_classes=3)
        model = _student(dataset)
        batch = next(iter(get_dataloader(dataset, batch_size=6)))
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (6, 3))
        torch.testing.assert_close(out["y_prob"].sum(1), torch.ones(6))
        out["loss"].backward()

    def test_pretrain_methods(self):
        loader = get_dataloader(self.dataset, batch_size=3, shuffle=True, seed=0)
        for method in ("ontology", "flat", "none"):
            model = _student(self.dataset)
            before = model.encoder.input_proj.weight.detach().clone()
            history = model.pretrain(
                loader,
                epochs=2,
                similarity=method,
                code_paths=TREE.get,
                verbose=False,
            )
            self.assertEqual(len(history), 2)
            self.assertTrue(all(torch.isfinite(torch.tensor(history))))
            self.assertFalse(torch.equal(before, model.encoder.input_proj.weight))
            self.assertFalse(model.training)
        with self.assertRaises(ValueError):
            model.pretrain(loader, epochs=1, similarity="cosine")


class TestTeacherAndDistillation(_TinyBertCase):
    def setUp(self):
        torch.manual_seed(0)
        self.dataset = _dataset()
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=6)))

    def test_teacher_forward_and_gradients(self):
        teacher = self._teacher(self.dataset)
        out = teacher(**self.batch, embed=True)
        self.assertEqual(out["y_prob"].shape, (6, 1))
        self.assertEqual(out["embed"].shape, (6, 16))
        out["loss"].backward()
        bert = teacher.text_encoder.model.embeddings.word_embeddings.weight
        self.assertIsNotNone(bert.grad)  # fine-tuned end to end
        self.assertIsNotNone(teacher.vitals_encoder.input_proj.weight.grad)

    def test_long_notes_are_chunked(self):
        teacher = self._teacher(self.dataset, max_text_chunks=2)
        long_note = " ".join(["fever"] * 50)
        self.assertEqual(teacher.text_encoder([long_note, ""]).shape, (2, 16))

    def test_distillation_loss_added_in_training_only(self):
        teacher = self._teacher(self.dataset)
        student = _student(self.dataset, lambda_distill=2.0)
        student.set_teacher(teacher)
        student.train()
        self.assertFalse(teacher.training)
        out = student(**self.batch)
        torch.testing.assert_close(
            out["loss"].detach(), out["loss_hard"] + 2.0 * out["loss_distill"]
        )
        out["loss"].backward()
        self.assertTrue(all(p.grad is None for p in teacher.parameters()))
        student.eval()
        self.assertNotIn("loss_distill", student(**self.batch))

    def test_teacher_logits_are_cached_per_sample(self):
        teacher = self._teacher(self.dataset)
        student = _student(self.dataset)
        student.set_teacher(teacher, cache_key="patient_id")
        student.train()
        first = student(**self.batch)["loss_distill"]
        self.assertEqual(len(student._teacher_cache), 6)
        cached = student._teacher_logits(self.batch)
        with torch.no_grad():
            for parameter in teacher.head.parameters():
                parameter.add_(1.0)  # a changed teacher is not re-run
        torch.testing.assert_close(student._teacher_logits(self.batch), cached)
        torch.testing.assert_close(student(**self.batch)["loss_distill"], first)
        self.assertFalse(torch.allclose(teacher(**self.batch)["logit"], cached))
        student.set_teacher(teacher)  # re-attaching clears the cache
        self.assertEqual(student._teacher_cache, {})

    def test_distillation_loss_values(self):
        multiclass = _dataset("los", "multiclass", n_classes=3)
        student = _student(multiclass, distill_temperature=2.0)
        logits = torch.randn(4, 3)
        self.assertAlmostEqual(
            student.distillation_loss(logits, logits).item(), 0.0, places=6
        )
        self.assertGreater(student.distillation_loss(logits, -logits).item(), 0.0)
        binary = _student(self.dataset)
        target = torch.full((2, 1), 0.0)
        expected = torch.nn.functional.binary_cross_entropy_with_logits(
            torch.zeros(2, 1), torch.full((2, 1), 0.5)
        )
        torch.testing.assert_close(binary.distillation_loss(target, target), expected)

    def test_set_teacher_checks_label_size(self):
        teacher = self._teacher(_dataset("los", "multiclass", n_classes=3))
        with self.assertRaises(ValueError):
            _student(self.dataset).set_teacher(teacher)

    def test_trainer_end_to_end(self):
        loader = get_dataloader(self.dataset, batch_size=3, shuffle=True, seed=0)
        teacher = self._teacher(self.dataset)
        Trainer(teacher, enable_logging=False).train(loader, epochs=1)
        student = _student(self.dataset)
        student.pretrain(loader, epochs=1, code_paths=TREE.get, verbose=False)
        student.set_teacher(teacher)
        trainer = Trainer(student, metrics=["roc_auc"], enable_logging=False)
        trainer.train(loader, val_dataloader=loader, epochs=1, monitor="roc_auc")
        scores = trainer.evaluate(loader)
        self.assertIn("roc_auc", scores)


if __name__ == "__main__":
    unittest.main()
