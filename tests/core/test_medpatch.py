"""Tests for MedPatch (Al Jorf and Shamout, MLHC 2025)."""

import os
import tempfile
import unittest

import torch
from torchvision.models import VisionTransformer
from transformers import BertConfig, BertModel, BertTokenizerFast

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import MedPatch
from pyhealth.models.medpatch import ViTTokens, _expected_calibration_error
from pyhealth.trainer import Trainer

WORDS = ["fever", "cough", "stable", "edema", "effusion", "normal", "worse", "better"]


def _tiny_text(tmp):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", *WORDS]
    path = os.path.join(tmp, "vocab.txt")
    with open(path, "w") as f:
        f.write("\n".join(vocab))
    tokenizer = BertTokenizerFast(vocab_file=path)
    config = BertConfig(
        vocab_size=len(vocab), hidden_size=8, num_hidden_layers=1,
        num_attention_heads=2, intermediate_size=16, max_position_embeddings=32,
    )
    torch.manual_seed(0)
    return BertModel(config).eval(), tokenizer


def _tiny_vit():
    torch.manual_seed(0)
    return VisionTransformer(
        image_size=16, patch_size=8, num_layers=1, num_heads=2,
        hidden_dim=8, mlp_dim=16,
    )


def _samples(n=8, multilabel=False, lengths=None):
    g = torch.Generator().manual_seed(0)
    samples = []
    for i in range(n):
        label = i % 2
        steps = lengths[i] if lengths else 4
        sample = {
            "patient_id": f"p{i}",
            "ehr": (torch.randn(steps, 3, generator=g) + label).tolist(),
            "cxr": (torch.randn(3, 16, 16, generator=g) + label).tolist()
            if i % 3
            else torch.zeros(3, 16, 16).tolist(),
            "cxr_mask": float(i % 3 != 0),
            "radiology": " ".join(WORDS[label * 4: label * 4 + 3]) if i % 4 else "",
            "discharge": " ".join(WORDS[(i % 8):]) or "normal",
        }
        if multilabel:
            sample["phenotypes"] = ["a", "b"] if label else ["c"]
        else:
            sample["mortality"] = label
        samples.append(sample)
    return samples


def _dataset(multilabel=False, keys=("ehr", "cxr", "cxr_mask", "radiology", "discharge"),
             lengths=None):
    schema = {
        "ehr": "tensor", "cxr": "tensor", "cxr_mask": "tensor",
        "radiology": "text", "discharge": "text",
    }
    samples = [
        {k: v for k, v in s.items() if k in keys or k in ("patient_id", "mortality", "phenotypes")}
        for s in _samples(multilabel=multilabel, lengths=lengths)
    ]
    output = (
        {"phenotypes": ("multilabel", {"labels": ["a", "b", "c"]})}
        if multilabel
        else {"mortality": "binary"}
    )
    return create_sample_dataset(
        samples=samples,
        input_schema={k: schema[k] for k in keys},
        output_schema=output,
        dataset_name="medpatch_test",
    )


class TestMedPatch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory()
        cls.encoder, cls.tokenizer = _tiny_text(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()

    def _model(self, dataset, **kwargs):
        torch.manual_seed(0)
        defaults = dict(
            embed_dim=8, text_max_length=8, cxr_encoder=_tiny_vit(),
            text_encoder=self.encoder, tokenizer=self.tokenizer,
        )
        defaults.update(kwargs)
        return MedPatch(dataset, **defaults)

    def _batch(self, dataset, batch_size=8):
        return next(iter(get_dataloader(dataset, batch_size=batch_size, shuffle=False)))

    def test_modalities_follow_the_schema(self):
        self.assertEqual(
            self._model(_dataset()).modalities, ["ehr", "cxr", "radiology", "discharge"]
        )
        ehr_only = self._model(_dataset(keys=("ehr",)))
        self.assertEqual(ehr_only.modalities, ["ehr"])
        self.assertFalse(hasattr(ehr_only, "cxr_encoder"))

    def test_four_stages_with_trainer(self):
        for multilabel in (False, True):
            dataset = _dataset(multilabel=multilabel)
            loader = get_dataloader(dataset, batch_size=4, shuffle=True)
            model = self._model(dataset)
            trainer = Trainer(model=model, enable_logging=False)
            for stage in ("unimodal", "confidence"):
                model.set_stage(stage)
                trainer.train(train_dataloader=loader, epochs=1)
            history = model.calibrate(loader, epochs=2)
            self.assertEqual(set(history), set(model.modalities))
            self.assertTrue(all(len(h) == 3 for h in history.values()))
            model.set_stage("fusion")
            trainer.train(train_dataloader=loader, epochs=1)
            out = model(**self._batch(dataset))
            width = 3 if multilabel else 1
            self.assertEqual(out["y_prob"].shape, (8, width))
            for key in ("high_logit", "low_logit", "missing_logit"):
                self.assertEqual(out[key].shape, (8, width))
            self.assertTrue(torch.isfinite(out["loss"]))

    def test_stage_parameters(self):
        model = self._model(_dataset())

        def trainable(module):
            return any(p.requires_grad for p in module.parameters())

        self.assertTrue(trainable(model.ehr_lstm))
        self.assertFalse(trainable(model.confidence))
        self.assertFalse(trainable(model.high_classifier))
        model.set_stage("confidence")
        self.assertFalse(trainable(model.ehr_lstm))
        self.assertTrue(trainable(model.confidence))
        self.assertFalse(trainable(model.temperature))
        model.set_stage("fusion")
        for trained in (model.unimodal_heads, model.high_proj, model.low_proj,
                        model.high_classifier, model.missingness_classifier):
            self.assertTrue(trainable(trained))
        self.assertTrue(model.late_weights.requires_grad)
        self.assertTrue(model.loss_weights.requires_grad)
        # As in the official code, the encoders train only in the unimodal stage.
        for frozen in (model.ehr_lstm, model.cxr_encoder, model.cxr_proj, model.note_fc,
                       model.confidence, model.temperature):
            self.assertFalse(trainable(frozen))
        self.assertTrue(all(not p.requires_grad for p in self.encoder.parameters()))
        with self.assertRaises(ValueError):
            model.set_stage("pretrain")

    def test_fusion_copies_projections_once(self):
        model = self._model(_dataset())
        model.set_stage("confidence")
        model.set_stage("fusion")
        for m, source in (("cxr", model.cxr_proj), ("radiology", model.note_fc["radiology"])):
            self.assertTrue(torch.equal(model.high_proj[m].weight, source.weight))
            self.assertTrue(torch.equal(model.low_proj[m].weight, source.weight))
        with torch.no_grad():
            model.high_proj["cxr"].weight.add_(1.0)
        model.set_stage("fusion")
        self.assertFalse(torch.equal(model.high_proj["cxr"].weight, model.cxr_proj.weight))

    def test_token_partition_by_threshold(self):
        dataset = _dataset(keys=("ehr",))
        model = self._model(dataset).eval()
        model.set_stage("confidence")
        model.set_stage("fusion")
        batch = self._batch(dataset)
        encoded = model._encode(batch)
        conf = model.confidence["ehr"]
        with torch.no_grad():
            conf.weight.zero_()
            conf.bias.fill_(5.0)  # confidence 0.993 >= 0.75: every token is high
            high_all, low_none = model._joint(encoded)
            conf.bias.fill_(0.0)  # confidence 0.5 < 0.75: every token is low
            high_none, low_all = model._joint(encoded)
        empty = model.high_classifier(torch.zeros(8, 8))
        self.assertTrue(torch.allclose(high_none, empty, atol=1e-6))
        self.assertTrue(torch.allclose(low_none, model.low_classifier(torch.zeros(8, 8)), atol=1e-6))
        mean_tokens = encoded["ehr"]["tokens"].mean(1)
        self.assertTrue(torch.allclose(high_all, model.high_classifier(mean_tokens), atol=1e-5))
        self.assertTrue(torch.allclose(low_all, model.low_classifier(mean_tokens), atol=1e-5))

    def test_missing_modality_does_not_reach_the_prediction(self):
        dataset = _dataset()
        model = self._model(dataset).eval()
        model.set_stage("confidence")
        model.set_stage("fusion")
        batch = self._batch(dataset)
        missing = batch["cxr_mask"].reshape(-1) == 0
        self.assertTrue(missing.any())
        with torch.no_grad():
            before = model(**batch)["logit"]
            batch["cxr"][missing] = torch.randn_like(batch["cxr"][missing])
            after = model(**batch)["logit"]
        self.assertTrue(torch.allclose(before[missing], after[missing], atol=1e-6))

    def test_padding_does_not_change_predictions(self):
        dataset = _dataset(keys=("ehr", "radiology"), lengths=[2, 5, 3, 4, 2, 5, 3, 4])
        model = self._model(dataset).eval()
        model.set_stage("confidence")
        model.set_stage("fusion")
        alone = next(iter(get_dataloader(dataset, batch_size=1, shuffle=False)))
        paired = self._batch(dataset)
        self.assertEqual(paired["ehr"].shape[1], 5)
        with torch.no_grad():
            self.assertTrue(torch.allclose(
                model(**alone)["logit"][0], model(**paired)["logit"][0], atol=1e-5
            ))

    def test_notes_average_chunks_per_position(self):
        model = self._model(_dataset(keys=("ehr", "radiology")))
        long_note = " ".join(WORDS * 3)  # 24 words, chunks of 8 with [CLS]/[SEP]
        hidden, valid = model._encode_notes([long_note, "", "fever"])
        self.assertEqual(hidden.shape, (3, 8, 8))
        self.assertTrue(valid[0].all())
        self.assertFalse(valid[1].any())
        self.assertEqual(int(valid[2].sum()), 3)
        self.assertTrue(torch.equal(hidden[1], torch.zeros(8, 8)))

    def test_calibration_keeps_the_best_epoch(self):
        dataset = _dataset()
        loader = get_dataloader(dataset, batch_size=4, shuffle=False)
        model = self._model(dataset)
        with self.assertRaises(RuntimeError):
            model.calibrate(loader)
        model.set_stage("confidence")
        confidence = {k: v.clone() for k, v in model.confidence.state_dict().items()}
        history = model.calibrate(loader, epochs=3, lr=0.5)
        self.assertEqual(list(history), model.modalities)
        trainable = {n for n, p in model.named_parameters() if p.requires_grad}
        self.assertEqual(trainable, {n for n, _ in model.confidence.named_parameters(prefix="confidence")})
        for k, v in model.confidence.state_dict().items():
            self.assertTrue(torch.equal(v, confidence[k]))  # only temperatures train
        kept = {k: v.clone() for k, v in model.temperature.items()}
        again = model.calibrate(loader, epochs=0)
        for m in model.modalities:
            self.assertAlmostEqual(again[m][0], min(history[m]), places=5)
            self.assertTrue(torch.equal(model.temperature[m], kept[m]))

    def test_expected_calibration_error(self):
        probs = torch.tensor([[0.9, 0.6], [0.9, 0.6], [0.1, 0.6], [0.1, 0.6]])
        labels = torch.tensor([[1, 1], [0, 1], [0, 0], [0, 0]])
        # Class 0: every decision has confidence 0.9; 3 of 4 are right.
        # Class 1: confidence 0.6; 2 of 4 are right.
        self.assertAlmostEqual(
            float(_expected_calibration_error(probs, labels)), (0.15 + 0.1) / 2, places=6
        )

    def test_vit_tokens(self):
        tokens = ViTTokens(_tiny_vit())(torch.zeros(2, 3, 16, 16))
        self.assertEqual(tokens.shape, (2, 5, 8))

    def test_max_ehr_length(self):
        dataset = _dataset()
        self.assertEqual(self._model(dataset).temperature["ehr"].shape, (4, 1))
        model = self._model(dataset, max_ehr_length=2)
        self.assertEqual(model.temperature["ehr"].shape, (2, 1))
        model.set_stage("confidence")
        logits = model._confidence_logits("ehr", torch.zeros(1, 4, 8))
        self.assertEqual(logits.shape, (1, 4, 1))  # later steps share the last

    def test_validation(self):
        dataset = _dataset()
        with self.assertRaises(ValueError):
            self._model(dataset, confidence_threshold=0.4)
        with self.assertRaises(ValueError):
            self._model(dataset, ehr_key="missing")
        with self.assertRaises(ValueError):
            self._model(dataset, text_encoder=self.encoder, tokenizer=None)


if __name__ == "__main__":
    unittest.main()
