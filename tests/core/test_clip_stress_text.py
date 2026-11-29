"""Tests for CLIPStress raw-text input, FrozenTextEncoder and zero_shot.

Contributors:
    Brian Zhao (NetID: bnzhao2, bnzhao2@illinois.edu)
    Wanting Mao (NetID: wmao8, wmao8@illinois.edu)
    Aditya Radhakrishnan (NetID: aditya63, aditya63@illinois.edu)

Paper (reproduced):
    Zeyu Yang, Han Yu, Akane Sano. "Contrastive Pretraining for Stress
    Detection with Multimodal Wearable Sensor Data and Surveys." CHIL 2025.
    https://proceedings.mlr.press/v287/yang25a.html

Four synthetic samples with a 4-step, 2-channel series, a 3-feature survey
vector and short raw texts. A fake text encoder (an ``nn.Module`` with a
parameter, to check it is not absorbed into the model) returns fixed random
vectors, and the Hugging Face loaders are patched, so nothing is downloaded.
"""

import unittest
import zlib
from collections.abc import Sequence
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch
from torch import nn

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CLIPStress
from pyhealth.models.clip_stress_utils import FrozenTextEncoder
from pyhealth.trainer import Trainer


class FakeTextEncoder(nn.Module):
    """Maps each text to a fixed random vector seeded by the text."""

    embedding_dim = 5

    def __init__(self) -> None:
        super().__init__()
        self.unused = nn.Linear(2, 2)  # must not become a CLIPStress parameter
        self.calls = 0

    def forward(self, texts: Sequence[str], device: torch.device) -> torch.Tensor:
        """Returns one vector per text."""
        self.calls += 1
        vectors = [
            torch.randn(
                self.embedding_dim,
                generator=torch.Generator().manual_seed(zlib.crc32(t.encode())),
            )
            for t in texts
        ]
        return torch.stack(vectors).to(device)


def _samples() -> list[dict]:
    """Returns four labeled samples with raw text descriptions."""
    generator = torch.Generator().manual_seed(0)
    return [
        {
            "patient_id": f"p{i % 2}",
            "wearable": torch.randn(4, 2, generator=generator).tolist(),
            "survey": torch.randn(3, generator=generator).tolist(),
            "text": f"steps: mean is {i}\nfatigue: {i % 3}",
            "stress": i % 2,
        }
        for i in range(4)
    ]


class TestCLIPStressRawText(unittest.TestCase):
    """CLIPStress trained on a task's raw text field through a text encoder."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = create_sample_dataset(
            samples=_samples(),
            input_schema={"wearable": "tensor", "survey": "tensor", "text": "raw"},
            output_schema={"stress": "binary"},
        )
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=4)))

    def _model(self, **kwargs: Any) -> CLIPStress:
        torch.manual_seed(0)
        config = {
            "signal_key": "wearable",
            "tabular_key": "survey",
            "text_key": "text",
            "hidden_dim": 8,
            "projection_dim": 6,
            "num_layers": 1,
            "num_heads": 2,
            "dropout": 0.0,
            "signal_length": 4,
            "residual_dropout": 0.0,
            "projection_dropout": 0.0,
            "text_encoder": FakeTextEncoder(),
        }
        config.update(kwargs)
        return CLIPStress(self.dataset, **config)

    def test_pretrain_on_raw_text_and_gradients(self) -> None:
        for objective in ("reference_soft", "paper_cosine"):
            model = self._model(objective=objective)
            output = model(**self.batch)
            self.assertEqual(tuple(output["logit"].shape), (4, 4))
            self.assertTrue(torch.isfinite(output["loss"]))
            output["loss"].backward()
            self.assertIsNotNone(model.text_projection.projection.weight.grad)
            self.assertIsNotNone(model.fusion.weight.grad)

    def test_encoder_is_frozen_and_not_saved(self) -> None:
        encoder = FakeTextEncoder()
        model = self._model(text_encoder=encoder)
        model(**self.batch)
        self.assertEqual(encoder.calls, 1)
        names = set(model.state_dict())
        self.assertFalse(any("unused" in n or "text_encoder" in n for n in names))
        self.assertFalse(any(p is encoder.unused.weight for p in model.parameters()))
        self.assertEqual(model.text_projection.input_dim, 5)

    def test_finetune_ignores_text(self) -> None:
        model = self._model(stage="finetune")
        encoder = model.text_encoder
        output = model(**self.batch)
        self.assertEqual(tuple(output["y_prob"].shape), (4, 1))
        self.assertEqual(encoder.calls, 0)

    def test_raw_text_requires_encoder(self) -> None:
        with self.assertRaises(ValueError):
            self._model(text_encoder=None)
        with self.assertRaises(TypeError):
            self._model(text_encoder=3)

    def test_zero_shot_probabilities(self) -> None:
        for objective in ("reference_soft", "paper_cosine"):
            model = self._model(objective=objective).eval()
            probs = model.zero_shot(**self.batch)
            self.assertEqual(tuple(probs.shape), (4, 2))
            torch.testing.assert_close(probs.sum(1), torch.ones(4))
            self.assertFalse(probs.requires_grad)
            three = model.zero_shot(class_texts=["a", "b", "c"], **self.batch)
            self.assertEqual(tuple(three.shape), (4, 3))

    def test_zero_shot_matches_pretraining_similarity(self) -> None:
        model = self._model(objective="paper_cosine").eval()
        texts = ["label: relaxed", "label: stressed"]
        embeddings = model.embed_texts(texts)
        torch.testing.assert_close(
            model.zero_shot(class_texts=texts, **self.batch),
            model.zero_shot(class_embeddings=embeddings, **self.batch),
        )

    def test_trainer_pretrain_step(self) -> None:
        model = self._model()
        before = model.fusion.weight.detach().clone()
        Trainer(model=model, device="cpu", enable_logging=False).train(
            get_dataloader(self.dataset, batch_size=4), epochs=1
        )
        self.assertFalse(torch.equal(before, model.fusion.weight.detach().cpu()))


class TestCLIPStressCachedVectors(unittest.TestCase):
    """zero_shot with precomputed text embeddings and no text encoder."""

    def test_zero_shot_with_class_embeddings(self) -> None:
        torch.manual_seed(0)
        samples = [
            {
                "patient_id": f"p{i}",
                "signal": torch.randn(4, 2),
                "tabular": torch.randn(3),
                "text_embedding": torch.randn(5),
                "label": i % 2,
            }
            for i in range(4)
        ]
        dataset = create_sample_dataset(
            samples,
            {k: "tensor" for k in ("signal", "tabular", "text_embedding")},
            {"label": "binary"},
        )
        batch = next(iter(get_dataloader(dataset, batch_size=4)))
        model = CLIPStress(
            dataset, hidden_dim=8, num_layers=1, num_heads=2, signal_length=4
        ).eval()
        probs = model.zero_shot(class_embeddings=torch.randn(2, 5), **batch)
        self.assertEqual(tuple(probs.shape), (4, 2))
        with self.assertRaises(ValueError):
            model.zero_shot(**batch)  # class texts need a text encoder
        no_text = create_sample_dataset(
            [{k: v for k, v in s.items() if k != "text_embedding"} for s in samples],
            {"signal": "tensor", "tabular": "tensor"},
            {"label": "binary"},
        )
        model = CLIPStress(
            no_text,
            hidden_dim=8,
            num_layers=1,
            num_heads=2,
            signal_length=4,
            stage="finetune",
        )
        with self.assertRaises(ValueError):
            model.zero_shot(class_embeddings=torch.randn(2, 5), **batch)


class TestFrozenTextEncoder(unittest.TestCase):
    """Mask-aware pooling and caching, with patched Hugging Face loaders."""

    def test_pooling_and_cache(self) -> None:
        class Model(nn.Module):
            config = SimpleNamespace(hidden_size=2)

            def __init__(self) -> None:
                super().__init__()
                self.calls = 0

            def forward(self, **tokens: torch.Tensor) -> SimpleNamespace:
                self.calls += 1
                self.frozen = not torch.is_grad_enabled() and not self.training
                hidden = torch.tensor([[[1.0, 3.0], [3.0, 5.0], [999.0, 999.0]]])
                return SimpleNamespace(
                    last_hidden_state=hidden.expand(
                        tokens["attention_mask"].shape[0], -1, -1
                    )
                )

        class Tokens(dict):
            def to(self, device: torch.device) -> "Tokens":
                return self

        def tokenize(texts: Sequence[str], **kwargs: Any) -> Tokens:
            return Tokens(attention_mask=torch.tensor([[1, 1, 0]] * len(texts)))

        model = Model()
        with (
            patch("transformers.AutoModel.from_pretrained", return_value=model),
            patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenize),
        ):
            encoder = FrozenTextEncoder("fake-model")
        self.assertEqual(encoder.embedding_dim, 2)
        cpu = torch.device("cpu")
        first = encoder(["a", "b", "a"], cpu)
        torch.testing.assert_close(first, torch.tensor([[2.0, 4.0]] * 3))
        self.assertTrue(model.frozen)
        self.assertEqual(model.calls, 1)
        encoder(["b", "a"], cpu)
        self.assertEqual(model.calls, 1)  # both cached
        with self.assertRaises(ValueError):
            encoder([], cpu)


if __name__ == "__main__":
    unittest.main()
