# Zhaojie Chai (ZhaojieC)
"""Frozen encoder, one training fold and one window per patient."""

import random
import tempfile
import unittest
from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from transformers import BertConfig, BertModel

from pyhealth.benchmarks.vocabulary import task_vocabulary_coverage
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.ehr_fm import HF_EHR_SPECIAL_TOKENS, HFEHRFoundationModel


class Synthetic(torch.nn.Module):
    """Expose padding mistakes without requiring a checkpoint or transformers."""

    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=2)
        self.scale = torch.nn.Parameter(torch.ones(1))
        self.masks = []

    def forward(self, input_ids, attention_mask, position_ids, output_hidden_states):
        self.masks.extend(attention_mask.tolist())
        x = (input_ids * attention_mask * (position_ids + 1)).float().cumsum(
            1
        ) * self.scale
        return SimpleNamespace(
            last_hidden_state=torch.stack([x, position_ids.float()], -1)
        )


@contextmanager
def training_view(approved, fold, cutoff):
    """Open a private cache for one fixed synthetic fold. Use once per fold."""
    if not fold or cutoff is None:
        raise ValueError("missing scope")

    def state(m):
        if (
            m.fm_mode != "frozen"
            or m.training
            or any(x.training for x in m.encoder.modules())
            or any(p.requires_grad for p in m.encoder.parameters())
            or m.cache_dir is not None
            or m.memoize
            or m._memo
            or type(m.encoder) not in (Synthetic, BertModel)
        ):
            raise ValueError("unsafe encoder")

        # Tiny, known CPU fixtures only. Check every named buffer, including
        # nonpersistent ones. Do not retain a second full checkpoint in production.
        def snapshot(tensors):
            return tuple(
                (name, t.dtype, t.shape, t.detach().contiguous().numpy().tobytes())
                for name, t in tensors
            )

        return (
            type(m),
            type(m.encoder),
            type(m.tokenizer),
            vars(m.tokenizer),
            vars(m.encoder.config),
            m.cache_settings(),
            snapshot(m.encoder.named_parameters()),
            snapshot(m.encoder.named_buffers()),
        )

    pin = deepcopy(state(approved))

    def run(m, windows, current_fold):
        if directory is None:
            raise ValueError("expired view")
        windows = tuple(windows)
        if (
            current_fold != fold
            or state(m) != pin
            or any(w["fold"] != fold or w["cutoff"] != cutoff for w in windows)
        ):
            raise ValueError("wrong scope or state")
        stats = task_vocabulary_coverage(
            windows,
            m.tokenizer,
            cutoff_key="cutoff",
            special_ids=range(len(HF_EHR_SPECIAL_TOKENS)),
        )
        old = m.cache_name
        try:
            m.cache_dir, m.cache_name = directory, "fixed-train-view"
            return m.embed_events([w["events"] for w in windows]), stats
        finally:
            m.cache_dir, m.cache_name = None, old

    with tempfile.TemporaryDirectory() as directory:
        try:
            yield run
        finally:
            directory = None


class TestFrozenView(unittest.TestCase):
    def setUp(self):
        # Only the schema is needed. No head fitting or label access in the sweep.
        dataset = create_sample_dataset(
            [{"patient_id": str(i), "events": [], "label": i} for i in (0, 1)],
            input_schema={"events": "raw"},
            output_schema={"label": "binary"},
        )

        self.dataset = dataset

        def fresh():
            return HFEHRFoundationModel(
                dataset,
                backbone=Synthetic(),
                memoize=False,
                max_length=2,
                tokenizer={"tokens": [{"code": c, "type": "code"} for c in "ABC"]},
            ).eval()

        self.fresh = fresh
        self.windows = [
            {
                "fold": "train-a",
                "cutoff": 3,
                "events": [(i, c, None, None) for i, c in enumerate(seq)],
            }
            for seq in ("A?", "AB", "BA", "AB?C")
        ]
        self.run_view = self.enterContext(training_view(fresh(), "train-a", 3))

    def test_seed_fraction(self):
        seen = set()
        for seed in (1, 2):
            order = random.Random(seed).sample(range(4), 4)
            for fraction in (0.5, 1.0):
                ids = sorted(order[: int(4 * fraction)])
                rows = [self.windows[i] for i in ids]
                ref, candidate = self.fresh(), self.fresh()
                expected = ref.embed_events([w["events"] for w in rows])
                with patch("numpy.load", wraps=np.load) as reads:
                    actual, stats = self.run_view(candidate, rows, "train-a")
                self.assertEqual(reads.call_count, len(seen.intersection(ids)))
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                masks = [[0, 1], [1, 1], [1, 1], [1, 1]]
                self.assertEqual(ref.encoder.masks, [masks[i] for i in ids])
                self.assertEqual(
                    candidate.encoder.masks, [masks[i] for i in ids if i not in seen]
                )
                self.assertIsNone(candidate.cache_dir)
                self.assertFalse(candidate._memo)
                seen.update(ids)
                n = sum([2, 2, 2, 4][i] for i in ids)
                hits = sum([1, 2, 2, 3][i] for i in ids)
                self.assertEqual(
                    (stats["events"], stats["mapped_events"], stats["event_coverage"]),
                    (n, hits, hits / n),
                )
                if fraction == 1:
                    self.assertEqual(stats["distinct_coverage"], 3 / 4)
                    self.assertEqual(stats["partially_mapped_codes"], 0)

    def test_tiny_transformer(self):
        """Check reuse and invalidation on a local, randomly initialized BERT."""
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(123)
            conf = BertConfig(
                vocab_size=32,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                max_position_embeddings=8,
            )
            model = HFEHRFoundationModel(
                self.dataset,
                backbone=BertModel(conf),
                memoize=False,
                max_length=2,
                tokenizer={"tokens": [{"code": c, "type": "code"} for c in "ABC"]},
            ).eval()
        warm, altered, buffered = (deepcopy(model) for _ in range(3))
        reference = deepcopy(model).embed_events([w["events"] for w in self.windows])
        with training_view(model, "train-a", 3) as embed:
            cold, _ = embed(model, self.windows[:2], "train-a")
            torch.testing.assert_close(cold, reference[:2], rtol=1e-5, atol=1e-6)
            with patch("numpy.load", wraps=np.load) as reads:
                full, _ = embed(warm, self.windows, "train-a")
            self.assertEqual(reads.call_count, 2)
            torch.testing.assert_close(full, reference, rtol=1e-5, atol=1e-6)
            altered.encoder.embeddings.word_embeddings.weight[1, 0].add_(1)
            buffered.encoder.embeddings.position_ids[0, 0].add_(1)
            with patch("numpy.load", side_effect=AssertionError("stale cache read")):
                for changed in (altered, buffered):
                    with self.assertRaisesRegex(ValueError, "wrong scope or state"):
                        embed(changed, self.windows, "train-a")

    def test_trainable_parameter_rejects_cache(self):
        """Even in evaluation mode a trainable encoder cannot reuse the fold."""
        self.run_view(self.fresh(), self.windows, "train-a")
        candidate = self.fresh()
        candidate.encoder.scale.requires_grad_(True)
        with (
            patch("numpy.load", side_effect=AssertionError("stale cache read")),
            self.assertRaisesRegex(ValueError, "unsafe encoder"),
        ):
            self.run_view(candidate, self.windows, "train-a")
        self.assertEqual(candidate.encoder.masks, [])

    def test_reject_before_read(self):
        self.run_view(self.fresh(), self.windows, "train-a")
        wrong, training = self.fresh(), self.fresh()
        wrong.encoder.scale.fill_(3)
        training.encoder.train()
        changed = self.fresh()
        changed.tokenizer._codes["A"] = 8
        with training_view(self.fresh(), "train-a", 3) as separate:
            cold = self.fresh()
            separate(cold, self.windows, "train-a")
            self.assertEqual(len(cold.encoder.masks), 4)
        with self.assertRaisesRegex(ValueError, "expired"):
            separate(self.fresh(), self.windows, "train-a")
        with patch("numpy.load", side_effect=AssertionError("cache read")):
            for m, rows, fold in [
                (wrong, self.windows, "train-a"),
                (changed, self.windows, "train-a"),
                (training, self.windows, "train-a"),
                (self.fresh(), self.windows, "train-b"),
                (self.fresh(), [dict(self.windows[0], fold="train-b")], "train-a"),
                (self.fresh(), [dict(self.windows[0], cutoff=4)], "train-a"),
                (
                    self.fresh(),
                    [dict(self.windows[0], events=[(4, "A", None, None)])],
                    "train-a",
                ),
            ]:
                with self.assertRaises(ValueError):
                    self.run_view(m, rows, fold)
                self.assertEqual(m.encoder.masks, [])


if __name__ == "__main__":
    unittest.main()
