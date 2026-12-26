# Zhaojie Chai (ZhaojieC)
"""Offline checks for training-only frozen embedding reuse."""

import unittest
from datetime import datetime, timedelta
from unittest.mock import patch

import torch
from transformers import BertConfig, BertModel

from pyhealth.benchmarks import LabelEfficiencySplit
from pyhealth.benchmarks.frozen_reuse import FrozenReuse
from pyhealth.benchmarks.label_efficiency import (
    LABEL_EFFICIENCY_FRACTIONS,
    LABEL_EFFICIENCY_SEEDS,
)
from pyhealth.datasets import create_sample_dataset
from pyhealth.models.clmbr import CLMBR, CLMBRConfig
from pyhealth.models.ehr_fm import HFEHRFoundationModel

T = datetime(2020, 1, 1)


def _model(kind="bert", mode="frozen"):
    dataset = create_sample_dataset(
        [{"patient_id": str(i), "events": [], "label": i} for i in (0, 1)],
        input_schema={"events": "raw"},
        output_schema={"label": "binary"},
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(95)
        codes = [f"DX/{i}" for i in range(21)]
        if kind == "bert":
            config = BertConfig(
                vocab_size=32,
                hidden_size=8,
                num_hidden_layers=1,
                num_attention_heads=2,
                intermediate_size=16,
                max_position_embeddings=8,
            )
            return HFEHRFoundationModel(
                dataset,
                mode=mode,
                backbone=BertModel(config),
                tokenizer={"tokens": [{"code": c, "type": "code"} for c in codes]},
                memoize=False,
                max_length=4,
            ).eval()
        return CLMBR(
            dataset,
            mode=mode,
            random_init=True,
            memoize=False,
            max_length=4,
            config=CLMBRConfig(
                vocab_size=21,
                hidden_size=8,
                intermediate_size=16,
                n_heads=2,
                n_layers=1,
            ),
            dictionary={"vocab": [{"type": "code", "code_string": c} for c in codes]},
        ).eval()


class TestFrozenReuse(unittest.TestCase):
    def setUp(self):
        self.windows = [(f"p{i % 20:02}", str(i), T) for i in range(21)]
        self.rows = [
            {
                "patient_id": p,
                "window_id": k,
                "cutoff": t,
                "events": [(t, f"DX/{k}", None, None)] * (1 + int(k) % 3),
            }
            for p, k, t in self.windows
        ]
        self.state = b"fixed-raw-v1"
        self.split = LabelEfficiencySplit(seed=42, fraction=1.0)
        self.map = {
            p: [j for j, w in enumerate(self.windows) if w[0] == p]
            for p, _, _ in self.windows
        }
        self.indices = tuple(map(int, self.split.split_indices(self.map)[0]))

    def view(self, m, **kw):
        return FrozenReuse(
            m, self.windows, self.rows.__getitem__, lambda: self.state, **kw
        )

    def test_sweep(self):
        for kind in ("bert", "clmbr"):
            with self.subTest(kind=kind):
                self._sweep(kind)

    def _sweep(self, kind):
        model = _model(kind)
        allowed = set()
        reads = []
        calls = []

        def load(i):
            self.assertIn(i, allowed)
            reads.append(i)
            return self.rows[i]

        def count(module, args, kwargs):
            tensor = args[0] if args else kwargs["input_ids"]
            calls.append(len(tensor))

        hook = model.encoder.register_forward_pre_hook(count, with_kwargs=True)
        self.addCleanup(hook.remove)
        reuse = FrozenReuse(model, self.windows, load, lambda: self.state)
        seen = set()
        totals = []
        worst = 0.0
        for seed in (42, 1337):
            for fraction in (0.25, 1.0):
                split = LabelEfficiencySplit(seed=seed, fraction=fraction)
                ids, val, test = split.split_indices(self.map)
                allowed = set(map(int, ids))
                self.assertFalse(allowed.intersection(val) | allowed.intersection(test))
                reads.clear()
                calls.clear()
                batches = list(reuse.training_batches(split, batch_size=5))
                self.assertEqual(reads, list(ids))
                self.assertEqual([i for keys, _ in batches for i in keys], list(ids))
                cold = list(calls)
                self.assertEqual(sum(cold), len(allowed - seen))
                calls.clear()
                for keys, z in batches:
                    # No disk cache or memo. Encode every row directly.
                    timelines = [model.tokenize(self.rows[i]["events"]) for i in keys]
                    with torch.no_grad():
                        uncached = model.encode(timelines)
                    worst = max(worst, (z - uncached).abs().max().item())
                    torch.testing.assert_close(z, uncached, rtol=1e-5, atol=1e-6)
                    self.assertFalse(z.requires_grad)
                self.assertEqual(sum(calls), len(ids))
                totals.append((len(calls), sum(calls), len(cold), sum(cold)))
                seen.update(allowed)
                self.assertEqual(model._memo, {})
        print(
            kind,
            "baseline calls/rows, reuse calls/rows",
            totals,
            "totals",
            tuple(map(sum, zip(*totals))),
            "bytes",
            len(seen) * 8 * 4,
            "max abs",
            worst,
        )
        self.assertLess(sum(t[2] for t in totals), sum(t[0] for t in totals))

    def test_protocol_grid(self):
        """Each official fraction has a different training size here."""
        for kind in ("bert", "clmbr"):
            with self.subTest(kind=kind):
                self._grid(kind)

    def _grid(self, kind):
        model = _model(kind)
        windows = [(f"p{i:03}", str(i), T) for i in range(125)]
        patients = {p: [i] for i, (p, _, _) in enumerate(windows)}
        allowed = set()
        reads = []
        calls = []

        def load(i):
            self.assertIn(i, allowed)
            reads.append(i)
            p, k, t = windows[i]
            codes = (i // 15, 9 + i % 12, i % 15)
            events = [(t, f"DX/{code}", None, None) for code in codes]
            return {"patient_id": p, "window_id": k, "cutoff": t, "events": events}

        def count(module, args, kwargs):
            calls.append(len(args[0] if args else kwargs["input_ids"]))

        hook = model.encoder.register_forward_pre_hook(count, with_kwargs=True)
        self.addCleanup(hook.remove)
        bank = FrozenReuse(model, windows, load, lambda: self.state)
        seen = set()
        fresh = total = 0
        for seed in LABEL_EFFICIENCY_SEEDS:
            previous = set()
            held = None
            for fraction in LABEL_EFFICIENCY_FRACTIONS:
                split = LabelEfficiencySplit(seed=seed, fraction=fraction)
                train, val, test = split.split_indices(patients)
                allowed = set(map(int, train))
                self.assertTrue(previous <= allowed)
                self.assertEqual(len(allowed), round(100 * fraction))
                self.assertFalse(allowed.intersection(val) | allowed.intersection(test))
                if held is not None:
                    self.assertEqual(held, (list(val), list(test)))
                held = (list(val), list(test))
                previous = allowed
                calls.clear()
                reads.clear()
                batches = list(bank.training_batches(split, batch_size=16))
                self.assertEqual(reads, list(train))
                self.assertEqual([i for ids, _ in batches for i in ids], list(train))
                self.assertEqual(sum(calls), len(allowed - seen))
                fresh += sum(calls)
                seen.update(allowed)
                calls.clear()
                for ids, z in batches:
                    inputs = [model.tokenize(load(i)["events"]) for i in ids]
                    with torch.no_grad():
                        direct = model.encode(inputs)
                    torch.testing.assert_close(z, direct, rtol=1e-5, atol=1e-6)
                self.assertEqual(sum(calls), len(train))
                total += sum(calls)
        self.assertEqual(fresh, len(seen))
        self.assertLess(fresh, total)
        print(kind, "full grid rows with and without reuse", fresh, total)

    def test_state(self):
        model = _model()
        view = self.view(model)
        list(view.training_batches(self.split))

        def reject():
            with (
                patch.object(model, "_embed_frozen", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                list(view.training_batches(self.split))

        self.state = b"refitted"
        reject()
        self.state = b"fixed-raw-v1"
        model.encoder.train()
        reject()
        model.encoder.eval()
        first = next(model.encoder.parameters())
        first.requires_grad_(True)
        reject()
        first.requires_grad_(False)
        model.encoder.embeddings.position_ids[0, 0] += 1
        reject()
        model.encoder.embeddings.position_ids[0, 0] -= 1
        model.tokenizer._codes["DX/0"] += 1
        reject()
        model.tokenizer._codes["DX/0"] -= 1
        model.max_length += 1
        reject()
        model.max_length -= 1
        first.flatten()[0] += 1
        reject()
        with self.assertRaises(ValueError):
            self.view(_model(mode="finetune"))

    def test_change_or_cutoff(self):
        model = _model()
        view = self.view(model)
        list(view.training_batches(self.split))
        i = self.indices[-1]
        original = self.rows[i]
        for modified in (
            {"events": original["events"] + [(T, "OOV", None, None)]},
            {"events": [(T, "DX/20", None, None)]},
            {"events": [(T + timedelta(days=1), "DX/1", None, None)]},
            {"cutoff": T + timedelta(days=1)},
            {"patient_id": "other"},
        ):
            self.rows[i] = {**original, **modified}
            with (
                patch.object(model, "_embed_frozen", side_effect=AssertionError),
                self.assertRaises(ValueError),
            ):
                list(view.training_batches(self.split))

    def test_corrupt_and_foreign_cache(self):
        model = _model()
        view = self.view(model)
        list(view.training_batches(self.split))
        view._bank[self.indices[0]][1][0] += 1
        with (
            patch.object(model, "_embed_frozen", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            list(view.training_batches(self.split))
        model.cache_dir = "unused"
        with self.assertRaises(ValueError):
            self.view(model)
        model.cache_dir = None
        model._memo["foreign"] = torch.zeros(8)
        with self.assertRaises(ValueError):
            self.view(model)

    def test_no_cross_split_read(self):
        model = _model()
        view = self.view(model)
        list(view.training_batches(self.split))
        small = LabelEfficiencySplit(seed=1337, fraction=0.25)
        allowed = set(small.split_indices(self.map)[0])

        class Guard(dict):
            def get(self, key):
                if key not in allowed:
                    raise AssertionError("read outside split")
                return super().get(key)

        view._bank = Guard(view._bank)
        with patch.object(model, "_embed_frozen", wraps=model._embed_frozen) as native:
            list(view.training_batches(small))
            self.assertTrue(native.called)
        self.assertFalse(model._memo)

    def test_cleanup_and_budget(self):
        m = _model()
        view = self.view(m, max_bytes=32)
        with (
            patch.object(m, "encode", side_effect=RuntimeError),
            self.assertRaises(RuntimeError),
        ):
            list(view.training_batches(self.split))
        self.assertFalse(m._memo)
        first = list(view.training_batches(self.split))
        self.assertEqual(len(view._bank), 1)
        expected = first[0][1].clone()
        first[0][1].zero_()
        second = list(view.training_batches(self.split))
        torch.testing.assert_close(second[0][1], expected, rtol=1e-5, atol=1e-6)

    def test_zero_budget_and_default_memo(self):
        m = _model("clmbr")
        m.memoize = True
        view = self.view(m, max_bytes=0)
        with patch.object(m, "encode", wraps=m.encode) as calls:
            first = list(view.training_batches(self.split))
            second = list(view.training_batches(self.split))
            self.assertEqual(calls.call_count, 2)
        self.assertFalse(m._memo)
        self.assertFalse(view._bank)
        torch.testing.assert_close(first[0][1], second[0][1])

    def test_invalidation_between_batches(self):
        m = _model()
        view = self.view(m)
        it = view.training_batches(self.split, batch_size=2)
        next(it)
        self.state = b"new-fit"
        with self.assertRaises(ValueError):
            next(it)
        self.assertEqual(len(view._bank), 2)
        with self.assertRaises(ValueError):
            FrozenReuse(m, self.windows * 2, self.rows.__getitem__, lambda: b"fixed")

    def test_state_change_in_loader(self):
        m = _model()

        def changed(i):
            self.state = b"new"
            return self.rows[i]

        view = FrozenReuse(m, self.windows, changed, lambda: self.state)
        with (
            patch.object(m, "_embed_frozen", side_effect=AssertionError),
            self.assertRaises(ValueError),
        ):
            list(view.training_batches(self.split))
