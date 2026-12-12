import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CEHRGPT
from pyhealth.tasks import decode_cehrgpt_timeline
from pyhealth.trainer import Trainer


def _split(text):
    return text.split()


TIMELINES = [
    _split(
        "year:2020 age:40 8507 8527 [VS] 9202 320128 1112807 [VE] D30 "
        "[VS] 9201 4329847 i-D2 [VE] [END]"
    ),
    _split("year:2018 age:65 8532 8516 [VS] 9202 201826 [VE] [END]"),
]
SMALL = {"n_layer": 1, "n_head": 2, "n_embd": 16, "n_positions": 32}


def _dataset(timelines=TIMELINES, output_schema=None, field="cehr"):
    samples = [
        {"patient_id": f"p{i}", "concept_ids": tokens, "label": i % 2}
        for i, tokens in enumerate(timelines)
    ]
    return create_sample_dataset(
        samples,
        input_schema={"concept_ids": field},
        output_schema=output_schema or {},
    )


def _batch(dataset):
    return next(iter(get_dataloader(dataset, batch_size=len(dataset))))


class TestCEHRGPT(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset()

    def setUp(self):
        torch.manual_seed(0)
        self.model = CEHRGPT(self.dataset, **SMALL)

    def test_defaults_are_the_papers(self):
        config = CEHRGPT(self.dataset).gpt.config
        self.assertEqual(
            (config.n_layer, config.n_head, config.n_embd, config.n_positions),
            (16, 8, 128, 512),
        )
        self.assertEqual(config.resid_pdrop, 0.1)

    def test_forward_targets_are_the_next_tokens(self):
        batch = _batch(self.dataset)
        output = self.model(**batch)
        ids = batch["concept_ids"]
        self.assertEqual(
            output["logit"].shape, (*ids.shape, self.model.gpt.config.vocab_size)
        )
        labels = output["y_true"]
        short = len(TIMELINES[1])
        self.assertTrue(torch.equal(labels[0, :-1], ids[0, 1:]))
        self.assertTrue(torch.equal(labels[1, : short - 1], ids[1, 1:short]))
        self.assertTrue((labels[1, short - 1 :] == -100).all())
        self.assertTrue((labels[:, -1] == -100).all())
        self.assertTrue(torch.isfinite(output["loss"]))
        output["loss"].backward()
        self.assertIsNotNone(self.model.gpt.transformer.wte.weight.grad)

    def test_padding_does_not_change_the_loss(self):
        alone = _dataset([TIMELINES[1]])
        model = CEHRGPT(alone, **SMALL).eval()
        padded = _batch(alone)["concept_ids"]
        padded = torch.cat([padded, padded.new_zeros(1, 5)], dim=1)
        with torch.no_grad():
            base = model(**_batch(alone))["loss"]
            with_pad = model(concept_ids=padded)["loss"]
        self.assertAlmostEqual(base.item(), with_pad.item(), places=5)

    def test_long_timelines_keep_their_first_tokens(self):
        model = CEHRGPT(self.dataset, **{**SMALL, "n_positions": 8}).eval()
        ids = _batch(self.dataset)["concept_ids"]
        with torch.no_grad():
            whole = model(concept_ids=ids)["logit"]
            first = model(concept_ids=ids[:, :8])["logit"]
        self.assertEqual(whole.shape[1], 8)
        self.assertTrue(torch.allclose(whole, first))

    def test_loss_without_targets_is_zero(self):
        ids = torch.tensor([[self.model.end_id], [self.model.end_id]])
        loss = self.model(concept_ids=ids)["loss"]
        self.assertEqual(loss.item(), 0.0)
        loss.backward()
        empty = self.model(concept_ids=torch.zeros(2, 0, dtype=torch.long))
        self.assertEqual(empty["loss"].item(), 0.0)

    def test_rejects_unsuitable_datasets_and_sizes(self):
        with self.assertRaisesRegex(ValueError, "without labels"):
            CEHRGPT(_dataset(output_schema={"label": "binary"}), **SMALL)
        with self.assertRaisesRegex(TypeError, "type 'cehr'"):
            CEHRGPT(_dataset(field="sequence"), **SMALL)
        with self.assertRaisesRegex(ValueError, r"\[END\]"):
            CEHRGPT(_dataset([TIMELINES[1][:-1]]), **SMALL)
        with self.assertRaisesRegex(ValueError, "divide"):
            CEHRGPT(self.dataset, **{**SMALL, "n_embd": 15})
        with self.assertRaisesRegex(ValueError, "no room"):
            CEHRGPT(self.dataset, **{**SMALL, "n_positions": 4})

    def test_trains_with_the_trainer(self):
        trainer = Trainer(model=self.model, enable_logging=False)
        trainer.train(
            train_dataloader=get_dataloader(self.dataset, batch_size=2, shuffle=True),
            epochs=2,
        )
        scores = trainer.evaluate(get_dataloader(self.dataset, batch_size=2))
        self.assertIn("loss", scores)


class TestCEHRGPTGenerate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset()
        torch.manual_seed(0)
        cls.model = CEHRGPT(cls.dataset, **SMALL)

    def test_starts_from_training_prompts(self):
        timelines = self.model.generate(num_samples=6, max_new_tokens=6, seed=1)
        self.assertEqual(len(timelines), 6)
        prompts = {tuple(tokens[:4]) for tokens in TIMELINES}
        for tokens in timelines:
            self.assertIn(tuple(tokens[:4]), prompts)
            self.assertLessEqual(len(tokens), 4 + 6)
            self.assertFalse(any(token.startswith("<") for token in tokens))
            self.assertNotIn("[END]", tokens)

    def test_seed_is_reproducible_and_leaves_global_state(self):
        state = torch.get_rng_state()
        first = self.model.generate(num_samples=4, max_new_tokens=8, seed=3)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        second = self.model.generate(num_samples=4, max_new_tokens=8, seed=3)
        self.assertEqual(first, second)

    def test_prompts_do_not_depend_on_how_the_dataset_was_shuffled(self):
        dataset = _dataset([TIMELINES[i % 2] for i in range(8)])
        torch.manual_seed(0)
        model = CEHRGPT(dataset, **SMALL)
        before = model.generate(num_samples=6, max_new_tokens=2, seed=0)
        for _ in get_dataloader(dataset, batch_size=3, shuffle=True):
            pass
        model._prompts = None
        after = model.generate(num_samples=6, max_new_tokens=2, seed=0)
        self.assertEqual(before, after)

    def test_without_seed_follows_the_global_seed(self):
        torch.manual_seed(5)
        first = self.model.generate(num_samples=4, max_new_tokens=4)
        torch.manual_seed(5)
        second = self.model.generate(num_samples=4, max_new_tokens=4)
        self.assertEqual(first, second)

    def test_batches_give_the_same_count(self):
        timelines = self.model.generate(
            num_samples=5, max_new_tokens=4, batch_size=2, seed=0
        )
        self.assertEqual(len(timelines), 5)

    def test_explicit_prompts(self):
        prompt = TIMELINES[1][:4]
        timelines = self.model.generate(prompts=[prompt, prompt], max_new_tokens=4)
        self.assertEqual([tokens[:4] for tokens in timelines], [prompt, prompt])

    def test_restores_training_mode(self):
        self.model.train()
        self.model.generate(num_samples=1, max_new_tokens=2, seed=0)
        self.assertTrue(self.model.training)

    def test_rejects_bad_arguments(self):
        prompt = TIMELINES[0][:4]
        bad = [
            ({}, "exactly one"),
            ({"num_samples": 1, "prompts": [prompt]}, "exactly one"),
            ({"num_samples": 0}, "num_samples"),
            ({"prompts": [prompt[:3]]}, "4 tokens"),
            ({"prompts": [["year:1900", *prompt[1:]]]}, "not in the model"),
            ({"num_samples": 1, "temperature": 0}, "temperature"),
            ({"num_samples": 1, "top_p": 0}, "top_p"),
            ({"num_samples": 1, "top_k": -1}, "top_k"),
            ({"num_samples": 1, "batch_size": 0}, "batch_size"),
            ({"num_samples": 1, "max_new_tokens": 29}, "max_new_tokens"),
        ]
        for kwargs, message in bad:
            with (
                self.subTest(kwargs=kwargs),
                self.assertRaisesRegex(ValueError, message),
            ):
                self.model.generate(**kwargs)

    def test_cuts_timelines_at_end_or_last_visit(self):
        vocab = self.model.processor.vocab
        ids = [vocab[token] for token in TIMELINES[0]]
        self.assertEqual(self.model._to_tokens(ids + ids[4:]), TIMELINES[0][:-1])
        cut = ids[:-1][: TIMELINES[0].index("i-D2") + 1]
        self.assertEqual(self.model._to_tokens(cut), TIMELINES[0][:9])
        self.assertEqual(self.model._to_tokens(ids[:6]), TIMELINES[0][:4])

    def test_learns_to_write_valid_timelines(self):
        dataset = _dataset([TIMELINES[0]] * 4)
        torch.manual_seed(0)
        model = CEHRGPT(dataset, **SMALL)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-2)
        batch = _batch(dataset)
        for _ in range(150):
            optimizer.zero_grad()
            model(**batch)["loss"].backward()
            optimizer.step()
        timelines = model.generate(num_samples=4, top_p=0.5, seed=0)
        for tokens in timelines:
            self.assertEqual(tokens, TIMELINES[0][:-1])
            self.assertIsNotNone(decode_cehrgpt_timeline(tokens))


if __name__ == "__main__":
    unittest.main()
