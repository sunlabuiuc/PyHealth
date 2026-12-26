"""GPT2 samples a patient's next visit from the earlier ones."""

import unittest

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models.generators.gpt2 import GPT2


def build(visits_list, **kwargs):
    samples = [{"patient_id": f"p{i}", "visits": v} for i, v in enumerate(visits_list)]
    dataset = create_sample_dataset(samples, {"visits": "nested_sequence"}, {})
    torch.manual_seed(0)
    model = GPT2(dataset, embed_dim=32, n_heads=2, n_layers=2, max_len=64, **kwargs)
    batch = next(iter(get_dataloader(dataset, len(samples), shuffle=False)))
    return dataset, model, batch["visits"]


class TestSampleNextVisit(unittest.TestCase):
    def setUp(self):
        self.visits = [[["a", "b"], ["c"], ["d", "e"]], [["b"], ["a", "c"]]]
        self.dataset, self.model, self.batch = build(self.visits)

    def test_shapes_reference_and_likelihoods(self):
        out = self.model.sample_next_visit(self.batch, num_samples=6, max_new_tokens=8, seed=1)
        self.assertEqual(len(out), 2)
        self.assertEqual([sorted(r["reference"]) for r in out], [["d", "e"], ["a", "c"]])
        vocabulary = {"a", "b", "c", "d", "e"}
        for row, result in enumerate(out):
            self.assertEqual({len(result[k]) for k in ("candidates", "log_probs", "lengths")}, {6})
            for candidate, log_prob, length in zip(result["candidates"], result["log_probs"], result["lengths"]):
                self.assertLessEqual(set(candidate), vocabulary)
                self.assertTrue(1 <= length <= 8)
                self.assertLessEqual(len(candidate), length)
                self.assertLess(log_prob, 0)

    def test_log_likelihood_equals_a_token_by_token_computation(self):
        model = self.model.eval()
        out = model.sample_next_visit(self.batch[:1], num_samples=4, max_new_tokens=6, seed=3)[0]
        history = [model.bos_id]
        for visit in self.visits[0][:-1]:
            history += model.visits_processor.visit_code_ids(self.batch[0][self.visits[0].index(visit)])
            history.append(model.delim_id)
        torch.manual_seed(3)
        prompt = torch.tensor([history] * 4)
        raw = model.gpt2.generate(prompt, attention_mask=torch.ones_like(prompt), max_new_tokens=6, do_sample=True,
                                  top_k=50, top_p=0.95, pad_token_id=model.pad_id,
                                  eos_token_id=[model.eos_id, model.delim_id])
        for k in range(4):
            total, sequence, length = 0.0, list(history), 0
            for token in raw[k, len(history):].tolist():
                with torch.no_grad():
                    logits = model.gpt2(input_ids=torch.tensor([sequence])).logits[0, -1]
                total += float(torch.log_softmax(logits, -1)[token])
                sequence.append(token)
                length += 1
                if token in (model.eos_id, model.delim_id):
                    break
            self.assertEqual(out["lengths"][k], length)
            self.assertAlmostEqual(out["log_probs"][k], total, places=4)

    def test_seeded_without_touching_the_global_generator(self):
        torch.manual_seed(7)
        expected = torch.rand(3)
        torch.manual_seed(7)
        first = self.model.sample_next_visit(self.batch, num_samples=5, seed=2)
        torch.testing.assert_close(torch.rand(3), expected)
        again = self.model.sample_next_visit(self.batch, num_samples=5, seed=2)
        other = self.model.sample_next_visit(self.batch, num_samples=5, seed=9)
        self.assertEqual(first, again)
        self.assertNotEqual(first, other)

    def test_long_histories_keep_the_latest_visits(self):
        visits = [[[f"c{i % 5}"] for i in range(60)] + [["c1", "c2"]]]
        _, model, batch = build(visits)
        seen = []
        original = model.gpt2.generate
        model.gpt2.generate = lambda prompt, **kw: seen.append((prompt[0].tolist(), kw["eos_token_id"])) or original(prompt, **kw)
        model.sample_next_visit(batch, num_samples=2, max_new_tokens=8, seed=0)
        prompt, stops = seen[0]
        self.assertEqual(stops, [model.eos_id, model.delim_id])  # one visit, not a whole record
        self.assertEqual(len(prompt), 1 + 64 - 8 - 1)
        self.assertEqual(prompt[0], model.bos_id)
        self.assertEqual(prompt[-1], model.delim_id)  # the history ends where the visit starts
        code = model.visits_processor.code_vocab["c4"]  # the 60th visit
        self.assertEqual(prompt[-2], code)

    def test_one_visit_is_not_enough_and_training_mode_is_restored(self):
        _, model, batch = build([[["a"]], [["a"], ["b"]]])
        with self.assertRaisesRegex(ValueError, "two visits"):
            model.sample_next_visit(batch[:1], num_samples=2)
        model.train()
        model.sample_next_visit(batch[1:], num_samples=2)
        self.assertTrue(model.training)


class TestSeedsAndLimits(unittest.TestCase):
    def setUp(self):
        _, self.model, self.batch = build([[["a", "b"], ["c"], ["d", "e"]], [["b"], ["a", "c"]]])

    def sample(self, **kwargs):
        return self.model.sample_next_visit(self.batch, num_samples=8, **{"max_new_tokens": 8, **kwargs})

    def test_unseeded_calls_differ_and_follow_the_global_seed(self):
        torch.manual_seed(5)
        first, second = self.sample(), self.sample()
        self.assertNotEqual(first, second)
        torch.manual_seed(5)
        self.assertEqual(self.sample(), first)

    def test_a_seed_leaves_the_global_generator_alone(self):
        state = torch.random.get_rng_state()
        self.sample(seed=2)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_a_long_limit_is_capped_and_a_non_positive_one_refused(self):
        self.assertEqual(self.sample(max_new_tokens=100, seed=1), self.sample(max_new_tokens=62, seed=1))  # max_len is 64
        for bad in (0, -3):
            with self.subTest(max_new_tokens=bad), self.assertRaises(ValueError):
                self.sample(max_new_tokens=bad)


if __name__ == "__main__":
    unittest.main()
