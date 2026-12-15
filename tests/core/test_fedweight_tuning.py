import unittest
from unittest import mock

import torch

from pyhealth.datasets import create_sample_dataset
from pyhealth.models import FedWeight
from pyhealth.models.fedweight import tune_lam


def _dataset():
    samples = [
        {
            "patient_id": f"p{i}",
            "codes": ["a", "b", "c", "d"][i % 4 :] + (["e"] if i >= 16 else []),
            "label": int(i % 3 == 0),
        }
        for i in range(24)
    ]
    return create_sample_dataset(
        samples,
        input_schema={"codes": "multi_hot"},
        output_schema={"label": "binary"},
    )


class TestTuneLam(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _dataset()
        cls.sources = {
            "a": cls.dataset.subset(range(8)),
            "b": cls.dataset.subset(range(8, 16)),
        }
        cls.target = cls.dataset.subset(range(16, 24))
        cls.kwargs = {"rounds": 3, "vae_fit_kwargs": {"epochs": 2}}

    def _tune(self, lams, **kwargs):
        return tune_lam(
            lambda: FedWeight(self.dataset, hidden_dims=(4,)),
            self.sources,
            self.target,
            val=self.target,
            lams=lams,
            **{**self.kwargs, **kwargs},
        )

    def test_keeps_the_lam_with_the_best_validation_score(self):
        lams = (0.0, 1.0, 30.0)
        tuned = self._tune(lams)
        scores = tuned["val_auprc"]
        self.assertEqual(sorted(scores), sorted(lams))
        best = max(scores.values())
        self.assertEqual(tuned["lam"], next(lam for lam in lams if scores[lam] == best))
        # The kept model is the run at that lam, as if trained alone.
        alone = self._tune((tuned["lam"],))
        for kept, again in zip(
            tuned["model"].state_dict().values(), alone["model"].state_dict().values()
        ):
            self.assertTrue(torch.equal(kept, again))

    def test_keeps_a_later_lam_that_scores_best(self):
        # Stub training so the scores are known: the best is neither the first
        # nor the last lam, and a tie with a later lam keeps the earlier one.
        scores = {1.0: 0.2, 4.0: 0.5, 16.0: 0.5, 64.0: 0.3}

        def fake_train(model, sources, target, val, lam, seed, **kwargs):
            history = [{"val_auprc": 0.0}, {"val_auprc": scores[lam]}]
            return {"history": history, "best_round": 2, "lam": lam}

        built = []
        with mock.patch(
            "pyhealth.models.fedweight.train_fedweight", side_effect=fake_train
        ):
            tuned = tune_lam(
                lambda: built.append(object()) or built[-1],
                self.sources,
                self.target,
                val=self.target,
                lams=tuple(scores),
            )
        self.assertEqual(tuned["lam"], 4.0)
        self.assertEqual(tuned["val_auprc"], scores)
        self.assertIs(tuned["model"], built[1])
        self.assertEqual(tuned["result"]["lam"], 4.0)

    def test_lam_zero_trains_without_weights(self):
        tuned = self._tune((0.0,))
        weights = torch.cat(list(tuned["result"]["weights"].values()))
        self.assertTrue(torch.equal(weights, torch.ones_like(weights)))

    def test_leaves_the_global_random_state(self):
        state = torch.get_rng_state()
        self._tune((1.0, 4.0))
        self.assertTrue(torch.equal(state, torch.get_rng_state()))

    def test_rejects_bad_arguments(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            self._tune(())
        with self.assertRaisesRegex(ValueError, "non-negative"):
            self._tune((1.0, -1.0))
        for name, value in (("reweight", False), ("lam", 2.0)):
            with self.subTest(name), self.assertRaisesRegex(ValueError, "pass lams"):
                self._tune((1.0,), **{name: value})


if __name__ == "__main__":
    unittest.main()
