import unittest

import numpy as np
from scipy.stats import binom

from pyhealth.calib.generation import (
    ConformalLanguageModeling,
    GenerationRecord,
    jaccard_similarity,
    length_normalized_quality,
    rouge_l,
)


def algorithm_1(record, similarity_max, quality_min, stop_at, score):
    """The paper's pseudocode, line by line."""
    chosen, drawn = [], len(record.quality)
    for k in range(len(record.quality)):
        if record.quality[k] < quality_min:
            continue
        if chosen and max(record.similarity[k][j] for j in chosen) > similarity_max:
            continue
        chosen.append(k)
        confidence = {"max": max(record.quality[chosen]), "sum": sum(record.quality[chosen])}.get(score, k + 1)
        if confidence >= stop_at:
            drawn = k + 1
            break
    return chosen, drawn


def random_record(rng, k=8, admissible_rate=0.3):
    quality = rng.random(k)
    similarity = rng.random((k, k))
    similarity = (similarity + similarity.T) / 2
    np.fill_diagonal(similarity, 1.0)
    # better samples are more often right
    return GenerationRecord(quality, similarity, rng.random(k) < admissible_rate * 2 * quality)


class TestPieces(unittest.TestCase):
    def test_functions(self):
        self.assertEqual(jaccard_similarity([], []), 1.0)
        self.assertEqual(jaccard_similarity(["a"], []), 0.0)
        self.assertEqual(rouge_l("", ""), 1.0)
        self.assertEqual(rouge_l("a", ""), 0.0)
        self.assertEqual(rouge_l("A b c", "a B c"), 1.0)
        # common subsequence "a c": precision 2/3, recall 2/4
        self.assertAlmostEqual(rouge_l("a x c", "a b c d"), 2 * (2 / 3) * 0.5 / (2 / 3 + 0.5))
        self.assertAlmostEqual(length_normalized_quality(-2.0, 10), np.exp(-2.0 / (15 / 6) ** 0.6))

    def test_record_checks(self):
        with self.assertRaisesRegex(ValueError, "similarity matrix"):
            GenerationRecord([0.1, 0.2], np.eye(3))
        with self.assertRaisesRegex(ValueError, "finite"):
            GenerationRecord([np.nan], np.eye(1))
        with self.assertRaisesRegex(ValueError, "one value per sample"):
            GenerationRecord([0.1], np.eye(1), [True, False])

    def test_sampling_matches_the_pseudocode_for_every_configuration(self):
        rng = np.random.default_rng(0)
        for score in ("max", "sum", "first_k", "first_k_reject"):
            method = ConformalLanguageModeling(score=score, n_thresholds=4)
            records = [random_record(rng) for _ in range(4)]
            configs = method._grid(records)
            for record in records:
                kept, drawn = method._run(record, configs)
                for row, (similarity_max, quality_min, stop_at) in enumerate(configs):
                    chosen, taken = algorithm_1(record, similarity_max, quality_min, stop_at, score)
                    self.assertEqual(np.flatnonzero(kept[row]).tolist(), chosen, (score, configs[row]))
                    self.assertEqual(drawn[row], taken, (score, configs[row]))

    def test_thresholds_are_inclusive(self):
        # only a similarity above lambda1 or a quality below lambda2 rejects
        record = GenerationRecord([0.4, 0.4], [[1.0, 0.5], [0.5, 1.0]])
        method = ConformalLanguageModeling()
        kept, drawn = method._run(record, np.array([[0.5, 0.4, np.inf], [0.49, 0.4, np.inf]]))
        self.assertEqual(kept.tolist(), [[True, True], [True, False]])

    def test_grids(self):
        records = [random_record(np.random.default_rng(1), k=5) for _ in range(3)]
        first = ConformalLanguageModeling(score="first_k")._grid(records)
        np.testing.assert_array_equal(first[:, 0], 1.0)  # nothing dropped
        self.assertTrue(np.isneginf(first[:, 1]).all())
        np.testing.assert_array_equal(first[:, 2], [1, 2, 3, 4, 5])
        reject = ConformalLanguageModeling(score="first_k_reject", n_thresholds=3)._grid(records)
        self.assertEqual(sorted(set(reject[:, 0])), [0.0, 0.5, 1.0])
        self.assertTrue(np.isneginf(reject[:, 1]).all())
        best = ConformalLanguageModeling(score="max", n_thresholds=3)._grid(records)
        self.assertGreater(len(set(best[:, 1])), 1)
        self.assertTrue(np.isinf(best[:, 2]).any())  # "never stop early" is a choice


class TestGuarantee(unittest.TestCase):
    def test_miss_rate_is_controlled_on_new_inputs(self):
        rng = np.random.default_rng(2)
        for score in ("max", "sum", "first_k_reject"):
            with self.subTest(score=score):
                method = ConformalLanguageModeling(alpha=0.2, delta=0.1, score=score)
                method.calibrate([random_record(rng) for _ in range(600)])
                self.assertFalse(method.abstained)
                sets, misses = [], []
                for record in (random_record(rng) for _ in range(2000)):
                    out = method.predict(record)
                    misses.append(not record.admissible[out["indices"]].any())
                    sets.append(len(out["indices"]))
                self.assertLess(np.mean(misses), 0.2)
                self.assertLess(np.mean(sets), 6)  # it does not just keep everything

    def test_a_looser_target_gives_smaller_sets(self):
        rng = np.random.default_rng(3)
        calibration = [random_record(rng) for _ in range(600)]
        test = [random_record(rng) for _ in range(500)]
        sizes = []
        for alpha in (0.1, 0.35):
            method = ConformalLanguageModeling(alpha=alpha)
            method.calibrate(calibration)
            sizes.append(np.mean([len(method.predict(r)["indices"]) for r in test]))
        self.assertLess(sizes[1], sizes[0])

    def test_abstains_when_the_target_cannot_be_certified(self):
        rng = np.random.default_rng(4)
        method = ConformalLanguageModeling(alpha=0.05)
        method.calibrate([random_record(rng, admissible_rate=0.02) for _ in range(300)])
        self.assertTrue(method.abstained)
        out = method.predict(random_record(rng))
        self.assertEqual(out, {"indices": list(range(8)), "drawn": 8, "abstained": True})

    def test_binomial_p_values_and_fixed_sequence(self):
        method = ConformalLanguageModeling(alpha=0.1, delta=0.1)
        missed = np.zeros((50, 3), bool)
        missed[:1, 0], missed[:2, 1], missed[:9, 2] = True, True, True
        np.testing.assert_allclose(method._p_values(missed), binom.cdf([1, 2, 9], 50, 0.1))

        # two certified configurations followed by one that fails: only the leading run counts
        class Fixed(ConformalLanguageModeling):
            def _p_values(self, missed):
                return np.r_[0.01, 0.5, 0.01, np.full(missed.shape[1], 0.5)][: missed.shape[1]]

        rng = np.random.default_rng(5)
        records = [random_record(rng) for _ in range(30)]
        method = Fixed(alpha=0.2)
        seen = []
        original = method._evaluate
        method._evaluate = lambda rows, configs: seen.append((len(rows), len(configs))) or original(rows, configs)
        method.calibrate(records)
        self.assertEqual([n for n, _ in seen], [10, 20, 30])  # a third to order, the rest to test
        self.assertEqual(seen[2][1], 1)

    def test_the_candidates_come_from_the_optimization_split_only(self):
        sizes = []

        class Spy(ConformalLanguageModeling):
            def _grid(self, records):
                sizes.append(len(records))
                return super()._grid(records)

        rng = np.random.default_rng(0)
        records = [
            GenerationRecord(rng.random(4), np.eye(4), rng.random(4) < 0.5) for _ in range(90)
        ]
        Spy(alpha=0.3, optimize_fraction=1 / 3).calibrate(records)
        self.assertEqual(sizes, [30])

    def test_seeded_and_misuse(self):
        rng = np.random.default_rng(6)
        records = [random_record(rng) for _ in range(120)]
        def split_of(seed):
            method = ConformalLanguageModeling(alpha=0.3, random_state=seed)
            seen = []
            original = method._evaluate
            method._evaluate = lambda rows, configs: seen.append([id(r) for r in rows]) or original(rows, configs)
            method.calibrate(records)
            return seen[0], method.config

        first, again, other = split_of(0), split_of(0), split_of(1)
        self.assertEqual(first[0], again[0])
        np.testing.assert_array_equal(first[1], again[1])
        self.assertNotEqual(first[0], other[0])
        with self.assertRaisesRegex(RuntimeError, "calibrated"):
            ConformalLanguageModeling().predict(records[0])
        with self.assertRaisesRegex(ValueError, "admissible labels"):
            ConformalLanguageModeling().calibrate([GenerationRecord([1.0], np.eye(1))] * 3)
        with self.assertRaisesRegex(ValueError, "at least two"):
            ConformalLanguageModeling().calibrate(records[:1])
        for kwargs in ({"alpha": 0}, {"delta": 1}, {"score": "min"}, {"n_thresholds": 1}, {"optimize_fraction": 0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ConformalLanguageModeling(**kwargs)


if __name__ == "__main__":
    unittest.main()
