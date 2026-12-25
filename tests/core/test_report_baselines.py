"""Random, nearest-neighbor and conditional n-gram report baselines."""

import unittest

import numpy as np

from pyhealth.models import (
    ConditionalNGramReportGenerator,
    NearestNeighborReportRetrieval,
    RandomReportRetrieval,
)

FEATURES = np.array(
    [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.0, 1.0, 0.0], [0.0, 0.9, 0.2]],
    dtype=np.float32,
)
REPORTS = [
    ["no", "effusion", "."],
    ["no", "effusion", "or", "pneumothorax", "."],
    ["large", "effusion", "."],
    ["large", "left", "effusion", "."],
]


class TestRandomReportRetrieval(unittest.TestCase):
    def test_returns_training_reports(self):
        baseline = RandomReportRetrieval(seed=0).fit(REPORTS)
        for report in baseline.generate(num_reports=10):
            self.assertIn(report, REPORTS)

    def test_one_report_per_query_row(self):
        baseline = RandomReportRetrieval(seed=0).fit(REPORTS)
        self.assertEqual(len(baseline.generate(FEATURES[:3])), 3)

    def test_seed_makes_it_reproducible(self):
        a = RandomReportRetrieval(seed=3).fit(REPORTS).generate(num_reports=5)
        b = RandomReportRetrieval(seed=3).fit(REPORTS).generate(num_reports=5)
        self.assertEqual(a, b)

    def test_errors(self):
        with self.assertRaises(ValueError):
            RandomReportRetrieval().fit([])
        with self.assertRaises(RuntimeError):
            RandomReportRetrieval().generate(num_reports=1)
        with self.assertRaises(ValueError):
            RandomReportRetrieval().fit(REPORTS).generate()


class TestNearestNeighborReportRetrieval(unittest.TestCase):
    def test_returns_the_report_of_the_most_similar_image(self):
        knn = NearestNeighborReportRetrieval().fit(FEATURES, REPORTS)
        query = np.array([[0.0, 0.95, 0.25], [2.0, 0.0, 0.0]])
        self.assertEqual(knn.generate(query), [REPORTS[3], REPORTS[0]])

    def test_similarity_is_cosine_not_euclidean(self):
        knn = NearestNeighborReportRetrieval().fit(FEATURES, REPORTS)
        self.assertEqual(knn.generate(np.array([[100.0, 1.0, 0.0]])), [REPORTS[0]])

    def test_neighbors_are_sorted_by_similarity(self):
        knn = NearestNeighborReportRetrieval().fit(FEATURES, REPORTS)
        np.testing.assert_array_equal(
            knn.neighbors(np.array([[1.0, 0.05, 0.0]]), k=3)[0], [0, 1, 2]
        )

    def test_blocks_give_the_same_neighbors(self):
        queries = np.random.default_rng(0).random((7, 3))
        full = NearestNeighborReportRetrieval().fit(FEATURES, REPORTS)
        blocked = NearestNeighborReportRetrieval(batch_size=2).fit(FEATURES, REPORTS)
        np.testing.assert_array_equal(
            full.neighbors(queries, k=2), blocked.neighbors(queries, k=2)
        )

    def test_consensus_picks_the_most_typical_neighbor_report(self):
        reports = [
            ["rare", "words", "here"],
            ["small", "effusion"],
            ["small", "effusion", "again"],
        ]
        features = np.array([[1.0, 0.0], [0.9, 0.1], [0.8, 0.2]])
        query = np.array([[1.0, 0.0]])
        plain = NearestNeighborReportRetrieval(k=1).fit(features, reports)
        consensus = NearestNeighborReportRetrieval(k=3).fit(features, reports)
        self.assertEqual(plain.generate(query), [reports[0]])
        self.assertIn(consensus.generate(query)[0], reports[1:])

    def test_errors(self):
        with self.assertRaises(ValueError):
            NearestNeighborReportRetrieval(k=0)
        with self.assertRaises(ValueError):
            NearestNeighborReportRetrieval().fit(FEATURES, REPORTS[:2])
        with self.assertRaises(RuntimeError):
            NearestNeighborReportRetrieval().generate(FEATURES)
        knn = NearestNeighborReportRetrieval().fit(FEATURES, REPORTS)
        with self.assertRaises(ValueError):
            knn.generate(np.zeros((1, 5)))


class TestConditionalNGramReportGenerator(unittest.TestCase):
    def test_language_model_counts_next_tokens(self):
        model = ConditionalNGramReportGenerator(n=2).language_model(REPORTS[:2])
        self.assertEqual(model[("no",)]["effusion"], 2)
        self.assertEqual(model[("effusion",)]["."], 1)
        self.assertEqual(model[("<s>",)]["no"], 2)
        self.assertEqual(model[(".",)]["</s>"], 2)

    def test_samples_only_from_the_neighbors_reports(self):
        generator = ConditionalNGramReportGenerator(n=3, num_neighbors=2, seed=0)
        generator.fit(FEATURES, REPORTS)
        vocabulary = {"no", "effusion", "or", "pneumothorax", "."}
        for report in generator.generate(np.tile(FEATURES[:1], (5, 1))):
            self.assertTrue(set(report) <= vocabulary)
            self.assertEqual(report[0], "no")

    def test_deterministic_neighbors_reproduce_a_report(self):
        generator = ConditionalNGramReportGenerator(n=3, num_neighbors=1, seed=0)
        generator.fit(FEATURES, REPORTS)
        self.assertEqual(generator.generate(FEATURES[2:3]), [REPORTS[2]])

    def test_unigram_and_max_length(self):
        generator = ConditionalNGramReportGenerator(
            n=1, num_neighbors=4, max_length=2, seed=0
        ).fit(FEATURES, REPORTS)
        reports = generator.generate(FEATURES)
        self.assertEqual(len(reports), 4)
        self.assertTrue(all(len(r) <= 2 for r in reports))

    def test_invalid_order_raises(self):
        with self.assertRaises(ValueError):
            ConditionalNGramReportGenerator(n=0)


if __name__ == "__main__":
    unittest.main()
