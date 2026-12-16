"""Tests for CausalGatedImputer and its bypass table (synthetic data only)."""

import unittest
import warnings

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import CausalGatedImputer


def make_dataset(n_people=4, n_biomarkers=3, seed=0):
    """A tiny regression SampleDataset: biomarkers -> phenotype."""
    rng = np.random.default_rng(seed)
    samples = []
    for i in range(n_people):
        samples.append(
            {
                "patient_id": f"p{i}",
                "biomarkers": rng.normal(size=n_biomarkers).round(3).tolist(),
                "phenotype": float(rng.normal()),
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={"biomarkers": "tensor"},
        output_schema={"phenotype": "regression"},
        dataset_name="test",
    )


def planted_bypass_world(n_people=3000, seed=0):
    """Genotypes, 3 biomarkers and a phenotype with a planted bypass.

    Variants 0-4 cause the phenotype. Biomarkers 0 and 1 are clean copies of
    the phenotype plus noise. Biomarker 2 is also moved by bypass variants
    10-14, which do not touch the phenotype.
    """
    rng = np.random.default_rng(seed)
    genotypes = rng.binomial(2, 0.3, size=(n_people, 20)).astype(float)
    phenotype = genotypes[:, :5] @ np.full(5, 0.4) + rng.normal(size=n_people)
    biomarkers = np.stack(
        [
            phenotype + rng.normal(scale=0.7, size=n_people),
            phenotype + rng.normal(scale=0.7, size=n_people),
            phenotype
            + genotypes[:, 10:15] @ np.full(5, 0.8)
            + rng.normal(scale=0.7, size=n_people),
        ],
        axis=1,
    )
    return genotypes, biomarkers, phenotype


def all_contaminated_world(n_people=3000, seed=0):
    """Like planted_bypass_world, but every biomarker has its own bypass."""
    rng = np.random.default_rng(seed)
    genotypes = rng.binomial(2, 0.3, size=(n_people, 25)).astype(float)
    phenotype = genotypes[:, :5] @ np.full(5, 0.4) + rng.normal(size=n_people)
    columns = []
    for j in range(3):
        bypass = genotypes[:, 10 + 5 * j : 15 + 5 * j] @ np.full(5, 0.8)
        columns.append(phenotype + bypass + rng.normal(scale=0.7, size=n_people))
    return genotypes, np.stack(columns, axis=1), phenotype


# A small hand-made table where only biomarker 0 is contaminated.
LOAD = np.diag([0.5, 0.0, 0.0])
COV = np.eye(3)


class TestCausalGatedImputer(unittest.TestCase):
    """Model construction, forward pass, shapes and gradients."""

    def setUp(self):
        self.dataset = make_dataset()
        self.batch = next(iter(get_dataloader(self.dataset, batch_size=4)))

    def test_initialization(self):
        model = CausalGatedImputer(self.dataset)
        self.assertEqual(model.feature_key, "biomarkers")
        self.assertEqual(model.label_key, "phenotype")
        self.assertEqual(model.gate_logits.shape, (3,))
        self.assertFalse(model.use_penalty)

    def test_forward_output_shapes(self):
        model = CausalGatedImputer(self.dataset)
        out = model(**self.batch)
        self.assertEqual(out["logit"].shape, (4, 1))
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertEqual(out["y_true"].shape, (4, 1))
        self.assertEqual(out["loss"].dim(), 0)

    def test_forward_without_label(self):
        model = CausalGatedImputer(self.dataset)
        out = model(biomarkers=self.batch["biomarkers"])
        self.assertNotIn("loss", out)
        self.assertEqual(out["y_prob"].shape, (4, 1))

    def test_gradients_reach_gates_and_predictor(self):
        model = CausalGatedImputer(self.dataset, load=LOAD, cov=COV)
        model(**self.batch)["loss"].backward()
        self.assertGreater(model.gate_logits.grad.abs().sum().item(), 0)
        for param in model.predictor.parameters():
            self.assertIsNotNone(param.grad)

    def test_penalty_adds_to_loss(self):
        torch.manual_seed(0)
        off = CausalGatedImputer(self.dataset, load=LOAD, cov=COV, penalty_weight=0)
        torch.manual_seed(0)
        on = CausalGatedImputer(self.dataset, load=LOAD, cov=COV, penalty_weight=5)
        loss_off = off(**self.batch)["loss"].item()
        loss_on = on(**self.batch)["loss"].item()
        self.assertGreater(loss_on, loss_off)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            CausalGatedImputer(self.dataset, penalty_weight=-1)
        with self.assertRaises(ValueError):
            CausalGatedImputer(self.dataset, load=np.eye(2), cov=np.eye(2))
        with self.assertRaises(ValueError):
            CausalGatedImputer(self.dataset, load=LOAD)
        with self.assertRaises(ValueError):
            CausalGatedImputer(self.dataset, load=LOAD, cov=np.eye(4))

    def test_rejects_non_regression_output(self):
        dataset = create_sample_dataset(
            samples=[
                {"patient_id": "a", "biomarkers": [0.1, 0.2], "label": 0},
                {"patient_id": "b", "biomarkers": [0.3, 0.1], "label": 1},
            ],
            input_schema={"biomarkers": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="test",
        )
        with self.assertRaises(ValueError):
            CausalGatedImputer(dataset)


class TestBypassTable(unittest.TestCase):
    """Suspect detection and the penalty formula."""

    def test_finds_planted_bypass_variants(self):
        genotypes, biomarkers, phenotype = planted_bypass_world()
        phenotype = phenotype.copy()
        phenotype[2000:] = np.nan  # last 1000 people are unlabeled
        load, cov, suspects = CausalGatedImputer.bypass_table(
            genotypes, biomarkers, phenotype
        )
        self.assertEqual(set(suspects.tolist()), set(range(10, 15)))
        self.assertEqual(load.shape, (3, 3))
        self.assertEqual(cov.shape, (3, 3))
        # the load sits on biomarker 2, the contaminated one
        self.assertEqual(int(np.argmax(np.diag(load))), 2)

    def test_one_biomarker(self):
        genotypes, biomarkers, phenotype = planted_bypass_world(n_people=1000)
        one = biomarkers[:, 2:3]  # keep only the contaminated biomarker
        load, cov, _ = CausalGatedImputer.bypass_table(genotypes, one, phenotype)
        self.assertEqual(load.shape, (1, 1))
        self.assertEqual(cov.shape, (1, 1))
        model = CausalGatedImputer(make_dataset(n_biomarkers=1), load=load, cov=cov)
        self.assertEqual(model.gate_logits.shape, (1,))

    def test_too_few_labeled_people_raises(self):
        genotypes, biomarkers, phenotype = planted_bypass_world(n_people=100)
        phenotype = phenotype.copy()
        phenotype[2:] = np.nan
        with self.assertRaises(ValueError):
            CausalGatedImputer.bypass_table(genotypes, biomarkers, phenotype)

    def test_penalty_matches_direct_correlation(self):
        """The table formula equals the summed squared correlation between
        a linear prediction and the suspect variants."""
        genotypes, biomarkers, phenotype = planted_bypass_world(n_people=2000)
        load, cov, suspects = CausalGatedImputer.bypass_table(
            genotypes, biomarkers, phenotype
        )
        weights = np.array([0.3, -0.2, 0.5])
        prediction = biomarkers @ weights
        direct = sum(
            np.corrcoef(genotypes[:, u], prediction)[0, 1] ** 2 for u in suspects
        )
        formula = (weights @ load @ weights) / (weights @ cov @ weights)
        # population (n) vs sample (n - 1) covariance differ by n / (n - 1)
        self.assertAlmostEqual(formula, direct, delta=0.002)

    def test_penalty_turns_down_contaminated_biomarker(self):
        """Training with the penalty shrinks the contaminated biomarker."""
        genotypes, biomarkers, phenotype = planted_bypass_world(n_people=2000)
        load, cov, _ = CausalGatedImputer.bypass_table(
            genotypes, biomarkers, phenotype
        )
        dataset = make_dataset()
        x = torch.tensor(biomarkers, dtype=torch.float32)
        y = torch.tensor(phenotype, dtype=torch.float32).unsqueeze(1)
        weights = {}
        for strength in (0.0, 30.0):
            torch.manual_seed(0)
            model = CausalGatedImputer(
                dataset, load=load, cov=cov, penalty_weight=strength
            )
            optimizer = torch.optim.Adam(model.parameters(), lr=0.05)
            for _ in range(300):
                out = model(biomarkers=x, phenotype=y)
                optimizer.zero_grad()
                out["loss"].backward()
                optimizer.step()
            # how much each biomarker counts: dial x weight
            v = torch.sigmoid(model.gate_logits) * model.predictor.weight[0]
            weights[strength] = v.detach().abs()
        self.assertLess(weights[30.0][2].item(), 0.5 * weights[0.0][2].item())


class TestSafeguard(unittest.TestCase):
    """The penalty must be switched off when no biomarker is clean."""

    def setUp(self):
        self.dataset = make_dataset()

    def test_mixed_table_keeps_penalty_without_warning(self):
        genotypes, biomarkers, phenotype = planted_bypass_world()
        load, cov, _ = CausalGatedImputer.bypass_table(
            genotypes, biomarkers, phenotype
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            model = CausalGatedImputer(self.dataset, load=load, cov=cov)
        self.assertFalse(model.all_contaminated)
        self.assertEqual(model.penalty_weight, 10.0)

    def test_no_suspects_keeps_penalty(self):
        model = CausalGatedImputer(self.dataset, load=np.zeros((3, 3)), cov=COV)
        self.assertFalse(model.all_contaminated)

    def test_all_contaminated_switches_penalty_off(self):
        genotypes, biomarkers, phenotype = all_contaminated_world()
        load, cov, _ = CausalGatedImputer.bypass_table(
            genotypes, biomarkers, phenotype
        )
        with self.assertWarns(UserWarning):
            model = CausalGatedImputer(self.dataset, load=load, cov=cov)
        self.assertTrue(model.all_contaminated)
        self.assertEqual(model.penalty_weight, 0.0)


if __name__ == "__main__":
    unittest.main()
