"""Tests for GenoMLClassifier and GenoMLPreprocessor (Makarious et al., 2022)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from pyhealth.datasets import (
    PPMIDataset,
    create_sample_dataset,
    generate_synthetic_ppmi,
    get_dataloader,
    split_by_patient,
)
from pyhealth.models import (
    GenoMLClassifier,
    GenoMLPreprocessor,
    get_genoml_candidate_algorithms,
)
from pyhealth.tasks import ParkinsonsPredictionPPMI
from pyhealth.trainer import Trainer


class TestGenoMLPreprocessor(unittest.TestCase):
    """Unit tests for GenoML training-split munging stages."""

    def test_imputation_selective_scaling_and_constant_drop(self):
        rng = np.random.default_rng(0)
        n = 60
        binary_col = rng.integers(0, 2, size=n).astype(float)
        cont_col = rng.normal(50.0, 10.0, size=n)
        const_col = np.full(n, 7.0)
        all_nan_col = np.full(n, np.nan)
        unscaled_snp = rng.integers(0, 3, size=n).astype(float)
        X = np.column_stack(
            [binary_col, cont_col, const_col, all_nan_col, unscaled_snp]
        )
        X[0, 1] = np.nan
        X[1, 1] = np.inf
        y = (cont_col > 50.0).astype(int)

        prep = GenoMLPreprocessor(
            impute_strategy="mean",
            normalize=True,
            feature_selection_estimators=0,
            vif_iterations=0,
            random_state=0,
        )
        X_tr = prep.fit_transform(
            X,
            y,
            feature_names=["male", "age", "const", "empty", "rs1"],
            unscaled_mask=np.array([False, False, False, False, True]),
        )
        self.assertFalse(np.isnan(X_tr).any())
        self.assertEqual(prep.selected_feature_names_, ["male", "age", "rs1"])
        # Binary column [0, 1] left unscaled.
        np.testing.assert_allclose(X_tr[:, 0], binary_col)
        # Continuous column Z-scaled to ~0 mean, ~1 std.
        self.assertAlmostEqual(float(X_tr[:, 1].mean()), 0.0, places=5)
        self.assertAlmostEqual(float(X_tr[:, 1].std()), 1.0, places=4)
        # Explicitly unscaled SNP dosage left in {0, 1, 2}.
        np.testing.assert_allclose(X_tr[:, 2], unscaled_snp)

    def test_median_imputation_and_train_only_stats(self):
        X_train = np.array([[1.0, 10.0], [2.0, 20.0], [100.0, 30.0]])
        y_train = np.array([0, 0, 1])
        X_test = np.array([[np.nan, 9999.0]])

        prep = GenoMLPreprocessor(
            impute_strategy="median",
            normalize=False,
            feature_selection_estimators=0,
        )
        prep.fit(X_train, y_train)
        X_test_out = prep.transform(X_test)
        # Median of [1, 2, 100] is 2.0 (unaffected by X_test).
        self.assertAlmostEqual(float(X_test_out[0, 0]), 2.0, places=5)

    def test_confounder_ols_residualization_removes_linear_effect(self):
        rng = np.random.default_rng(1)
        n = 120
        pcs = rng.normal(size=(n, 2))
        signal = rng.normal(size=n)
        # Feature 0 is confounded by PCs; feature 1 is unadjusted clinical.
        X = np.column_stack(
            [
                2.5 * pcs[:, 0] - 1.5 * pcs[:, 1] + 0.3 * signal,
                rng.normal(60.0, 5.0, size=n),
            ]
        )
        y = (signal > 0).astype(int)

        prep = GenoMLPreprocessor(
            normalize=False,
            adjust_normalize=True,
            feature_selection_estimators=0,
        )
        X_tr = prep.fit_transform(
            X,
            y,
            confounders=pcs,
            adjust_mask=np.array([True, False]),
        )
        # Residualized feature 0 is orthogonal to PC1 and PC2.
        corr_pc1 = abs(float(np.corrcoef(X_tr[:, 0], pcs[:, 0])[0, 1]))
        corr_pc2 = abs(float(np.corrcoef(X_tr[:, 0], pcs[:, 1])[0, 1]))
        self.assertLess(corr_pc1, 1e-5)
        self.assertLess(corr_pc2, 1e-5)
        # Unadjusted feature 1 is unchanged.
        np.testing.assert_allclose(X_tr[:, 1], X[:, 1], rtol=1e-5, atol=1e-5)

        with self.assertRaises(ValueError):
            prep.transform(X, confounders=None)

    def test_extratrees_feature_selection_and_vif_pruning(self):
        rng = np.random.default_rng(2)
        n = 120
        y = np.array([0] * 60 + [1] * 60)
        x_sig = y.astype(float) * 2.5 + rng.normal(0.0, 0.5, size=n)
        # Collinear copies of x_sig plus pure noise features.
        X = np.column_stack(
            [
                x_sig,
                x_sig + rng.normal(0.0, 1e-3, size=n),
                x_sig * 2.0 + rng.normal(0.0, 1e-3, size=n),
                rng.normal(size=(n, 8)),
            ]
        )
        names = ["sig_a", "sig_b", "sig_c"] + [f"noise_{i}" for i in range(8)]
        prep = GenoMLPreprocessor(
            feature_selection_estimators=100,
            vif_iterations=2,
            vif_threshold=5.0,
            random_state=2,
        )
        X_tr = prep.fit_transform(X, y, feature_names=names)
        self.assertGreaterEqual(X_tr.shape[1], 1)
        self.assertLess(X_tr.shape[1], X.shape[1])
        # At least one signal feature survives and collinear duplicates are pruned.
        kept_sig = [f for f in prep.selected_feature_names_ if f.startswith("sig_")]
        self.assertEqual(len(kept_sig), 1)
        self.assertGreater(len(prep.feature_importances_), 0)

    def test_candidate_algorithms_helper(self):
        all_algos = get_genoml_candidate_algorithms(include_xgboost=False)
        self.assertEqual(len(all_algos), 11)
        subset = get_genoml_candidate_algorithms(
            algorithms=["AdaBoostClassifier", "LogisticRegression"],
            include_xgboost=False,
        )
        self.assertEqual(
            sorted(subset.keys()),
            ["AdaBoostClassifier", "LogisticRegression"],
        )
        with self.assertRaises(ValueError):
            get_genoml_candidate_algorithms(algorithms=["NotARealModel"])


class TestGenoMLClassifierEndToEnd(unittest.TestCase):
    """End-to-end tests with PPMIDataset, SampleDataset, and PyHealth Trainer."""

    @classmethod
    def setUpClass(cls):
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.root = Path(cls._tmpdir.name)
        cls.ppmi_dir = cls.root / "ppmi"
        cls.pdbp_dir = cls.root / "pdbp"
        generate_synthetic_ppmi(
            cls.ppmi_dir,
            num_patients=160,
            n_snps=15,
            n_transcripts=20,
            n_pcs=4,
            missing_rate=0.06,
            cohort="ppmi",
            seed=42,
        )
        generate_synthetic_ppmi(
            cls.pdbp_dir,
            num_patients=80,
            n_snps=15,
            n_transcripts=20,
            n_pcs=4,
            missing_rate=0.06,
            cohort="pdbp",
            seed=142,
        )
        cls.ppmi_ds = PPMIDataset(
            root=str(cls.ppmi_dir),
            cache_dir=str(cls.root / "ppmi_cache"),
        )
        cls.pdbp_ds = PPMIDataset(
            root=str(cls.pdbp_dir),
            cache_dir=str(cls.root / "pdbp_cache"),
            dataset_name="pdbp",
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmpdir.cleanup()

    def test_multimodal_fit_trainer_evaluate_and_external_pdbp_validation(self):
        task = ParkinsonsPredictionPPMI()
        samples = self.ppmi_ds.set_task(task)
        train_ds, val_ds, test_ds = split_by_patient(
            samples, [0.6, 0.2, 0.2], seed=42
        )
        train_loader = get_dataloader(train_ds, batch_size=32, shuffle=False)
        val_loader = get_dataloader(val_ds, batch_size=32, shuffle=False)
        test_loader = get_dataloader(test_ds, batch_size=32, shuffle=False)

        model = GenoMLClassifier(
            dataset=samples,
            algorithms=[
                "AdaBoostClassifier",
                "LogisticRegression",
                "RandomForestClassifier",
                "GradientBoostingClassifier",
                "SVC",
                "MLPClassifier",
            ],
            metric_max="AUC",
            feature_selection_estimators=50,
            feature_names=self.ppmi_ds.feature_names,
            random_state=42,
        )
        self.assertFalse(model.is_fitted)
        with self.assertRaises(RuntimeError):
            model(**next(iter(test_loader)))

        # Trainer.train() must raise TypeError because fit_outside_trainer=True.
        trainer = Trainer(model=model, metrics=["roc_auc", "pr_auc"])
        with self.assertRaises(TypeError):
            trainer.train(train_dataloader=train_loader, epochs=1)

        model.fit(train_loader, val_loader)
        self.assertTrue(model.is_fitted)
        self.assertIsNotNone(model.best_algorithm_name_)
        self.assertEqual(len(model.competition_results_), 6)
        self.assertGreater(len(model.selected_feature_names), 0)
        self.assertGreater(len(model.feature_importances), 0)

        # Standard PyHealth forward pass contract with labels, without labels,
        # and with embed=True.
        batch = next(iter(test_loader))
        out = model(**batch, embed=True)
        bsz = batch["label"].shape[0]
        self.assertEqual(tuple(out["logit"].shape), (bsz, 1))
        self.assertEqual(tuple(out["y_prob"].shape), (bsz, 1))
        self.assertEqual(tuple(out["y_true"].shape), (bsz, 1))
        self.assertEqual(out["loss"].ndim, 0)
        self.assertTrue(torch.isfinite(out["loss"]).item())
        self.assertEqual(
            tuple(out["embed"].shape),
            (bsz, len(model.selected_feature_names)),
        )
        self.assertTrue(
            bool(((out["y_prob"] >= 0.0) & (out["y_prob"] <= 1.0)).all().item())
        )

        batch_no_label = {k: v for k, v in batch.items() if k != "label"}
        out_infer = model(**batch_no_label)
        self.assertNotIn("loss", out_infer)
        self.assertNotIn("y_true", out_infer)
        torch.testing.assert_close(out_infer["y_prob"], out["y_prob"])

        # PyHealth Trainer.evaluate and Trainer.inference work end-to-end.
        metrics = trainer.evaluate(test_loader)
        self.assertGreater(metrics["roc_auc"], 0.75)
        y_true_inf, y_prob_inf, _ = trainer.inference(test_loader)
        self.assertEqual(len(y_true_inf), len(test_ds))
        self.assertEqual(len(y_prob_inf), len(test_ds))

        # Threshold optimization updates decision_threshold_ in (0, 1).
        thresh = model.optimize_threshold(val_loader)
        self.assertGreater(thresh, 0.0)
        self.assertLess(thresh, 1.0)
        self.assertAlmostEqual(thresh, model.decision_threshold_)

        # External validation on independent PDBP cohort.
        pdbp_samples = self.pdbp_ds.set_task(task)
        pdbp_loader = get_dataloader(pdbp_samples, batch_size=32, shuffle=False)
        pdbp_metrics = trainer.evaluate(pdbp_loader)
        self.assertGreater(pdbp_metrics["roc_auc"], 0.70)

        # Save / load round-trip reproduces identical probabilities.
        ckpt_path = self.root / "genoml_pd.joblib"
        model.save(ckpt_path)
        reloaded = GenoMLClassifier.load(ckpt_path, dataset=samples)
        out_reloaded = reloaded(**batch)
        torch.testing.assert_close(
            out_reloaded["y_prob"].cpu(), out["y_prob"].cpu()
        )
        torch.testing.assert_close(
            out_reloaded["logit"].cpu(), out["logit"].cpu()
        )

    def test_missing_modality_at_inference(self):
        task = ParkinsonsPredictionPPMI()
        samples = self.ppmi_ds.set_task(task)
        train_ds, val_ds, test_ds = split_by_patient(
            samples, [0.6, 0.2, 0.2], seed=7
        )
        model = GenoMLClassifier(
            dataset=samples,
            algorithms=["LogisticRegression", "AdaBoostClassifier"],
            feature_selection_estimators=40,
            random_state=7,
        )
        model.fit(train_ds, val_ds)

        batch = next(iter(get_dataloader(test_ds, batch_size=16, shuffle=False)))

        # Case 1: entire modality tensor replaced with NaN.
        nan_batch = dict(batch)
        nan_batch["transcriptomics"] = torch.full_like(
            batch["transcriptomics"], float("nan")
        )
        out_nan = model(**nan_batch)
        self.assertTrue(torch.isfinite(out_nan["y_prob"]).all().item())
        self.assertTrue(torch.isfinite(out_nan["loss"]).item())

        # Case 2: modality key omitted altogether from batch.
        omitted_batch = {k: v for k, v in batch.items() if k != "transcriptomics"}
        out_omitted = model(**omitted_batch)
        torch.testing.assert_close(out_omitted["y_prob"], out_nan["y_prob"])

    def test_single_modality_and_confounder_adjustment_and_tuning(self):
        # Single-modality clinical model with internal val split and tuning.
        clin_samples = self.ppmi_ds.set_task(
            ParkinsonsPredictionPPMI(modalities=("clinical",))
        )
        clin_model = GenoMLClassifier(
            dataset=clin_samples,
            algorithms=["LogisticRegression", "AdaBoostClassifier"],
            tune=True,
            max_tune=4,
            cv_folds=3,
            feature_selection_estimators=0,
            random_state=11,
        )
        clin_model.fit(clin_samples)
        self.assertTrue(clin_model.is_fitted)
        self.assertIsNotNone(clin_model.tuning_summary_)
        self.assertIn("adopted_tuned", clin_model.tuning_summary_)

        # Multimodal with WGS PC confounders OLS-adjusted strictly on train split.
        conf_samples = self.ppmi_ds.set_task(
            ParkinsonsPredictionPPMI(
                modalities=("clinical", "genetics", "transcriptomics"),
                include_confounders=True,
            )
        )
        tr_ds, va_ds, te_ds = split_by_patient(
            conf_samples, [0.6, 0.2, 0.2], seed=13
        )
        conf_model = GenoMLClassifier(
            dataset=conf_samples,
            algorithms=["LogisticRegression", "RandomForestClassifier"],
            feature_selection_estimators=40,
            random_state=13,
        )
        self.assertEqual(conf_model.confounder_key, "confounders")
        self.assertNotIn("confounders", conf_model.modality_keys)
        conf_model.fit(tr_ds, va_ds)
        self.assertGreater(len(conf_model.preprocessor.adjust_target_positions_), 0)
        te_metrics = Trainer(model=conf_model, metrics=["roc_auc"]).evaluate(
            get_dataloader(te_ds, batch_size=32, shuffle=False)
        )
        self.assertGreater(te_metrics["roc_auc"], 0.70)

    def test_zero_leakage_between_train_and_test(self):
        # Changing test-set feature values must not change preprocessor stats
        # or predictions on an unchanged probe row.
        samples = [
            {
                "patient_id": f"p{i}",
                "clinical": [60.0 + float(i % 10), 35.0 - 10.0 * (i % 2)],
                "genetics": [0.9 * (i % 2) - 0.3, float(i % 3)],
                "label": int(i % 2),
            }
            for i in range(60)
        ]
        ds = create_sample_dataset(
            samples,
            {"clinical": "tensor", "genetics": "tensor"},
            {"label": "binary"},
        )
        train_ds, val_ds, test_ds = split_by_patient(ds, [0.6, 0.2, 0.2], seed=5)
        model = GenoMLClassifier(
            dataset=ds,
            algorithms=["LogisticRegression"],
            feature_selection_estimators=0,
            random_state=5,
        )
        model.fit(train_ds, val_ds)
        probe = next(iter(get_dataloader(test_ds, batch_size=4, shuffle=False)))
        p1 = model(**probe)["y_prob"].clone()

        # Perturb all rows except row 0 wildly; row 0 prediction must be exact.
        perturbed = {
            k: v.clone() if isinstance(v, torch.Tensor) else v
            for k, v in probe.items()
        }
        perturbed["clinical"][1:] = 1e4
        perturbed["genetics"][1:] = float("nan")
        p2 = model(**perturbed)["y_prob"]
        torch.testing.assert_close(p1[:1], p2[:1])

    def test_schema_validation_errors(self):
        # Multiclass dataset must be rejected cleanly.
        mc_samples = [
            {"patient_id": f"p{i}", "clinical": [float(i)], "label": i % 3}
            for i in range(9)
        ]
        mc_ds = create_sample_dataset(
            mc_samples,
            {"clinical": "tensor"},
            {"label": "multiclass"},
        )
        with self.assertRaises(ValueError):
            GenoMLClassifier(dataset=mc_ds)


if __name__ == "__main__":
    unittest.main()
