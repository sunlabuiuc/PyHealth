"""Unit tests for BTY-62 MEDFAIR metrics, model selection, baselines, and task."""

import math
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image

from pyhealth.datasets import (
    ChestXray14Dataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.metrics import (
    medfair_metrics_fn,
    medfair_model_selection_score,
    select_best_checkpoint,
)
from pyhealth.models import GroupDROLoss, MEDFAIRModel, make_group_balanced_sampler
from pyhealth.tasks import ChestXray14FairnessClassification
from pyhealth.trainer import Trainer


class TestMEDFAIRMetrics(unittest.TestCase):
    def test_binary_group_fairness_metrics(self):
        # Group 0: perfect ranking; Group 1: imperfect ranking -> worst_group == 1
        y_true = np.array([0, 0, 1, 1, 0, 0, 1, 1])
        y_prob = np.array([0.1, 0.2, 0.8, 0.9, 0.6, 0.3, 0.4, 0.8])
        groups = np.array([0, 0, 0, 0, 1, 1, 1, 1])

        res = medfair_metrics_fn(y_true, y_prob, groups, threshold=0.5, specificity=0.8)
        self.assertAlmostEqual(res["group_aucs"][0], 1.0)
        self.assertAlmostEqual(res["group_aucs"][1], 0.75)
        self.assertEqual(res["worst_group"], 1)
        self.assertAlmostEqual(res["worst_auc"], 0.75)
        self.assertAlmostEqual(res["auc_gap"], 0.25)
        self.assertAlmostEqual(res["group_fprs"][0], 0.0)
        self.assertAlmostEqual(res["group_fprs"][1], 0.5)
        self.assertAlmostEqual(res["group_fnrs"][0], 0.0)
        self.assertAlmostEqual(res["group_fnrs"][1], 0.5)
        self.assertAlmostEqual(res["fpr_gap"], 0.5)
        self.assertAlmostEqual(res["fnr_gap"], 0.5)
        self.assertAlmostEqual(res["equalized_odds"], 0.5)
        self.assertGreaterEqual(res["overall_ece"], 0.0)
        self.assertLessEqual(res["overall_ece"], 1.0)
        self.assertFalse(math.isnan(res["worst_tpr_at_specificity"]))

    def test_multigroup_and_single_class_group_returns_nan_gracefully(self):
        y_true = np.array([0, 1, 0, 1, 1, 1])
        y_prob = np.array([0.1, 0.9, 0.2, 0.8, 0.7, 0.6])
        groups = np.array([0, 0, 1, 1, 2, 2])

        res = medfair_metrics_fn(y_true, y_prob, groups)
        self.assertTrue(math.isnan(res["group_aucs"][2]))
        self.assertAlmostEqual(res["worst_auc"], 1.0)
        self.assertAlmostEqual(res["auc_gap"], 0.0)

    def test_all_single_class_inputs_and_validation_errors(self):
        res = medfair_metrics_fn(
            np.array([1, 1]), np.array([0.8, 0.2]), np.array([0, 1])
        )
        self.assertTrue(math.isnan(res["overall_auc"]))
        self.assertIsNone(res["worst_group"])
        self.assertTrue(math.isnan(res["equalized_odds"]))

        with self.assertRaises(ValueError):
            medfair_metrics_fn(np.array([0, 1]), np.array([0.5]), np.array([0, 1]))
        with self.assertRaises(ValueError):
            medfair_metrics_fn(np.array([]), np.array([]), np.array([]))

    def test_model_selection_criteria(self):
        candidates = [
            {"epoch": 1, "overall_auc": 0.88, "worst_auc": 0.68, "equalized_odds": 0.70, "loss": 0.45},
            {"epoch": 2, "overall_auc": 0.84, "worst_auc": 0.80, "equalized_odds": 0.90, "loss": 0.35},
        ]
        self.assertEqual(select_best_checkpoint(candidates, "worst_auc")["epoch"], 2)
        self.assertEqual(select_best_checkpoint(candidates, "overall_auc")["epoch"], 1)
        self.assertEqual(select_best_checkpoint(candidates, "equalized_odds")["epoch"], 2)
        self.assertEqual(select_best_checkpoint(candidates, "loss")["epoch"], 2)

        with self.assertRaises(ValueError):
            medfair_model_selection_score(candidates[0], "invalid")
        with self.assertRaises(KeyError):
            medfair_model_selection_score({"worst_auc": 0.5}, "loss")
        with self.assertRaises(ValueError):
            select_best_checkpoint([], "worst_auc")
        with self.assertRaises(ValueError):
            select_best_checkpoint([{"worst_auc": float("nan")}], "worst_auc")


class TestMEDFAIRModels(unittest.TestCase):
    def _make_dataset(self, n: int = 8, in_channels: int = 1):
        torch.manual_seed(0)
        samples = [
            {
                "patient_id": f"p{i}",
                "image": torch.randn(in_channels, 32, 32),
                "sensitive_attr": i % 2,
                "label": i % 2,
            }
            for i in range(n)
        ]
        return create_sample_dataset(
            samples=samples,
            input_schema={"image": "raw", "sensitive_attr": "raw"},
            output_schema={"label": "binary"},
        )

    def test_group_dro_loss_upweights_worst_group_and_handles_missing_group(self):
        dro = GroupDROLoss(
            num_groups=2,
            step_size=0.5,
            group_counts=[100, 10],
            adj=1.0,
            normalize_loss=True,
        )
        losses = torch.tensor([0.1, 0.2, 2.0, 2.5])
        groups = torch.tensor([0, 0, 1, 1])
        val = dro(losses, groups, update_weights=True)
        self.assertTrue(torch.isfinite(val))
        self.assertAlmostEqual(float(dro.adv_probs.sum()), 1.0, places=5)
        self.assertGreater(float(dro.adv_probs[1]), float(dro.adv_probs[0]))

        # Missing group 1 in a batch must not produce NaN or mutate when update_weights=False
        before = dro.adv_probs.clone()
        val_single = dro(
            torch.tensor([0.5, 0.6]),
            torch.tensor([0, 0]),
            update_weights=False,
        )
        self.assertTrue(torch.isfinite(val_single))
        self.assertTrue(torch.equal(before, dro.adv_probs))

        with self.assertRaises(ValueError):
            GroupDROLoss(num_groups=1)
        with self.assertRaises(ValueError):
            GroupDROLoss(num_groups=2, group_counts=[1, 2, 3])

    def test_medfair_model_methods_forward_backward_and_trainer(self):
        ds = self._make_dataset(n=8, in_channels=1)
        loader = get_dataloader(ds, batch_size=4, shuffle=False)

        for method in ("erm", "group_dro", "domain_ind"):
            with self.subTest(method=method):
                model = MEDFAIRModel(
                    dataset=ds,
                    method=method,
                    backbone="simple_cnn",
                    num_groups=2,
                    in_channels=1,
                )
                batch = next(iter(loader))
                out = model(**batch)
                self.assertEqual(tuple(out["y_prob"].shape), (4, 1))
                self.assertTrue(torch.isfinite(out["loss"]))
                out["loss"].backward()

                # Inference without labels
                eval_out = model(
                    image=batch["image"], sensitive_attr=batch["sensitive_attr"]
                )
                self.assertNotIn("loss", eval_out)
                self.assertEqual(tuple(eval_out["y_prob"].shape), (4, 1))

                # Compatible with PyHealth Trainer
                trainer = Trainer(model=model, device="cpu", enable_logging=False)
                trainer.train(train_dataloader=loader, epochs=1)
                scores = trainer.evaluate(loader)
                self.assertIn("loss", scores)

    def test_medfair_backbones_and_validation(self):
        ds_rgb = self._make_dataset(n=4, in_channels=3)
        for backbone in ("resnet18", "densenet121"):
            model = MEDFAIRModel(
                dataset=ds_rgb,
                method="erm",
                backbone=backbone,
                in_channels=3,
                pretrained=False,
            )
            out = model(image=torch.randn(2, 3, 64, 64))
            self.assertEqual(tuple(out["y_prob"].shape), (2, 1))

        # 1-channel ResNet/DenseNet stem adaptation
        ds_gray = self._make_dataset(n=4, in_channels=1)
        for backbone in ("resnet18", "densenet121"):
            model = MEDFAIRModel(
                dataset=ds_gray,
                method="erm",
                backbone=backbone,
                in_channels=1,
                pretrained=False,
            )
            out = model(image=torch.randn(2, 1, 64, 64))
            self.assertEqual(tuple(out["y_prob"].shape), (2, 1))

        with self.assertRaises(ValueError):
            MEDFAIRModel(ds_gray, method="unknown", backbone="simple_cnn")
        with self.assertRaises(ValueError):
            MEDFAIRModel(ds_gray, method="erm", backbone="unknown")
        with self.assertRaises(ValueError):
            MEDFAIRModel(ds_gray, method="erm", backbone="simple_cnn", num_groups=1)

    def test_group_balanced_sampler(self):
        ds = [
            {"sensitive_attr": 0, "label": 0} for _ in range(8)
        ] + [{"sensitive_attr": 1, "label": 1} for _ in range(2)]
        sampler = make_group_balanced_sampler(ds)
        self.assertEqual(len(sampler), 10)
        # Minority group samples get 4x higher weight than majority group samples
        self.assertAlmostEqual(
            float(sampler.weights[8] / sampler.weights[0]), 4.0
        )

        # Group-only balancing (label_key=None) and tensor values
        ds_tensors = [
            {"sensitive_attr": torch.tensor(0)},
            {"sensitive_attr": torch.tensor(0)},
            {"sensitive_attr": torch.tensor(1)},
        ]
        sampler_g = make_group_balanced_sampler(ds_tensors, label_key=None, num_samples=6)
        self.assertEqual(len(sampler_g), 6)
        self.assertAlmostEqual(
            float(sampler_g.weights[2] / sampler_g.weights[0]), 2.0
        )

        with self.assertRaises(ValueError):
            make_group_balanced_sampler([])


class TestChestXray14FairnessTask(unittest.TestCase):
    def test_sensitive_attribute_encodings_and_validation(self):
        patient = SimpleNamespace(
            patient_id="p1",
            get_events=lambda event_type: [
                {"path": "a.png", "cardiomegaly": "1", "patient_sex": "M", "patient_age": "15"},
                {"path": "b.png", "cardiomegaly": "0", "patient_sex": "F", "patient_age": "35"},
                {"path": "c.png", "cardiomegaly": "1", "patient_sex": "M", "patient_age": "55"},
                {"path": "d.png", "cardiomegaly": "0", "patient_sex": "F", "patient_age": "72"},
                {"path": "e.png", "cardiomegaly": "1", "patient_sex": "F", "patient_age": "85"},
                {"path": "f.png", "cardiomegaly": "0", "patient_sex": None, "patient_age": "bad"},
            ],
        )

        sex_task = ChestXray14FairnessClassification("cardiomegaly", "sex")
        sex_samples = sex_task(patient)
        self.assertEqual([s["sensitive_attr"] for s in sex_samples], [0, 1, 0, 1, 1])

        age_bin_task = ChestXray14FairnessClassification("cardiomegaly", "age_binary")
        age_bin_samples = age_bin_task(patient)
        self.assertEqual([s["sensitive_attr"] for s in age_bin_samples], [0, 0, 0, 1, 1])

        age_multi_task = ChestXray14FairnessClassification("cardiomegaly", "age_multi")
        self.assertEqual(age_multi_task.num_groups, 5)
        age_multi_samples = age_multi_task(patient)
        self.assertEqual([s["sensitive_attr"] for s in age_multi_samples], [0, 1, 2, 3, 4])

        with self.assertRaises(ValueError):
            ChestXray14FairnessClassification("not_a_disease")
        with self.assertRaises(ValueError):
            ChestXray14FairnessClassification("cardiomegaly", "invalid_attr")

    def test_end_to_end_on_chestxray14_test_resources(self):
        root = Path(__file__).parent.parent.parent / "test-resources" / "core" / "chestxray14"
        with open(root / "Data_Entry_2017_v2020.csv", "r") as f:
            lines = f.readlines()[1:]
        created_imgs = []
        try:
            for line in lines:
                name = line.split(",")[0]
                img_path = root / "images" / name
                Image.fromarray(
                    np.random.randint(0, 256, (64, 64), dtype=np.uint8)
                ).save(img_path)
                created_imgs.append(img_path)

            with tempfile.TemporaryDirectory() as cache_dir:
                ds = ChestXray14Dataset(root, cache_dir=cache_dir)
                task = ChestXray14FairnessClassification("cardiomegaly", "sex")
                samples = ds.set_task(task)
                try:
                    self.assertEqual(len(samples), 10)
                    groups = {int(samples[i]["sensitive_attr"]) for i in range(len(samples))}
                    self.assertEqual(groups, {0, 1})
                finally:
                    samples.close()
        finally:
            meta_csv = root / "chestxray14-metadata-pyhealth.csv"
            if meta_csv.exists():
                meta_csv.unlink()
            for p in created_imgs:
                if p.exists():
                    p.unlink()


if __name__ == "__main__":
    unittest.main()
