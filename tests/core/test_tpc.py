"""Fast unit tests for the TPC model. All data is small and synthetic."""

import json
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from examples.eicu_los_tpc import (
    main as clinical_main,
)
from examples.eicu_los_tpc import (
    preflight,
    results_markdown,
    run_experiments,
    train_configuration,
)
from examples.synthetic_icu_los_tpc import (
    build_dataset,
    los_metrics,
    make_synthetic_samples,
    train_and_eval,
)
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import TPC, TPCLayer
from pyhealth.models.tpc import (
    MAX_LOS_DAYS,
    MIN_LOS_DAYS,
    MyBatchNorm1d,
    asymmetric_msle_loss,
    compute_decay_indicators,
    huber_log_loss,
    msle_loss,
    per_stay_loss,
    prepare_time_series,
)
from pyhealth.tasks import TPCDayOne
from tests.core.test_yaib_eicu import _lab
from tests.core.test_yaib_eicu import _patient as eicu_patient
from tests.core.test_yaib_mimic4 import (
    T0,
    _admission,
)
from tests.core.test_yaib_mimic4 import (
    _patient as mimic_patient,
)

STEPS, FEATS, STATIC, DIAG = 6, 3, 2, 5


def _make_dataset(n: int = 4):
    g = torch.Generator().manual_seed(0)
    samples = []
    for i in range(n):
        samples.append(
            {
                "patient_id": f"p{i}",
                "visit_id": f"v{i}",
                "ts": torch.randn(STEPS, FEATS, generator=g).tolist(),
                "decay": torch.rand(STEPS, FEATS, generator=g).tolist(),
                "static": torch.randn(STATIC, generator=g).tolist(),
                "diag": (torch.rand(DIAG, generator=g) > 0.5).float().tolist(),
                "los": 1.0 + i,
            }
        )
    return create_sample_dataset(
        samples=samples,
        input_schema={
            "ts": "tensor",
            "decay": "tensor",
            "static": "tensor",
            "diag": "tensor",
        },
        output_schema={"los": "regression"},
        dataset_name="tpc_test",
        in_memory=True,
    )


def _small_model(dataset, **kwargs):
    params = {
        "value_key": "ts",
        "decay_key": "decay",
        "temporal_channels": 3,
        "pointwise_channels": 4,
        "num_layers": 2,
        "kernel_size": 3,
        "final_fc_size": 5,
        "main_dropout": 0.0,
        "temporal_dropout": 0.0,
    }
    params.update(kwargs)
    return TPC(dataset, **params)


class TestTPC(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset = _make_dataset()
        cls.batch = next(iter(get_dataloader(cls.dataset, batch_size=4)))

    def test_instantiation(self):
        model = _small_model(self.dataset)
        self.assertEqual(model.mode, "regression")
        self.assertEqual(len(model.layers), 2)

    def test_no_temporary_directory(self):
        with patch("pyhealth.datasets.sample_dataset.tempfile.mkdtemp") as mkdtemp:
            _make_dataset()
        mkdtemp.assert_not_called()

    def test_forward_shapes_and_keys(self):
        model = _small_model(self.dataset)
        out = model(**self.batch)
        for key in ("loss", "y_prob", "y_true", "logit"):
            self.assertIn(key, out)
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertEqual(out["y_true"].shape, (4, 1))
        self.assertEqual(out["loss"].dim(), 0)

    def test_forward_sequence_shape_and_bounds(self):
        model = _small_model(self.dataset)
        seq = model.forward_sequence(**self.batch)
        self.assertEqual(seq.shape, (4, STEPS))
        self.assertTrue(bool((seq >= MIN_LOS_DAYS).all()))
        self.assertTrue(bool((seq <= MAX_LOS_DAYS).all()))

    def test_with_static_and_diagnoses(self):
        model = _small_model(self.dataset, static_key="static", diag_key="diag")
        out = model(**self.batch)
        self.assertEqual(out["y_prob"].shape, (4, 1))

    def test_no_decay_ablation(self):
        model = _small_model(self.dataset, decay_key=None)
        out = model(**self.batch)
        self.assertEqual(out["y_prob"].shape, (4, 1))

    def test_mse_loss_option(self):
        model = _small_model(self.dataset, loss="mse")
        self.assertTrue(torch.isfinite(model(**self.batch)["loss"]))

    def test_gradients_flow(self):
        model = _small_model(self.dataset, static_key="static", diag_key="diag")
        model(**self.batch)["loss"].backward()
        # BaseModel keeps an empty `_dummy_param` only to track the device.
        grads = [
            p.grad
            for name, p in model.named_parameters()
            if p.requires_grad and name != "_dummy_param"
        ]
        self.assertTrue(all(g is not None for g in grads))
        self.assertTrue(any(bool(g.abs().sum() > 0) for g in grads))

    def test_causality(self):
        """Changing the last hour must not change earlier predictions."""
        model = _small_model(self.dataset).eval()
        batch = {k: v.clone() for k, v in self.batch.items() if torch.is_tensor(v)}
        base = model.forward_sequence(**batch)
        batch["ts"][:, -1, :] += 10.0
        changed = model.forward_sequence(**batch)
        self.assertTrue(torch.allclose(base[:, :-1], changed[:, :-1], atol=1e-5))

    def test_layer_feature_growth(self):
        layer = TPCLayer(2, num_features=3, temporal_channels=4, pointwise_channels=5)
        h = torch.randn(2, 3 + 5, 5, STEPS)  # R^2 = F + Z, C = Y + 1
        x, decay = torch.randn(2, 3, STEPS), torch.rand(2, 3, STEPS)
        prev_temp = torch.randn(2, 3 * 4, STEPS)  # previous layer: R=F, Y=4
        h_next, point, temp_out = layer(
            h, x, decay, None, None, [torch.randn(2, 5, STEPS)], prev_temp
        )
        self.assertEqual(h_next.shape, (2, 3 + 5 * 2, 5, STEPS))
        self.assertEqual(point.shape, (2, 5, STEPS))
        self.assertEqual(temp_out.shape, (2, (3 + 5) * 4, STEPS))

    def test_dilation_schedules(self):
        schedules = {
            "official": [1, 3, 6, 9],
            "paper": [1, 2, 3, 4],
            "constant": [1, 1, 1, 1],
            "linear": [1, 2, 3, 4],
            "exponential": [1, 2, 4, 8],
        }
        for schedule, expected in schedules.items():
            with self.subTest(schedule=schedule):
                model = _small_model(
                    self.dataset,
                    num_layers=4,
                    kernel_size=4,
                    dilation_schedule=schedule,
                ).eval()
                self.assertEqual([layer.dilation for layer in model.layers], expected)
                seq = model.forward_sequence(**self.batch)
                changed_batch = dict(self.batch)
                changed_batch["ts"] = self.batch["ts"].clone()
                changed_batch["ts"][:, -1] += 10
                changed = model.forward_sequence(**changed_batch)
                torch.testing.assert_close(seq[:, :-1], changed[:, :-1])
                self.assertEqual(seq.shape, (4, STEPS))
        with self.assertRaises(ValueError):
            _small_model(self.dataset, dilation_schedule="bad")

    def test_loss_modes_and_gradients(self):
        for mode, helper in (
            ("msle", msle_loss),
            ("mse", torch.nn.functional.mse_loss),
            ("asymmetric_msle", asymmetric_msle_loss),
            ("huber_log", huber_log_loss),
        ):
            with self.subTest(loss=mode):
                model = _small_model(self.dataset, loss=mode)
                out = model(**self.batch)
                torch.testing.assert_close(
                    out["loss"], helper(out["y_prob"], out["y_true"])
                )
                out["loss"].backward()
                self.assertTrue(torch.isfinite(model.final2.weight.grad).all())
                self.assertGreater(model.final2.weight.grad.abs().sum().item(), 0)

    def test_internal_preprocessing(self):
        model = _small_model(
            self.dataset,
            observed_key="decay",
            decay_key=None,
            decay_base=0.5,
            lab_indices=[1, 2],
            forward_fill_labs=False,
        ).eval()
        values, decay = prepare_time_series(
            self.batch["ts"], self.batch["decay"] > 0.5, 0.5, [1, 2], False
        )
        batch = dict(self.batch)
        batch["decay"] = self.batch["decay"] > 0.5
        internal = model.forward_sequence(**batch)
        model.observed_key = None
        model.decay_key = "decay"
        batch.update(ts=values, decay=decay)
        torch.testing.assert_close(internal, model.forward_sequence(**batch))

    def test_extreme_logits_have_finite_gradients(self):
        model = _small_model(self.dataset).eval()
        with torch.no_grad():
            model.final2.weight.zero_()
            model.final2.bias.fill_(1000)
        out = model(**self.batch)
        self.assertTrue((out["y_prob"] == MAX_LOS_DAYS).all())
        out["loss"].backward()
        self.assertTrue(torch.isfinite(model.final2.bias.grad).all())

    def test_invalid_configuration(self):
        for config in (
            {"loss": "bad"},
            {"num_layers": 0},
            {"decay_base": 0},
            {"huber_delta": 0},
            {"underprediction_weight": 0.5},
            {"forward_fill_labs": False},
            {"num_layers": 2, "kernel_size": 1},
        ):
            with self.subTest(config=config), self.assertRaises(ValueError):
                _small_model(self.dataset, **config)

    def test_time_features(self):
        model = _small_model(self.dataset, time_key="ts")  # reuse (time, F) input
        out = model(**self.batch)
        self.assertEqual(out["y_prob"].shape, (4, 1))

    def test_wrong_mode_raises(self):
        samples = [
            {
                "patient_id": f"p{i}",
                "visit_id": f"v{i}",
                "ts": torch.randn(STEPS, FEATS).tolist(),
                "decay": torch.rand(STEPS, FEATS).tolist(),
                "label": i % 2,
            }
            for i in range(2)
        ]
        ds = create_sample_dataset(
            samples=samples,
            input_schema={"ts": "tensor", "decay": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="tpc_bad_mode",
            in_memory=True,
        )
        with self.assertRaises(ValueError):
            TPC(ds, value_key="ts", decay_key="decay")

    def test_missing_key_raises(self):
        with self.assertRaises(ValueError):
            TPC(self.dataset, value_key="nope")

    def test_normalized_labels_raise(self):
        ds = create_sample_dataset(
            samples=[
                {"ts": torch.ones(STEPS, FEATS).tolist(), "los": label}
                for label in (1.0, 2.0)
            ],
            input_schema={"ts": "tensor"},
            output_schema={"los": ("regression", {"normalization": "minmax"})},
            in_memory=True,
        )
        with self.assertRaisesRegex(ValueError, "unnormalized"):
            TPC(ds, value_key="ts", decay_key=None)


class TestHelpers(unittest.TestCase):
    def test_preparation_and_decay_bases(self):
        values = torch.tensor(
            [[[float("nan"), 2.0], [4.0, float("nan")], [float("nan"), float("nan")]]]
        )
        observed = torch.isfinite(values)
        for base in (0.5, 0.75, 0.9):
            filled, decay = prepare_time_series(values, observed, base, [1], False)
            torch.testing.assert_close(
                filled, torch.tensor([[[0.0, 2.0], [4.0, 0.0], [4.0, 0.0]]])
            )
            torch.testing.assert_close(
                decay, torch.tensor([[[0.0, 1.0], [1.0, base], [base, base**2]]])
            )
        filled, _ = prepare_time_series(values, observed)
        self.assertEqual(filled[0, 2, 1].item(), 2.0)

    def test_invalid_helper_arguments(self):
        y = torch.ones(2)
        for invoke in (
            lambda: compute_decay_indicators(torch.ones(1, 2, 3), 0),
            lambda: compute_decay_indicators(torch.ones(2, 3)),
            lambda: prepare_time_series(torch.ones(1, 2, 3), torch.ones(1, 2, 2)),
            lambda: prepare_time_series(
                torch.ones(1, 2, 3), torch.ones(1, 2, 3), lab_indices=[3]
            ),
            lambda: prepare_time_series(
                torch.full((1, 2, 3), float("nan")), torch.ones(1, 2, 3)
            ),
            lambda: msle_loss(y, y, eps=0),
            lambda: msle_loss(y, y[:, None]),
            lambda: asymmetric_msle_loss(y, y, float("inf")),
            lambda: huber_log_loss(y, y, delta=0),
        ):
            with self.assertRaises(ValueError):
                invoke()

    def test_asymmetric_proportional_error(self):
        target = torch.tensor([2.0])
        under = asymmetric_msle_loss(torch.tensor([1.0]), target, 3)
        over = asymmetric_msle_loss(torch.tensor([4.0]), target, 3)
        torch.testing.assert_close(under, 3 * over)
        pred = torch.tensor([1.0, 4.0], requires_grad=True)
        truth = target.expand_as(pred)
        torch.testing.assert_close(
            asymmetric_msle_loss(pred, truth, 1), msle_loss(pred, truth)
        )
        asymmetric_msle_loss(pred, truth).backward()
        self.assertLess(pred.grad[0].item(), 0)
        self.assertGreater(pred.grad[1].item(), 0)

    def test_huber_log_transition(self):
        residual = torch.tensor([0.5, 2.0])
        pred = residual.exp().requires_grad_()
        loss = huber_log_loss(pred, torch.ones(2), delta=1)
        torch.testing.assert_close(loss, torch.tensor((0.125 + 1.5) / 2))
        loss.backward()
        self.assertTrue(torch.isfinite(pred.grad).all())
        self.assertLess(loss.item(), msle_loss(pred, torch.ones(2)).item())

    def test_log_loss_clamping(self):
        for helper in (msle_loss, asymmetric_msle_loss, huber_log_loss):
            pred = torch.tensor([0.0, 2.0], requires_grad=True)
            loss = helper(pred, torch.tensor([0.0, 1.0]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(pred.grad).all())

    def test_decay_indicators(self):
        obs = torch.tensor([[[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]]])
        out = compute_decay_indicators(obs)
        self.assertEqual(out.shape, obs.shape)
        self.assertAlmostEqual(out[0, 0, 0].item(), 1.0)
        self.assertAlmostEqual(out[0, 2, 0].item(), 0.75**2, places=5)
        self.assertEqual(out[0, 0, 1].item(), 0.0)  # never observed yet
        self.assertAlmostEqual(out[0, 2, 1].item(), 1.0)

    def test_msle(self):
        y = torch.tensor([1.0, 2.0])
        self.assertAlmostEqual(msle_loss(y, y).item(), 0.0, places=6)
        self.assertGreater(msle_loss(y, y * 2).item(), 0.0)

    def test_msle_penalises_proportional_error(self):
        short = msle_loss(torch.tensor([3.0]), torch.tensor([1.0]))
        long = msle_loss(torch.tensor([32.0]), torch.tensor([30.0]))
        self.assertGreater(short.item(), long.item())


class TestSyntheticExample(unittest.TestCase):
    def test_preprocessing_changes_only_labs(self):
        filled = make_synthetic_samples(3, 7)
        unfilled = make_synthetic_samples(3, 7, forward_fill_labs=False)
        slower_decay = make_synthetic_samples(3, 7, decay_base=0.9)
        for original, no_fill, slower in zip(filled, unfilled, slower_decay):
            self.assertEqual(original["los"], no_fill["los"])
            self.assertEqual(original["decay"], no_fill["decay"])
            self.assertEqual(original["time_series"], slower["time_series"])
            x = np.array(original["time_series"])
            other = np.array(no_fill["time_series"])
            observed = np.array(original["decay"]) == 1
            np.testing.assert_array_equal(x[:, :4], other[:, :4])
            np.testing.assert_array_equal(x[observed], other[observed])
            self.assertTrue((other[:, 4:][~observed[:, 4:]] == 0).all())

    def test_metrics_bias_and_long_stays(self):
        truth = np.array([1.0, 2.0, 6.0, 8.0])
        pred = truth / 2
        metrics = los_metrics(truth, pred)
        self.assertEqual(metrics["MAPE"], 50)
        self.assertEqual(metrics["Bias"], -2.125)
        self.assertEqual(metrics["LongMAD"], 3.5)
        self.assertEqual(metrics["LongBias"], -3.5)
        self.assertEqual(metrics["LongN"], 2)
        self.assertAlmostEqual(metrics["MSLE"], np.log(2) ** 2)
        for invalid in (np.zeros(4), np.full(4, np.nan)):
            with self.assertRaises(ValueError):
                los_metrics(truth, invalid)
        with self.assertRaises(ValueError):
            los_metrics(truth[:2], pred[:2])

    def test_training_is_reproducible(self):
        samples = make_synthetic_samples(4, 0)
        for sample, label in zip(samples, (1.0, 2.0, 6.0, 8.0)):
            sample["los"] = label
        train = build_dataset(samples, "train")
        test = build_dataset(samples, "test", training=train)
        self.assertIs(train.input_processors["decay"], test.input_processors["decay"])
        params = {
            "num_layers": 1,
            "temporal_channels": 2,
            "pointwise_channels": 2,
            "final_fc_size": 3,
            "main_dropout": 0.2,
        }
        first = train_and_eval(train, test, 1, 0.0023, 0, **params)
        second = train_and_eval(train, test, 1, 0.0023, 0, **params)
        self.assertEqual(first, second)


class TestClinicalPreparation(unittest.TestCase):
    def test_eicu_day_one_window_and_label(self):
        task = TPCDayOne("eicu")
        patient = eicu_patient(
            hours=240,
            extra=(
                _lab(23 * 60 + 59, "creatinine", 1.0),
                _lab(24 * 60 + 1, "creatinine", 10.0),
            ),
        )
        sample = task(patient)[0]
        crea = task.feature_names.index("crea")
        self.assertEqual(sample["time_series"].shape, (24, 48))
        self.assertEqual(sample["time_series"][23, crea], 1)
        self.assertTrue(sample["observed"][23, crea])
        self.assertFalse(sample["observed"][0, crea])
        self.assertEqual(sample["los"], 9)
        self.assertIn(crea, task.lab_indices)
        self.assertNotIn(task.feature_names.index("hr"), task.lab_indices)

    def test_mimic_day_one_window(self):
        task = TPCDayOne("mimic4")
        patient = mimic_patient(
            stays=[(10, 1, T0, 48, range(48))], admissions=[_admission()]
        )
        sample = task(patient)[0]
        self.assertEqual(sample["time_series"].shape, (24, 48))
        self.assertEqual(sample["los"], 1)
        self.assertEqual(sample["visit_id"], "10")

    def test_short_stay_and_invalid_source(self):
        self.assertEqual(TPCDayOne("eicu")(eicu_patient(hours=24)), [])
        task = TPCDayOne("eicu")
        for hours, expected in ((48.5, 24.5 / 24), (24.25, 1 / 48)):
            with self.subTest(hours=hours):
                self.assertAlmostEqual(
                    task(eicu_patient(hours=hours))[0]["los"], expected
                )
        with self.assertRaises(ValueError):
            TPCDayOne("unsupported")

    def test_preparation_does_not_load_or_train(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "plan"
            with (
                patch("examples.eicu_los_tpc.eICUDataset") as dataset,
                patch("examples.eicu_los_tpc.TPC") as model,
            ):
                clinical_main(
                    ["--prepare-only", "--all-configs", "--output-dir", str(output)]
                )
            dataset.assert_not_called()
            model.assert_not_called()
            plan = json.loads((output / "plan.json").read_text())
            self.assertEqual(plan["clinical_experiments"], "NOT_RUN")
            self.assertEqual(plan["clinical_results"], "PENDING")
            self.assertEqual(plan["results"], {})
            self.assertEqual(len(plan["configurations"]), 45)
            table = (output / "results.md").read_text()
            self.assertIn("| baseline | PENDING", table)
            self.assertNotIn("+/-", table)
            with self.assertRaises(FileExistsError):
                clinical_main(["--output-dir", str(output)])
        self.assertFalse(output.exists())

    def test_run_failure_is_explicit_and_persistent(self):
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "failed"
            with (
                patch("examples.eicu_los_tpc.preflight"),
                patch(
                    "examples.eicu_los_tpc.run_experiments",
                    side_effect=RuntimeError("synthetic unit-test failure"),
                ),
                self.assertRaisesRegex(RuntimeError, "synthetic unit-test failure"),
            ):
                clinical_main(
                    [
                        "--run",
                        "--root",
                        temporary,
                        "--data-version",
                        "unit-fixture",
                        "--output-dir",
                        str(output),
                    ]
                )
            status = json.loads((output / "results.json").read_text())
            self.assertEqual(status["status"], "FAILED")
            self.assertEqual(status["clinical_experiments"], "INCOMPLETE")
            self.assertEqual(status["clinical_results"], "PENDING")

    def test_preflight_missing_files_and_join(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaisesRegex(FileNotFoundError, "no download"):
                preflight(root, "eicu")
            for name in (
                "hosp/patients",
                "hosp/admissions",
                "icu/icustays",
                "hosp/labevents",
                "icu/chartevents",
                "icu/outputevents",
            ):
                path = root / f"{name}.csv"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
            with self.assertRaisesRegex(FileNotFoundError, "d_labitems"):
                preflight(root, "mimic4")
            (root / "hosp/d_labitems.csv").touch()
            preflight(root, "mimic4")

    def test_incomplete_results_stay_pending(self):
        runs = [
            {
                "seed": seed,
                "test": {
                    **{
                        metric: float(seed + 1)
                        for metric in (
                            "MAD",
                            "MAPE",
                            "MSLE",
                            "R2",
                            "Bias",
                            "LongMAD",
                            "LongBias",
                        )
                    },
                    "LongN": 2,
                },
            }
            for seed in range(3)
        ]
        incomplete = results_markdown({"base": runs[:2]}, ["base"], [0, 1, 2])
        self.assertIn("| base | PENDING", incomplete)
        complete = results_markdown({"base": runs}, ["base"], [0, 1, 2])
        self.assertIn("2.000 +/- 1.000", complete)

    def test_synthetic_checkpoint_round_trip(self):
        task = TPCDayOne("eicu")
        samples = []
        for i, label in enumerate((1.0, 2.0, 6.0, 8.0)):
            values = np.full((24, 48), float(i + 1), dtype=np.float32)
            values[0, 0] = np.nan
            samples.append(
                {
                    "patient_id": f"unit{i}",
                    "visit_id": str(i),
                    "time_series": values,
                    "observed": np.isfinite(values),
                    "static": [60 + i, 1, 180, 80],
                    "los": label,
                }
            )
        train = create_sample_dataset(samples, task.input_schema, task.output_schema)
        heldout = [
            {
                **sample,
                "patient_id": f"heldout{i}",
                "visit_id": f"heldout{i}",
                "time_series": sample["time_series"] + 1000,
            }
            for i, sample in enumerate(samples)
        ]
        test = create_sample_dataset(
            heldout,
            task.input_schema,
            task.output_schema,
            input_processors=train.input_processors,
            output_processors=train.output_processors,
        )
        self.assertAlmostEqual(test.input_processors["time_series"].center[1], 2.5)
        self.assertGreater(test[0]["time_series"][1, 1], 500)
        self.assertTrue(torch.isnan(test[0]["time_series"][0, 0]))
        self.assertFalse(test[0]["observed"][0, 0])
        args = Namespace(epochs=1, batch_size=4, device="cpu")
        with tempfile.TemporaryDirectory() as temporary:
            checkpoint = Path(temporary) / "unit.pt"
            result = train_configuration(
                (train, test, test), task, {"num_layers": 1}, 0, args, checkpoint
            )
            self.assertTrue(checkpoint.is_file())
            self.assertEqual(result["best_epoch"], 1)
            self.assertEqual(result["samples"]["test"], 4)
            self.assertTrue(np.isfinite(result["test"]["MSLE"]))
            args = Namespace(
                cpu_threads=1,
                dataset="eicu",
                root=Path(temporary),
                cache_dir=Path(temporary) / "cache",
                dev=False,
                num_workers=1,
                seeds=[0, 1, 2],
                output_dir=Path(temporary),
            )
            plan = {"configurations": {"baseline": {}}, "results": {}}
            with (
                patch("examples.eicu_los_tpc.eICUDataset") as source,
                patch(
                    "examples.eicu_los_tpc.train_configuration",
                    side_effect=[{**result, "seed": seed} for seed in args.seeds],
                ),
            ):
                source.return_value.set_task.return_value = (train, test, test)
                run_experiments(args, plan)
                self.assertEqual(source.return_value.set_task.call_count, 3)
                split = source.return_value.set_task.call_args.kwargs["split"]
                self.assertEqual(split.seed, 2)
            saved = json.loads((args.output_dir / "results.json").read_text())
            self.assertEqual(saved["status"], "COMPLETED")
            self.assertEqual(len(saved["results"]["baseline"]), 3)
            self.assertIn("+/-", (args.output_dir / "results.md").read_text())
            normalization = json.loads(
                (args.output_dir / "preprocessing_seed2.json").read_text()
            )
            self.assertAlmostEqual(
                normalization["inputs"]["time_series"]["center"][1], 2.5
            )
        self.assertFalse(checkpoint.exists())


class TestTPCPaperOptions(unittest.TestCase):
    @staticmethod
    def _make_multitask_dataset(
        mortality_schema: str = "binary",
        seq_labels: bool = False,
        normalized_los: bool = False,
    ):
        g = torch.Generator().manual_seed(11)
        samples = []
        for i in range(4):
            mask = [1.0] * (2 + i) + [0.0] * (STEPS - (2 + i))
            if seq_labels:
                los = [1.0 + i + 0.1 * t for t in range(STEPS)]
                mort = [float(i % 2)] * STEPS if mortality_schema == "tensor" else i % 2
            else:
                los = 1.0 + i
                mort = i % 2
            samples.append(
                {
                    "patient_id": f"mp{i}",
                    "visit_id": f"mv{i}",
                    "ts": torch.randn(STEPS, FEATS, generator=g).tolist(),
                    "decay": torch.rand(STEPS, FEATS, generator=g).tolist(),
                    "static": torch.randn(STATIC, generator=g).tolist(),
                    "diag": (torch.rand(DIAG, generator=g) > 0.5).float().tolist(),
                    "mask": mask,
                    "los": los,
                    "mortality": mort,
                }
            )
        los_schema: object = (
            ("regression", {"normalization": "minmax"})
            if normalized_los
            else ("tensor" if seq_labels else "regression")
        )
        return create_sample_dataset(
            samples=samples,
            input_schema={
                "ts": "tensor",
                "decay": "tensor",
                "static": "tensor",
                "diag": "tensor",
                "mask": "tensor",
            },
            output_schema={"los": los_schema, "mortality": mortality_schema},
            dataset_name="tpc_multitask_test",
            in_memory=True,
        )

    def test_mybatchnorm1d_eval_uses_batch_stats_and_freezes_running(self):
        bn = MyBatchNorm1d(4)
        x_train = torch.randn(3, 4, STEPS)
        _ = bn(x_train)
        running_mean_before = bn.running_mean.clone()
        running_var_before = bn.running_var.clone()
        batches_before = bn.num_batches_tracked.clone()

        bn.eval()
        shifted = torch.randn(3, 4, STEPS) + 25.0
        out = bn(shifted)
        self.assertTrue(torch.allclose(out.mean(dim=(0, 2)), torch.zeros(4), atol=1e-4))
        torch.testing.assert_close(bn.running_mean, running_mean_before)
        torch.testing.assert_close(bn.running_var, running_var_before)
        torch.testing.assert_close(bn.num_batches_tracked, batches_before)

        # Momentum=None branch and 2D input
        bn_cma = MyBatchNorm1d(4, momentum=None)
        out_2d = bn_cma(torch.randn(3, 4))
        self.assertEqual(out_2d.shape, (3, 4))

        # B * T == 1 falls back to running stats safely when tracking stats,
        # and raises ValueError when track_running_stats=False.
        bn.eval()
        out_single = bn(torch.randn(1, 4, 1))
        self.assertTrue(torch.isfinite(out_single).all())
        bn_no_track = MyBatchNorm1d(4, track_running_stats=False).eval()
        with self.assertRaises(ValueError):
            bn_no_track(torch.randn(1, 4, 1))

        for bad in (torch.randn(4), torch.randn(2, 4, 3, 2)):
            with self.assertRaises(ValueError):
                bn(bad)

    def test_batchnorm_variants_on_tpc(self):
        ds = _make_dataset()
        batch = next(iter(get_dataloader(ds, batch_size=4)))
        for mode in ("mybatchnorm", "none"):
            with self.subTest(batchnorm=mode):
                model = _small_model(ds, batchnorm=mode)
                out = model(**batch)
                self.assertTrue(torch.isfinite(out["loss"]))
                out["loss"].backward()
                self.assertTrue(torch.isfinite(model.final2.weight.grad).all())

                # Verify eval-mode causality: "none" is strictly causal, while
                # "mybatchnorm" pools across (batch, time) so future steps
                # influence earlier predictions.
                model.eval()
                base_seq = model.forward_sequence(**batch)
                perturbed = {
                    k: v.clone() if torch.is_tensor(v) else v
                    for k, v in batch.items()
                }
                perturbed["ts"][:, -1, :] += 100.0
                changed_seq = model.forward_sequence(**perturbed)
                if mode == "none":
                    torch.testing.assert_close(
                        base_seq[:, :-1], changed_seq[:, :-1]
                    )
                else:
                    self.assertFalse(
                        torch.allclose(base_seq[:, :-1], changed_seq[:, :-1])
                    )
        with self.assertRaises(ValueError):
            _small_model(ds, batchnorm="invalid")

    def test_per_stay_loss_eq6_and_edge_cases(self):
        # Stay 0 has 2 valid steps (error a=1.0), stay 1 has 6 valid steps (error b=9.0).
        # Eq. 6 gives (1.0 + 9.0) / 2 = 5.0 rather than (2*1 + 6*9) / 8 = 7.0.
        pred = torch.cat([torch.full((1, 6), 2.0), torch.full((1, 6), 4.0)], dim=0)
        true = torch.ones((2, 6))
        mask = torch.tensor(
            [[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.bool
        )
        loss = per_stay_loss(pred, true, mask=mask, loss="mse")
        torch.testing.assert_close(loss, torch.tensor(5.0))

        # 3D shapes, 3D mask, and min_time warmup masking
        loss_3d = per_stay_loss(
            pred.unsqueeze(-1),
            true.unsqueeze(-1),
            mask=mask.unsqueeze(-1),
            loss="mse",
            min_time=1,
        )
        torch.testing.assert_close(loss_3d, torch.tensor(5.0))

        # Mixed batch: stay 0 has valid steps only in warmup (< min_time=3)
        # while stay 1 has post-warmup steps. Stay 0 gets zero weight and is
        # excluded so stay 1's loss does not depend on batch composition.
        mixed_loss = per_stay_loss(pred, true, mask=mask, loss="mse", min_time=3)
        solo_stay1 = per_stay_loss(
            pred[1:], true[1:], mask=mask[1:], loss="mse", min_time=3
        )
        torch.testing.assert_close(mixed_loss, torch.tensor(9.0))
        torch.testing.assert_close(mixed_loss, solo_stay1)

        # If all stays fall completely inside warmup (or steps <= min_time),
        # per_stay_loss consistently returns 0.0.
        early_only_mask = torch.tensor(
            [[1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0]], dtype=torch.bool
        )
        torch.testing.assert_close(
            per_stay_loss(pred, true, mask=early_only_mask, loss="mse", min_time=3),
            torch.tensor(0.0),
        )
        torch.testing.assert_close(
            per_stay_loss(pred[:, :3], true[:, :3], loss="mse", min_time=3),
            torch.tensor(0.0),
        )

        # All-masked batch still returns finite 0.0
        zero_mask = torch.zeros((2, 6), dtype=torch.bool)
        torch.testing.assert_close(
            per_stay_loss(pred, true, mask=zero_mask, loss="mse"), torch.tensor(0.0)
        )

        # All supported losses in per_stay_loss
        for mode in ("msle", "mse", "asymmetric_msle", "huber_log"):
            val = per_stay_loss(pred, true, mask=mask, loss=mode)
            self.assertTrue(torch.isfinite(val))

        # Validation errors
        for invoke in (
            lambda: per_stay_loss(pred, true[:, :3]),
            lambda: per_stay_loss(torch.ones(2), torch.ones(2)),
            lambda: per_stay_loss(pred, true, mask=torch.ones(2, 3)),
            lambda: per_stay_loss(pred, true, min_time=-1),
            lambda: per_stay_loss(pred, true, loss="bad"),
            lambda: per_stay_loss(pred, true, loss="asymmetric_msle", underprediction_weight=0.5),
            lambda: per_stay_loss(pred, true, loss="huber_log", huber_delta=0.0),
        ):
            with self.assertRaises(ValueError):
                invoke()

    def test_tpc_per_stay_reduction_sequence_and_scalar(self):
        samples = [
            {
                "patient_id": f"sp{i}",
                "visit_id": f"sv{i}",
                "ts": torch.randn(STEPS, FEATS).tolist(),
                "decay": torch.rand(STEPS, FEATS).tolist(),
                "mask": [1.0] * (3 + i % 3) + [0.0] * (STEPS - (3 + i % 3)),
                "los": [1.0 + i + 0.1 * t for t in range(STEPS)],
            }
            for i in range(4)
        ]
        seq_ds = create_sample_dataset(
            samples=samples,
            input_schema={"ts": "tensor", "decay": "tensor", "mask": "tensor"},
            output_schema={"los": "tensor"},
            dataset_name="tpc_seq_only",
            in_memory=True,
        )
        # Tensor LoS output schema is only valid with loss_reduction="per_stay"
        with self.assertRaises(ValueError):
            _small_model(seq_ds, loss_reduction="mean")

        # Verify scalar regression dataset still works with loss_reduction="per_stay"
        ds_scalar = _make_dataset()
        scalar_batch = next(iter(get_dataloader(ds_scalar, batch_size=4)))
        m_scalar = _small_model(ds_scalar, loss_reduction="per_stay")
        out_scalar = m_scalar(**scalar_batch)
        self.assertEqual(out_scalar["y_prob"].shape, (4, 1))
        out_scalar["loss"].backward()

        # Verify end-to-end SampleDataset -> DataLoader -> TPC -> loss.backward()
        # without patching the batch.
        m_seq = _small_model(
            seq_ds,
            loss_reduction="per_stay",
            mask_key="mask",
            min_time=2,
        )
        batch_seq = next(iter(get_dataloader(seq_ds, batch_size=4)))
        out_seq = m_seq(**batch_seq)
        self.assertEqual(out_seq["y_prob"].shape, (4, STEPS))
        self.assertEqual(out_seq["y_true"].shape, (4, STEPS))
        self.assertIn("mask", out_seq)
        expected = per_stay_loss(
            out_seq["y_prob"],
            out_seq["y_true"],
            mask=batch_seq["mask"],
            min_time=2,
        )
        torch.testing.assert_close(out_seq["loss"], expected)
        out_seq["loss"].backward()
        self.assertTrue(torch.isfinite(m_seq.final2.weight.grad).all())

        # Also verify 3D (B, T, 1) sequence target
        batch_seq_3d = dict(batch_seq)
        batch_seq_3d["los"] = batch_seq["los"].unsqueeze(-1)
        out_seq_3d = m_seq(**batch_seq_3d)
        torch.testing.assert_close(out_seq_3d["loss"], expected)

    def test_mortality_multitask_head_scalar_and_sequence(self):
        # 1. Binary mortality label alongside regression LoS label
        ds_bin = self._make_multitask_dataset(mortality_schema="binary")
        batch_bin = next(iter(get_dataloader(ds_bin, batch_size=4)))
        model = _small_model(
            ds_bin,
            static_key="static",
            diag_key="diag",
            mortality_key="mortality",
            mortality_loss_weight=50.0,
        )
        out = model(**batch_bin)
        for key in (
            "y_prob",
            "logit",
            "y_true",
            "loss",
            "los_loss",
            "mortality_logit",
            "mortality_prob",
            "mortality_true",
            "mortality_loss",
        ):
            self.assertIn(key, out)
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertEqual(out["mortality_logit"].shape, (4, 1))
        self.assertTrue(bool((out["mortality_prob"] >= 0.0).all()))
        self.assertTrue(bool((out["mortality_prob"] <= 1.0).all()))
        torch.testing.assert_close(
            out["loss"], out["los_loss"] + 50.0 * out["mortality_loss"]
        )
        out["loss"].backward()
        grads = [
            p.grad
            for name, p in model.named_parameters()
            if p.requires_grad and name != "_dummy_param"
        ]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

        mort_seq = model.forward_mortality_sequence(**batch_bin)
        self.assertEqual(mort_seq.shape, (4, STEPS))

        # 2. End-to-end sequence-level per_stay multitask from dataset -> DataLoader -> TPC
        ds_seq_mt = self._make_multitask_dataset(
            mortality_schema="binary", seq_labels=True
        )
        m_seq = _small_model(
            ds_seq_mt,
            mortality_key="mortality",
            mortality_loss_weight=10.0,
            loss_reduction="per_stay",
            mask_key="mask",
            min_time=1,
        )
        seq_batch = next(iter(get_dataloader(ds_seq_mt, batch_size=4)))
        out_seq = m_seq(**seq_batch)
        self.assertEqual(out_seq["mortality_logit"].shape, (4, STEPS))
        self.assertEqual(out_seq["mortality_true"].shape, (4, STEPS))
        torch.testing.assert_close(
            out_seq["loss"], out_seq["los_loss"] + 10.0 * out_seq["mortality_loss"]
        )
        out_seq["loss"].backward()

        # Sequence-level mortality target variants: (B, 1), (B, T), (B, T, 1), and mortality-only loss
        for mort_tensor in (
            torch.ones(4, 1),
            torch.ones(4, STEPS),
            torch.ones(4, STEPS, 1),
        ):
            seq_batch_var = dict(seq_batch)
            seq_batch_var["mortality"] = mort_tensor
            self.assertEqual(m_seq(**seq_batch_var)["mortality_true"].shape, (4, STEPS))

        no_los_batch = {k: v for k, v in batch_bin.items() if k != "los"}
        out_mort_only = model(**no_los_batch)
        torch.testing.assert_close(out_mort_only["loss"], out_mort_only["mortality_loss"])

        # Incompatible mortality shape raises ValueError
        bad_mort_batch = dict(seq_batch)
        bad_mort_batch["mortality"] = torch.ones(4, 2)
        with self.assertRaises(ValueError):
            m_seq(**bad_mort_batch)

        # forward_mortality_sequence raises when mortality_key is not configured
        base_model = _small_model(_make_dataset())
        with self.assertRaises(ValueError):
            base_model.forward_mortality_sequence(**self.make_plain_batch())

    @staticmethod
    def make_plain_batch():
        ds = _make_dataset()
        return next(iter(get_dataloader(ds, batch_size=2)))

    def test_mortality_and_option_validation_errors(self):
        ds_bin = self._make_multitask_dataset(mortality_schema="binary")
        ds_mc = self._make_multitask_dataset(mortality_schema="multiclass")
        ds_norm = self._make_multitask_dataset(
            mortality_schema="binary", normalized_los=True
        )
        ds_bad_primary = create_sample_dataset(
            samples=[
                {
                    "patient_id": f"bp{i}",
                    "visit_id": f"bv{i}",
                    "ts": torch.randn(STEPS, FEATS).tolist(),
                    "los": i % 2,
                    "mortality": i % 2,
                }
                for i in range(2)
            ],
            input_schema={"ts": "tensor"},
            output_schema={"los": "binary", "mortality": "binary"},
            dataset_name="tpc_bad_primary",
            in_memory=True,
        )
        ds_three_labels = create_sample_dataset(
            samples=[
                {
                    "patient_id": f"tp{i}",
                    "visit_id": f"tv{i}",
                    "ts": torch.randn(STEPS, FEATS).tolist(),
                    "los": 1.0 + i,
                    "extra": 2.0 + i,
                    "mortality": i % 2,
                }
                for i in range(2)
            ],
            input_schema={"ts": "tensor"},
            output_schema={
                "los": "regression",
                "extra": "regression",
                "mortality": "binary",
            },
            dataset_name="tpc_three_labels",
            in_memory=True,
        )

        for invoke in (
            lambda: _small_model(ds_bin),  # 2 labels without mortality_key
            lambda: _small_model(ds_bin, mortality_key="missing"),
            lambda: _small_model(ds_mc, mortality_key="mortality"),
            lambda: _small_model(ds_norm, mortality_key="mortality"),
            lambda: _small_model(ds_bad_primary, mortality_key="mortality"),
            lambda: _small_model(ds_three_labels, mortality_key="mortality"),
            lambda: _small_model(_make_dataset(), mortality_loss_weight=10.0),
            lambda: _small_model(ds_bin, mortality_key="mortality", mortality_loss_weight=-1.0),
            lambda: _small_model(_make_dataset(), loss_reduction="bad"),
            lambda: _small_model(_make_dataset(), min_time=-1),
            lambda: _small_model(_make_dataset(), mask_key="missing"),
        ):
            with self.assertRaises(ValueError):
                invoke()

    def test_share_weights_and_no_skip_ablations(self):
        ds = _make_dataset()
        batch = next(iter(get_dataloader(ds, batch_size=4)))

        baseline = _small_model(ds, static_key="static", diag_key="diag")
        ws = _small_model(ds, static_key="static", diag_key="diag", share_weights=True)
        no_skip = _small_model(ds, static_key="static", diag_key="diag", use_skip=False)

        base_params = sum(p.numel() for p in baseline.parameters())
        ws_params = sum(p.numel() for p in ws.parameters())
        no_skip_params = sum(p.numel() for p in no_skip.parameters())
        self.assertLess(ws_params, base_params)
        self.assertLess(no_skip_params, base_params)
        self.assertTrue(all(layer.R == FEATS for layer in no_skip.layers))

        # Causality holds for both ablations in eval() mode
        for model in (ws, no_skip):
            model.eval()
            base_seq = model.forward_sequence(**batch)
            perturbed = {
                k: v.clone() if torch.is_tensor(v) else v for k, v in batch.items()
            }
            perturbed["ts"][:, -1, :] += 10.0
            changed_seq = model.forward_sequence(**perturbed)
            torch.testing.assert_close(base_seq[:, :-1], changed_seq[:, :-1])

            model.train()
            out = model(**batch)
            out["loss"].backward()
            grads = [
                p.grad
                for name, p in model.named_parameters()
                if p.requires_grad and name != "_dummy_param"
            ]
            self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))

        # Combined ablations + MyBatchNorm1d + mortality multitask + time_key
        ds_mt = self._make_multitask_dataset(mortality_schema="binary")
        batch_mt = next(iter(get_dataloader(ds_mt, batch_size=4)))
        combined = _small_model(
            ds_mt,
            static_key="static",
            diag_key="diag",
            time_key="ts",
            batchnorm="mybatchnorm",
            share_weights=True,
            use_skip=False,
            mortality_key="mortality",
            loss_reduction="per_stay",
            mask_key="mask",
            min_time=1,
        )
        out_comb = combined(**batch_mt)
        self.assertTrue(torch.isfinite(out_comb["loss"]))
        out_comb["loss"].backward()
        grads = [
            p.grad
            for name, p in combined.named_parameters()
            if p.requires_grad and name != "_dummy_param"
        ]
        self.assertTrue(all(g is not None and torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
