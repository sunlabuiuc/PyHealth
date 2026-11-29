"""Offline recovery and checkpoint-selection tests for DuETT training.

Author: Orlando Xie (UIUC NetID: ox2).
Paper: DuETT: Dual Event Time Transformer for Electronic Health Records.
https://proceedings.mlr.press/v219/labach23a.html
"""

import contextlib
import io
import json
import random
import runpy
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import DuETT


class TestDuETTTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.threads = torch.get_num_threads()
        torch.set_num_threads(1)
        examples = Path(__file__).resolve().parents[2] / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            cls.functions = runpy.run_path(str(examples / "duett_training.py"))
        samples = [
            {
                "patient_id": str(i),
                "values": [[float(i), 0.0, 1.0]] * 4,
                "counts": [[2.0, 1.0, 0.0]] * 4,
                "bin_times": [0.5, 1.0, 1.5, 2.0],
                "static": [float(i), 1.0],
                "mortality": i % 2,
            }
            for i in range(4)
        ]
        cls.data = create_sample_dataset(
            samples,
            {key: "tensor" for key in ("values", "counts", "bin_times", "static")},
            {"mortality": "binary"},
        )

    @classmethod
    def tearDownClass(cls):
        torch.set_num_threads(cls.threads)

    def setup_run(self, folder, pretrain, resume=False):
        random.seed(2020)
        np.random.seed(2020)
        torch.manual_seed(2020)
        model = DuETT(
            self.data,
            embedding_dim=4,
            num_layers=1,
            feedforward_dim=16,
            pretrain=pretrain,
            dropout=0.2,
            supervised_time_dropout=0.5,
            positive_fraction=0.5,
        )
        loaders = {
            name: get_dataloader(
                self.data, batch_size=2, shuffle=(name == "train"), seed=2020
            )
            for name in ("train", "val")
        }
        args = Namespace(
            output_dir=Path(folder),
            seed=2020,
            batch_size=2,
            top_k=2,
            resume=resume,
            warmup_steps=None,
            ssl_warmup_steps=None,
            finetune_warmup_steps=None,
        )
        return model, loaders, args

    def test_validation_ranking_and_ties(self):
        rank = self.functions["_rank_checkpoints"]
        records = [
            {"epoch": 3, "score": 0.5},
            {"epoch": 1, "score": 0.5},
            {"epoch": 2, "score": 0.2},
        ]
        self.assertEqual([r["epoch"] for r in rank(records, 2, True)], [2, 1])
        self.assertEqual([r["epoch"] for r in rank(records, 2, False)], [1, 3])

    def test_average_weights_bn_statistics_and_latest_integer_counter(self):
        with tempfile.TemporaryDirectory() as folder:
            paths = [Path(folder) / f"{i}.pt" for i in range(2)]
            for path, epoch, value in zip(paths, (5, 2), (2.0, 6.0)):
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state": {
                            "weight": torch.tensor([value]),
                            "running_mean": torch.tensor([value * 2]),
                            "num_batches_tracked": torch.tensor(epoch),
                        },
                    },
                    path,
                )
            averaged = self.functions["_average_checkpoints"](paths)
            self.assertEqual(averaged["weight"].item(), 4.0)
            self.assertEqual(averaged["running_mean"].item(), 8.0)
            self.assertEqual(averaged["num_batches_tracked"].item(), 5)
            self.assertEqual(averaged["num_batches_tracked"].dtype, torch.int64)

    def test_ssl_epoch_recovery_matches_uninterrupted_training(self):
        self._check_epoch_recovery(pretrain=True)

    def test_finetune_epoch_recovery_matches_uninterrupted_training(self):
        self._check_epoch_recovery(pretrain=False)

    def _check_epoch_recovery(self, pretrain):
        # Two epochs retain a complete epoch on either side of interruption,
        # with two shuffled batches per epoch to exercise restored data order.
        train = self.functions["_train"]
        save = train.__globals__["_save_checkpoint"]
        with tempfile.TemporaryDirectory() as root:
            stage = "ssl" if pretrain else "finetune"
            uninterrupted = Path(root) / "uninterrupted"
            interrupted = Path(root) / "interrupted"
            with contextlib.redirect_stdout(io.StringIO()):
                model, loaders, args = self.setup_run(uninterrupted, pretrain)
                reference, _ = train(model, loaders, 2, args, {}, stage)

                def stop_after_first_epoch(path, payload, stage=stage):
                    save(path, payload)
                    if path.name == f"{stage}_last.pt" and payload["epoch"] == 1:
                        raise InterruptedError("Simulated process interruption")

                model, loaders, args = self.setup_run(interrupted, pretrain)
                with (
                    patch.dict(
                        train.__globals__,
                        {"_save_checkpoint": stop_after_first_epoch},
                    ),
                    self.assertRaises(InterruptedError),
                ):
                    train(model, loaders, 2, args, {}, stage)
                model, loaders, args = self.setup_run(
                    interrupted, pretrain, resume=True
                )
                # A restarted process may have consumed unrelated random numbers.
                torch.rand(11)
                np.random.rand(7)
                random.random()
                resumed, selected = train(model, loaders, 2, args, {}, stage)
            self.assertEqual(resumed["completed_optimizer_updates"], 4)
            self.assertEqual(resumed["selected_epochs"], reference["selected_epochs"])
            states = [
                torch.load(
                    folder / f"{stage}_last.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                for folder in (uninterrupted, interrupted)
            ]
            for key in states[0]["model_state"]:
                torch.testing.assert_close(
                    states[0]["model_state"][key],
                    states[1]["model_state"][key],
                    rtol=0,
                    atol=0,
                )
            for left, right in zip(states[0]["history"], states[1]["history"]):
                self.assertEqual(left["train"], right["train"])
                self.assertEqual(left["validation"], right["validation"])
            self.assertTrue(selected.is_file())
            self.assertEqual(states[0]["scheduler_state"], states[1]["scheduler_state"])
            # Matching complete runs do not repeat optimizer updates.
            with contextlib.redirect_stdout(io.StringIO()):
                completed, _ = train(model, loaders, 2, args, {}, stage)
            self.assertEqual(completed["completed_optimizer_updates"], 4)
            args.seed = 99
            with self.assertRaisesRegex(ValueError, "mismatch"):
                train(model, loaders, 2, args, {}, stage)
            args.resume = False
            with self.assertRaisesRegex(ValueError, "exists"):
                train(model, loaders, 2, args, {}, stage)

    def test_failed_save_preserves_previous_checkpoint(self):
        save = self.functions["_save_checkpoint"]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "last.pt"
            save(path, {"epoch": 1})
            with (
                patch.object(torch, "save", side_effect=OSError("Disk write failed")),
                self.assertRaises(OSError),
            ):
                save(path, {"epoch": 2})
            self.assertEqual(torch.load(path, weights_only=True)["epoch"], 1)


class TestDuETTMatrix(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        examples = Path(__file__).resolve().parents[2] / "examples"
        with patch.object(sys, "path", [str(examples), *sys.path]):
            cls.functions = runpy.run_path(str(examples / "duett_reproduction.py"))

    def prepare(self, root):
        folders = [Path(root) / str(bins) for bins in (32, 16)]
        ids = {
            "train": [f"p{i:04}" for i in range(2000)],
            "val": ["v0", "v1"],
            "test": ["t0", "t1"],
        }
        for bins, folder in zip((32, 16), folders):
            folder.mkdir()
            schema = {
                "n_bins": bins,
                "training_patient_ids": ids["train"],
                "variables": ["variable"],
                "static_features": ["static"],
                "schema_version": "test",
                "observation_hours": 48.0,
            }
            cohort = {
                "synthetic": False,
                "missingness_rate": 0.0,
                "dataset_version": "test",
                "source_validation": {},
                "eligible_records": 2004,
                "excluded_records": [],
                "source_sha256": {
                    **{f"Outcomes-{s}.txt": "hash" for s in "abc"},
                    **{f"set-{s}.tar.gz": "hash" for s in "abc"},
                },
                # A reused split intentionally has no newly generated seed.
                "split_seed": 0 if bins == 32 else None,
            }
            for name, content in (
                ("preprocessing", schema),
                ("cohort", cohort),
                ("splits", ids),
            ):
                (folder / f"{name}.json").write_text(json.dumps(content))
            for part, patient_ids in ids.items():
                np.savez(
                    folder / f"{part}.npz",
                    patient_ids=patient_ids,
                    mortality=np.arange(len(patient_ids)) % 2,
                )
        return folders

    def test_reused_split_inherits_original_seed(self):
        with tempfile.TemporaryDirectory() as root:
            folders = self.prepare(root)
            metadata = self.functions["_validate_inputs"](*folders)
            self.assertEqual(metadata[16]["split_seed"], 0)

    def test_different_labels_or_raw_sources_are_rejected(self):
        for change in ("labels", "source"):
            with self.subTest(change=change), tempfile.TemporaryDirectory() as root:
                folders = self.prepare(root)
                if change == "labels":
                    np.savez(
                        folders[1] / "val.npz",
                        patient_ids=["v0", "v1"],
                        mortality=[1, 0],
                    )
                else:
                    path = folders[1] / "cohort.json"
                    cohort = json.loads(path.read_text())
                    cohort["source_sha256"]["Outcomes-a.txt"] = "different"
                    path.write_text(json.dumps(cohort))
                with self.assertRaises(ValueError):
                    self.functions["_validate_inputs"](*folders)


if __name__ == "__main__":
    unittest.main()
