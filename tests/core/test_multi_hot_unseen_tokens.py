"""Regression tests for unseen tokens in MultiHotProcessor."""

import tempfile
import unittest
from pathlib import Path
from typing import ClassVar

import torch

from pyhealth.datasets import BaseDataset, PatientSplit, create_sample_dataset
from pyhealth.processors import MultiHotProcessor
from pyhealth.tasks import BaseTask


class _MultiHotInputTask(BaseTask):
    task_name: ClassVar[str] = "multi_hot_unseen_test"
    input_schema: ClassVar[dict[str, type]] = {"codes": MultiHotProcessor}
    output_schema: ClassVar[dict[str, str]] = {"label": "binary"}

    def __call__(self, patient):
        event = patient.get_events("events")[0]
        return [
            {
                "patient_id": patient.patient_id,
                "codes": event.code.split("|"),
                "label": int(event.label),
            }
        ]


class TestMultiHotUnseenTokens(unittest.TestCase):
    """MultiHotProcessor must ignore out-of-vocabulary tokens during process()."""

    def test_process_skips_unseen_tokens_and_encodes_known_tokens(self):
        proc = MultiHotProcessor()
        proc.fit([{"x": ["b", "a"]}, {"x": ["c"]}], "x")

        out = proc.process(["a", "unseen", "c"])
        self.assertTrue(torch.equal(out, torch.tensor([1.0, 0.0, 1.0])))

    def test_process_all_unseen_tokens_returns_zero_vector(self):
        proc = MultiHotProcessor()
        proc.fit([{"x": ["a", "b"]}], "x")

        out = proc.process(["x", "y"])
        self.assertTrue(torch.equal(out, torch.tensor([0.0, 0.0])))

    def test_processor_transfer_with_unseen_test_tokens(self):
        train_samples = [
            {"patient_id": "p0", "codes": ["A", "B"], "label": 0},
            {"patient_id": "p1", "codes": ["B", "C"], "label": 1},
        ]
        test_samples = [
            {"patient_id": "p2", "codes": ["A", "TEST_ONLY"], "label": 1},
        ]
        train_ds = create_sample_dataset(
            samples=train_samples,
            input_schema={"codes": "multi_hot"},
            output_schema={"label": "binary"},
            dataset_name="train_mh",
        )
        test_ds = create_sample_dataset(
            samples=test_samples,
            input_schema={"codes": "multi_hot"},
            output_schema={"label": "binary"},
            dataset_name="test_mh",
            input_processors=train_ds.input_processors,
            output_processors=train_ds.output_processors,
        )
        self.assertNotIn("TEST_ONLY", train_ds.input_processors["codes"].label_vocab)
        self.assertTrue(
            torch.equal(test_ds[0]["codes"], torch.tensor([1.0, 0.0, 0.0]))
        )

    def test_set_task_with_patient_split_handles_heldout_tokens(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            root.mkdir()
            rows = ["patient_id,time,code,label"]
            for i in range(10):
                rows.append(f"p{i},2020-01-01 00:00:00,COMMON|RARE_{i},{i % 2}")
            (root / "events.csv").write_text("\n".join(rows) + "\n")
            (root / "config.yaml").write_text(
                'version: "1.0"\n'
                "tables:\n"
                "  events:\n"
                '    file_path: "events.csv"\n'
                '    patient_id: "patient_id"\n'
                '    timestamp: "time"\n'
                "    attributes:\n"
                '      - "code"\n'
                '      - "label"\n'
            )
            dataset = BaseDataset(
                root=str(root),
                tables=["events"],
                dataset_name="SplitMultiHot",
                config_path=str(root / "config.yaml"),
                cache_dir=str(Path(tmp) / "cache"),
                num_workers=1,
            )
            train, val, test = dataset.set_task(
                _MultiHotInputTask(),
                split=PatientSplit(ratios=(0.6, 0.2, 0.2), seed=0),
                num_workers=1,
            )
            try:
                vocab = train.input_processors["codes"].label_vocab
                common_idx = vocab["COMMON"]
                self.assertEqual(len(train) + len(val) + len(test), 10)
                for split_ds in (val, test):
                    for i in range(len(split_ds)):
                        vec = split_ds[i]["codes"]
                        self.assertEqual(vec[common_idx].item(), 1.0)
                        self.assertEqual(vec.sum().item(), 1.0)
            finally:
                train.close()
                val.close()
                test.close()


if __name__ == "__main__":
    unittest.main()
