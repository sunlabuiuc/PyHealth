import unittest
import tempfile
import shutil
from pathlib import Path
from unittest.mock import patch
import dask.dataframe as dd
import torch
import json

from tests.base import BaseTestCase
from pyhealth.datasets.base_dataset import BaseDataset
from pyhealth.tasks.base_task import BaseTask
from pyhealth.datasets.sample_dataset import SampleDataset
from pyhealth.tasks.fingerprint import task_cache_name, task_fingerprint


class MockTask(BaseTask):
    """Mock task for testing purposes."""
    task_name = "test_task"
    input_schema = {"test_attribute": "raw"}
    output_schema = {"test_label": "binary"}

    def __init__(self, param=0):
        self.param = param

    def __call__(self, patient):
        """Return mock samples based on patient data."""
        # Extract patient's test data from the patient's data source
        patient_data = patient.data_source

        samples = []
        for row in patient_data.iter_rows(named=True):
            sample = {
                "test_attribute": row["test/test_attribute"],
                "test_label": row["test/test_label"],
                "patient_id": row["patient_id"],
            }
            samples.append(sample)

        return samples


class MockTask2(BaseTask):
    """Second mock task with a different output schema than the first"""
    task_name = "test_task"
    input_schema = {"test_attribute": "raw"}
    output_schema = {"test_label": "multiclass"}

    def __init__(self, param=0):
        self.param = param

    def __call__(self, patient):
        """Return mock samples based on patient data."""
        # Extract patient's test data from the patient's data source
        patient_data = patient.data_source

        samples = []
        for row in patient_data.iter_rows(named=True):
            sample = {
                "test_attribute": row["test/test_attribute"],
                "test_label": row["test/test_label"],
                "patient_id": row["patient_id"],
            }
            samples.append(sample)

        return samples


class MockDataset(BaseDataset):
    """Mock dataset for testing purposes."""

    def __init__(self, root: str = "", tables = [], dataset_name = "TestDataset", cache_dir: str | Path | None = None, dev = False):
        super().__init__(
            root=root,
            tables=tables,
            dataset_name=dataset_name,
            cache_dir=cache_dir,
            dev=dev,
        )

    def load_data(self) -> dd.DataFrame:
        import pandas as pd

        return dd.from_pandas(
            pd.DataFrame(
                {
                    "patient_id": ["1", "2", "1", "2"],
                    "event_type": ["test", "test", "test", "test"],
                    "timestamp": [None, None, None, None],
                    "test/test_attribute": [
                        "pat_1_attr_1",
                        "pat_2_attr_1",
                        "pat_1_attr_2",
                        "pat_2_attr_2",
                    ],
                    "test/test_label": [0, 1, 1, 0],
                }
            ),
            npartitions=1,
        )


class TestCachingFunctionality(BaseTestCase):
    """Test cases for caching functionality in BaseDataset.set_task()."""
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.dataset = MockDataset(cache_dir=self.temp_dir.name)
        self.task = MockTask()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_set_task_signature(self):
        """Test that set_task has the correct method signature."""
        import inspect

        sig = inspect.signature(BaseDataset.set_task)
        params = list(sig.parameters.keys())

        expected_params = [
            "self",
            "task",
            "num_workers",
            "input_processors",
            "output_processors",
            "split",
        ]
        self.assertEqual(params, expected_params)

        # Check default values
        self.assertEqual(sig.parameters["task"].default, None)
        self.assertEqual(sig.parameters["num_workers"].default, None)
        self.assertEqual(sig.parameters["input_processors"].default, None)
        self.assertEqual(sig.parameters["output_processors"].default, None)
        self.assertEqual(sig.parameters["split"].default, None)

    def test_set_task_writes_cache_and_metadata(self):
        """Ensure set_task materializes cache files and schema metadata."""
        with self.dataset.set_task(self.task) as sample_dataset:
            self.assertIsInstance(sample_dataset, SampleDataset)
            self.assertEqual(sample_dataset.dataset_name, "TestDataset")
            self.assertEqual(sample_dataset.task_name, self.task.task_name)
            self.assertEqual(len(sample_dataset), 4)

            # Ensure intermediate cache files are created in default location.
            # Ask the public helper for the directory name instead of
            # re-implementing the hashing expression here: an inlined copy only
            # asserts that the implementation equals itself.
            task_cache_dir = self.dataset.cache_dir / "tasks" / task_cache_name(self.task)
            self.assertTrue((task_cache_dir / "task_df.ld" / "index.json").exists())

            # The sidecar must explain the cache directory in plain text.
            meta = json.loads((task_cache_dir / "task_meta.json").read_text())
            self.assertEqual(meta["spec"]["task_name"], ["str", self.task.task_name])
            self.assertEqual(meta["fingerprint"], task_fingerprint(self.task))
            self.assertIn("param", json.dumps(meta["spec"]["instance_state"]))

            # Cache artifacts should be present for StreamingDataset
            assert sample_dataset.input_dir.path is not None
            sample_dir = Path(sample_dataset.input_dir.path)
            self.assertTrue((sample_dir / "index.json").exists())
            self.assertTrue((sample_dir / "schema.pkl").exists())

            # Check processed sample structure and metadata persisted
            sample = sample_dataset[0]
            self.assertIn("test_attribute", sample)
            self.assertIn("test_label", sample)
            self.assertIn("patient_id", sample)
            self.assertIsInstance(sample["test_label"], torch.Tensor)
            self.assertIn("test_attribute", sample_dataset.input_processors)
            self.assertIn("test_label", sample_dataset.output_processors)
            self.assertEqual(set(sample_dataset.patient_to_index), {"1", "2"})
            self.assertTrue(
                all(len(indexes) == 2 for indexes in sample_dataset.patient_to_index.values())
            )
            self.assertEqual(sample_dataset.record_to_index, {})
        # The processed-sample cache is reusable, so closing keeps it
        self.assertTrue((sample_dir / "index.json").exists())
        self.assertTrue((sample_dir / "schema.pkl").exists())
        # Ensure intermediate cache files are still present
        self.assertTrue((task_cache_dir / "task_df.ld" / "index.json").exists())


    def test_default_cache_dir_is_used(self):
        """When cache_dir is omitted, default cache dir should be used."""
        task_cache = self.dataset.cache_dir / "tasks" / task_cache_name(self.task)
        sample_dataset = self.dataset.set_task(self.task)

        self.assertTrue(task_cache.exists())
        self.assertTrue((task_cache / "task_df.ld" / "index.json").exists())
        self.assertTrue((self.dataset.cache_dir / "global_event_df.parquet").exists())
        self.assertEqual(len(sample_dataset), 4)

        sample_dataset.close()

    def test_reuses_existing_cache_without_regeneration(self):
        """Second call should reuse cached samples instead of recomputing."""
        sample_dataset = self.dataset.set_task(self.task)

        with patch.object(
            type(self.task), "__call__", side_effect=AssertionError("Task should not rerun")
        ):
            cached_dataset = self.dataset.set_task(self.task)

        self.assertEqual(len(cached_dataset), 4)

        sample_dataset.close()
        cached_dataset.close()

    def test_tasks_with_diff_param_values_get_diff_caches(self):
        sample_dataset1 = self.dataset.set_task(MockTask(param=1))
        sample_dataset2 = self.dataset.set_task(MockTask(param=2))

        self.assertNotEqual(sample_dataset1.path, sample_dataset2.path)

        task_cache1 = self.dataset.cache_dir / "tasks" / task_cache_name(MockTask(param=1))
        task_cache2 = self.dataset.cache_dir / "tasks" / task_cache_name(MockTask(param=2))
        self.assertNotEqual(task_cache1, task_cache2)

        self.assertTrue(task_cache1.exists())
        self.assertTrue(task_cache2.exists())
        self.assertTrue((task_cache1 / "task_df.ld" / "index.json").exists())
        self.assertTrue((task_cache2 / "task_df.ld" / "index.json").exists())
        self.assertTrue((self.dataset.cache_dir / "global_event_df.parquet").exists())
        self.assertEqual(len(sample_dataset1), 4)
        self.assertEqual(len(sample_dataset2), 4)

        sample_dataset1.close()
        sample_dataset2.close()

    def test_clear_task_cache_removes_only_that_task(self):
        task1, task2 = MockTask(param=1), MockTask(param=2)
        self.dataset.set_task(task1).close()
        self.dataset.set_task(task2).close()
        path1 = self.dataset._task_cache_dir(task1)
        path2 = self.dataset._task_cache_dir(task2)
        self.assertTrue(path1.exists() and path2.exists())

        self.assertTrue(self.dataset.clear_task_cache(task1))
        self.assertFalse(path1.exists())
        self.assertTrue(path2.exists())
        self.assertTrue((self.dataset.cache_dir / "global_event_df.parquet").exists())
        self.assertFalse(self.dataset.clear_task_cache(task1))  # already gone

        with self.dataset.set_task(task1) as rebuilt:  # rebuilds the samples
            self.assertEqual(len(rebuilt), 4)
        self.assertTrue(path1.exists())

    def test_clear_task_cache_uses_the_current_attributes_of_the_task(self):
        task = MockTask(param=1)
        self.dataset.set_task(task).close()
        path = self.dataset._task_cache_dir(task)

        task.memo = {"p1": 0}  # as a __call__ that stores results on self would
        self.assertFalse(self.dataset.clear_task_cache(task))
        self.assertTrue(path.exists())

        # A new task with the same arguments finds it, as documented.
        self.assertTrue(self.dataset.clear_task_cache(MockTask(param=1)))
        self.assertFalse(path.exists())

    def test_an_excluded_attribute_can_change_after_set_task(self):
        class MemoTask(MockTask):
            fingerprint_exclude = frozenset({"memo"})

        task = MemoTask(param=1)
        self.dataset.set_task(task).close()
        path = self.dataset._task_cache_dir(task)

        task.memo = {"p1": 0}
        self.assertTrue(self.dataset.clear_task_cache(task))
        self.assertFalse(path.exists())

    def test_clear_task_cache_needs_a_task(self):
        with self.assertRaises(ValueError):
            self.dataset.clear_task_cache()

    def test_clear_cache_removes_everything_and_rebuilds(self):
        self.dataset.set_task(self.task).close()
        cache_dir = self.dataset.cache_dir
        self.assertTrue((cache_dir / "global_event_df.parquet").exists())
        self.assertTrue((cache_dir / "tasks").exists())

        self.dataset.clear_cache()
        self.assertTrue(cache_dir.exists())
        self.assertEqual(list(cache_dir.iterdir()), [])

        with self.dataset.set_task(self.task) as rebuilt:
            self.assertEqual(len(rebuilt), 4)
        self.assertTrue((cache_dir / "global_event_df.parquet").exists())

    def test_task_cache_dir_matches_set_task(self):
        with self.dataset.set_task(self.task) as sample_dataset:
            task_dir = self.dataset._task_cache_dir(self.task)
            self.assertTrue((task_dir / "task_df.ld" / "index.json").exists())
            self.assertTrue(str(sample_dataset.path).startswith(str(task_dir)))

    def test_tasks_with_diff_output_schemas_get_diff_caches(self):
        sample_dataset1 = self.dataset.set_task(MockTask())
        sample_dataset2 = self.dataset.set_task(MockTask2())

        self.assertNotEqual(sample_dataset1.path, sample_dataset2.path)

        task_cache1 = self.dataset.cache_dir / "tasks" / task_cache_name(MockTask())
        task_cache2 = self.dataset.cache_dir / "tasks" / task_cache_name(MockTask2())
        self.assertNotEqual(task_cache1, task_cache2)

        self.assertTrue(task_cache1.exists())
        self.assertTrue(task_cache2.exists())
        self.assertTrue((task_cache1 / "task_df.ld" / "index.json").exists())
        self.assertTrue((task_cache2 / "task_df.ld" / "index.json").exists())
        self.assertTrue((self.dataset.cache_dir / "global_event_df.parquet").exists())
        self.assertEqual(len(sample_dataset1), 4)
        self.assertEqual(len(sample_dataset2), 4)

        sample_dataset1.close()
        sample_dataset2.close()

    def test_datasets_with_diff_roots_get_diff_caches(self):
        dataset1 = MockDataset(root=tempfile.TemporaryDirectory().name, cache_dir=self.temp_dir.name)
        dataset2 = MockDataset(root=tempfile.TemporaryDirectory().name, cache_dir=self.temp_dir.name)

        self.assertNotEqual(dataset1.cache_dir, dataset2.cache_dir)

    def test_datasets_with_diff_tables_get_diff_caches(self):
        dataset1 = MockDataset(tables=["one", "two", ], cache_dir=self.temp_dir.name)
        dataset2 = MockDataset(tables=["one", "two", "three"], cache_dir=self.temp_dir.name)
        dataset3 = MockDataset(tables=["one", "three"], cache_dir=self.temp_dir.name)
        dataset4 = MockDataset(tables=[], cache_dir=self.temp_dir.name)

        caches = [dataset1.cache_dir, dataset2.cache_dir, dataset3.cache_dir, dataset4.cache_dir]

        self.assertEqual(len(caches), len(set(caches)))

    def test_datasets_with_diff_names_get_diff_caches(self):
        dataset1 = MockDataset(dataset_name="one", cache_dir=self.temp_dir.name)
        dataset2 = MockDataset(dataset_name="two", cache_dir=self.temp_dir.name)

        self.assertNotEqual(dataset1.cache_dir, dataset2.cache_dir)

    def test_datasets_with_diff_dev_values_get_diff_caches(self):
        dataset1 = MockDataset(dev=True, cache_dir=self.temp_dir.name)
        dataset2 = MockDataset(dev=False, cache_dir=self.temp_dir.name)

        self.assertNotEqual(dataset1.cache_dir, dataset2.cache_dir)

    def test_incomplete_parquet_cache_triggers_rebuild(self):
        """A global_event_df.parquet dir that exists but holds no *.parquet files
        is detected as incomplete, logged as a warning, torn down, and rebuilt."""
        ret_path = self.dataset.cache_dir / "global_event_df.parquet"

        # Simulate a partial/interrupted write: directory exists but no parquet files
        ret_path.mkdir(parents=True, exist_ok=True)
        stale_file = ret_path / "incomplete.tmp"
        stale_file.touch()

        self.assertTrue(ret_path.is_dir())
        self.assertFalse(any(ret_path.glob("*.parquet")))

        # global_event_df should detect the incomplete cache, emit a warning,
        # remove the directory, and rebuild it from scratch.
        with self.assertLogs("pyhealth.datasets.base_dataset", level="WARNING") as log:
            _ = self.dataset.global_event_df

        self.assertTrue(
            any("Incomplete parquet cache" in msg for msg in log.output),
            msg=f"Expected 'Incomplete parquet cache' warning; got: {log.output}",
        )

        # After rebuild the directory must exist and contain valid parquet files
        self.assertTrue(ret_path.is_dir())
        self.assertTrue(
            any(ret_path.glob("*.parquet")),
            msg="Expected *.parquet files to be present after cache rebuild",
        )

        # The stale file should be gone (the whole directory was removed then recreated)
        self.assertFalse(stale_file.exists())


class TestTmpDirOwnership(BaseTestCase):
    """Jobs sharing a cache_dir must not delete each other's temporary files.

    Before, clean_tmpdir() removed all of tmp/, so a job that finished a build
    deleted the converted tables and Dask scratch of a job still building.
    """

    def setUp(self):
        temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(temp_dir.cleanup)
        # Same configuration, so one cache directory: like two jobs of a sweep.
        self.mine = MockDataset(cache_dir=temp_dir.name)
        self.other = MockDataset(cache_dir=temp_dir.name)
        self.assertEqual(self.mine.cache_dir, self.other.cache_dir)

    def test_clean_tmpdir_keeps_other_datasets_tmpdirs(self):
        mine_dir = self.mine.create_tmpdir()
        other_file = self.other.create_tmpdir() / "table.parquet"
        other_file.write_text("in use")

        self.mine.clean_tmpdir()

        self.assertFalse(mine_dir.exists())
        self.assertTrue(other_file.exists())

    def test_failed_build_keeps_other_datasets_tmpdirs(self):
        # _event_transform calls clean_tmpdir() in its finally block.
        other_file = self.other.create_tmpdir() / "table.parquet"
        other_file.write_text("in use")

        with (
            patch.object(self.mine, "load_data", side_effect=RuntimeError("boom")),
            self.assertRaises(RuntimeError),
        ):
            self.mine._event_transform(self.mine.cache_dir / "out.parquet")

        self.assertTrue(other_file.exists())

    def test_tmp_root_is_removed_once_empty(self):
        tmp_root = self.mine.cache_dir / "tmp"
        self.mine.create_tmpdir()
        self.other.create_tmpdir()

        self.mine.clean_tmpdir()
        self.assertTrue(tmp_root.exists())
        self.other.clean_tmpdir()
        self.assertFalse(tmp_root.exists())

    def test_clean_tmpdir_without_tmpdirs(self):
        self.mine.clean_tmpdir()
        self.assertFalse((self.mine.cache_dir / "tmp").exists())


if __name__ == "__main__":
    unittest.main()
