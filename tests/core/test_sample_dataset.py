import json
import pickle
import shutil
import tempfile
import unittest
from pathlib import Path

import torch
from litdata.streaming.writer import BinaryWriter
from torch.utils.data import IterableDataset

from pyhealth.datasets.sample_dataset import (
    SampleBuilder,
    SampleDataset,
    _litdata_merge,
    create_sample_dataset,
)
from pyhealth.datasets.utils import get_dataloader


class _PlainIterableDataset(IterableDataset):
    """Minimal non-SampleDataset iterable with a ``set_shuffle`` hook."""

    def __init__(self):
        self.shuffle = None

    def set_shuffle(self, shuffle):
        self.shuffle = shuffle

    def __iter__(self):
        return iter(
            {"feature": [float(index)], "label": index % 2}
            for index in range(4)
        )


class TestSampleDatasetParity(unittest.TestCase):
    def setUp(self):
        # Create a slightly larger dataset to make shuffling more obvious
        self.samples = [
            {"patient_id": f"p{i}", "record_id": f"r{i}", "feature": i, "label": i % 2}
            for i in range(20)
        ]
        self.input_schema = {"feature": "raw"}
        self.output_schema = {"label": "raw"}

    def _get_datasets(self):
        ds_disk = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            in_memory=False
        )
        ds_mem = create_sample_dataset(
            samples=self.samples,
            input_schema=self.input_schema,
            output_schema=self.output_schema,
            in_memory=True
        )
        return ds_disk, ds_mem

    def test_len(self):
        ds_disk, ds_mem = self._get_datasets()
        self.assertEqual(len(ds_disk), 20)
        self.assertEqual(len(ds_mem), 20)
        self.assertEqual(len(ds_disk), len(ds_mem))

    def test_getitem(self):
        ds_disk, ds_mem = self._get_datasets()
        for i in range(len(self.samples)):
            item_disk = ds_disk[i]
            item_mem = ds_mem[i]
            self.assertEqual(item_disk["feature"], item_mem["feature"])
            self.assertEqual(item_disk["label"], item_mem["label"])
            self.assertEqual(item_disk["patient_id"], item_mem["patient_id"])

    def test_iter(self):
        ds_disk, ds_mem = self._get_datasets()
        list_disk = list(ds_disk)
        list_mem = list(ds_mem)
        
        self.assertEqual(len(list_disk), len(list_mem))
        for d, m in zip(list_disk, list_mem):
            self.assertEqual(d["feature"], m["feature"])

    def test_subset_indices(self):
        ds_disk, ds_mem = self._get_datasets()
        indices = [0, 5, 10, 15, 19]
        
        sub_disk = ds_disk.subset(indices)
        sub_mem = ds_mem.subset(indices)
        
        self.assertEqual(len(sub_disk), len(sub_mem))
        self.assertEqual(len(sub_disk), 5)
        
        list_disk = list(sub_disk)
        list_mem = list(sub_mem)
        
        for d, m in zip(list_disk, list_mem):
            self.assertEqual(d["feature"], m["feature"])

    def test_subset_slice(self):
        ds_disk, ds_mem = self._get_datasets()
        s = slice(2, 18, 2)
        
        sub_disk = ds_disk.subset(s)
        sub_mem = ds_mem.subset(s)
        
        self.assertEqual(len(sub_disk), len(sub_mem))
        
        list_disk = list(sub_disk)
        list_mem = list(sub_mem)
        
        for d, m in zip(list_disk, list_mem):
            self.assertEqual(d["feature"], m["feature"])

    def test_subset_rebuilds_index_mappings(self):
        ds_disk, ds_mem = self._get_datasets()

        for dataset in (ds_disk, ds_mem):
            subset = dataset.subset([5, 2, 15])
            self.assertEqual(
                subset.patient_to_index,
                {"p5": [0], "p2": [1], "p15": [2]},
            )
            self.assertEqual(
                subset.record_to_index,
                {"r5": [0], "r2": [1], "r15": [2]},
            )

            nested_subset = subset.subset([2, 0])
            self.assertEqual(
                nested_subset.patient_to_index,
                {"p15": [0], "p5": [1]},
            )
            self.assertEqual(
                nested_subset.record_to_index,
                {"r15": [0], "r5": [1]},
            )

    def test_set_shuffle(self):
        ds_disk, ds_mem = self._get_datasets()
        
        # Test shuffle=True
        ds_disk.set_shuffle(True)
        ds_mem.set_shuffle(True)
        
        # Iterating should return all elements, but likely in different order than original
        # and potentially different order between disk and mem (implementation detail)
        # But the set of elements should be identical.
        
        items_disk = list(ds_disk)
        items_mem = list(ds_mem)
        
        self.assertEqual(len(items_disk), 20)
        self.assertEqual(len(items_mem), 20)
        
        # Check that we have the same set of features
        features_disk = sorted([x["feature"] for x in items_disk])
        features_mem = sorted([x["feature"] for x in items_mem])
        features_orig = sorted([x["feature"] for x in self.samples])
        
        self.assertEqual(features_disk, features_orig)
        self.assertEqual(features_mem, features_orig)
        
        # Test shuffle=False resets to original order
        ds_disk.set_shuffle(False)
        ds_mem.set_shuffle(False)
        
        items_disk_ordered = list(ds_disk)
        items_mem_ordered = list(ds_mem)
        
        for i in range(20):
            self.assertEqual(items_disk_ordered[i]["feature"], i)
            self.assertEqual(items_mem_ordered[i]["feature"], i)

    def test_close_preserves_caller_owned_directory(self):
        owner, _ = self._get_datasets()
        path = Path(owner.path)
        dataset = SampleDataset(path=str(path))

        try:
            dataset.close()
            self.assertTrue(path.exists())
            reopened = SampleDataset(path=str(path))
            self.assertEqual(reopened[0]["feature"], 0)
        finally:
            owner.close()

    def test_close_preserves_directory_shared_with_subset(self):
        owner, _ = self._get_datasets()
        path = Path(owner.path)
        subset = owner.subset([0])

        try:
            subset.close()
            self.assertTrue(path.exists())
        finally:
            owner.close()

    def test_close_removes_owned_temporary_directory(self):
        owner, _ = self._get_datasets()
        path = Path(owner.path)

        owner.close()

        self.assertFalse(path.exists())

    def test_dataloader_forwards_loader_kwargs(self):
        dataset, _ = self._get_datasets()
        try:
            loader = get_dataloader(
                dataset,
                batch_size=2,
                num_workers=0,
                pin_memory=False,
            )
            self.assertEqual(loader.num_workers, 0)
            self.assertFalse(loader.pin_memory)
        finally:
            dataset.close()

    def test_dataloader_forwards_kwargs_to_plain_dataset(self):
        dataset = _PlainIterableDataset()
        loader = get_dataloader(
            dataset, batch_size=2, num_workers=0, pin_memory=False
        )
        self.assertEqual(loader.num_workers, 0)
        self.assertFalse(loader.pin_memory)
        self.assertFalse(dataset.shuffle)
        features = sorted(
            int(value[0]) for batch in loader for value in batch["feature"]
        )
        self.assertEqual(features, [0, 1, 2, 3])

    def test_persistent_workers_with_shuffle_is_rejected(self):
        dataset, _ = self._get_datasets()
        try:
            with self.assertRaisesRegex(ValueError, "persistent_workers"):
                get_dataloader(
                    dataset,
                    batch_size=2,
                    shuffle=True,
                    num_workers=1,
                    persistent_workers=True,
                )
        finally:
            dataset.close()


class TestSampleDatasetReadsLitdataPickledValues(unittest.TestCase):
    """Values that litdata pickles on write must read back.

    Records written from ``SampleBuilder.transform`` output (the layout before
    ``STORAGE_FORMAT`` 2, still written by several tests) keep each value as
    its own litdata field, and litdata pickles the ones it has no serializer
    for, such as the ``None`` time of a ``stagenet_tensor`` field. From
    litdata 0.2.77 a reader unpickles them only when opened with
    ``allow_pickle=True``.
    """

    def setUp(self):
        self.samples = [
            {"patient_id": "p0", "labs": (None, [[1.0, 2.5], [4.1, 5.5]]), "label": 1},
            {"patient_id": "p1", "labs": (None, [[1.4, 3.2]]), "label": 0},
        ]
        builder = SampleBuilder({"labs": "stagenet_tensor"}, {"label": "binary"})
        builder.fit(self.samples)
        self.expected = [
            builder.transform({"sample": pickle.dumps(s)}) for s in self.samples
        ]
        self.path = tempfile.mkdtemp()
        # On Windows the reader's memory map keeps the chunk file open.
        self.addCleanup(shutil.rmtree, self.path, ignore_errors=True)
        builder.save(f"{self.path}/schema.pkl")
        writer = BinaryWriter(cache_dir=self.path, chunk_bytes="64MB")
        for i, record in enumerate(self.expected):
            writer.add_item(i, record)
        writer.done()
        _litdata_merge(Path(self.path))

    def assertSameSample(self, got, expected):
        self.assertEqual(got["patient_id"], expected["patient_id"])
        self.assertIsNone(got["labs"][0])
        self.assertTrue(torch.equal(got["labs"][1], expected["labs"][1]))
        self.assertTrue(torch.equal(got["label"], expected["label"]))

    def test_pickled_values_read_back(self):
        with open(f"{self.path}/index.json") as f:
            data_format = json.load(f)["config"]["data_format"]
        self.assertIn("pickle", data_format)  # else this test checks nothing

        dataset = SampleDataset(path=self.path)
        for i, expected in enumerate(self.expected):
            with self.subTest(read="index", i=i):
                self.assertSameSample(dataset[i], expected)
        with self.subTest(read="iteration"):
            got = list(dataset)
            self.assertEqual(len(got), len(self.expected))
            for sample, expected in zip(got, self.expected):
                self.assertSameSample(sample, expected)
        with self.subTest(read="subset"):
            self.assertSameSample(dataset.subset([1])[0], self.expected[1])


if __name__ == "__main__":
    unittest.main()
