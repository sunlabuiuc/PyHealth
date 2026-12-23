import os
import tempfile
import threading
import unittest
from datetime import datetime
from unittest.mock import patch

import polars as pl
import psutil

from pyhealth.datasets.base_dataset import BaseDataset


class MockDataset(BaseDataset):
    """Dataset that bypasses file loading for tests."""

    def __init__(self, data: pl.LazyFrame, **kwargs):
        self._data = data
        super().__init__(**kwargs)

    def load_data(self) -> pl.LazyFrame:
        return self._data


class TestBaseDataset(unittest.TestCase):
    def _single_row_data(self) -> pl.LazyFrame:
        return pl.LazyFrame(
            {
                "patient_id": ["1"],
                "event_type": ["test"],
                "timestamp": pl.Series([None], dtype=pl.Datetime("ms")),
                "test/value": [0],
            }
        )

    def test_cache_dir_varies_with_core_identifiers(self):
        base_kwargs = dict(
            tables=["table_a"],
            dataset_name="CacheDataset",
            dev=False,
        )

        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ):
            datasets = [
                MockDataset(
                    data=self._single_row_data(),
                    root="/data/root_a",
                    **base_kwargs,
                ),
                MockDataset(
                    data=self._single_row_data(),
                    root="/data/root_b",  # different root
                    **base_kwargs,
                ),
                MockDataset(
                    data=self._single_row_data(),
                    root="/data/root_a",
                    tables=["table_b"],  # different tables
                    dataset_name="CacheDataset",
                    dev=False,
                ),
                MockDataset(
                    data=self._single_row_data(),
                    root="/data/root_a",
                    tables=["table_a"],
                    dataset_name="OtherDataset",  # different dataset name
                    dev=False,
                ),
                MockDataset(
                    data=self._single_row_data(),
                    root="/data/root_a",
                    tables=["table_a"],
                    dataset_name="CacheDataset",
                    dev=True,  # different dev flag
                ),
            ]

            cache_dirs = [ds.cache_dir for ds in datasets]
            self.assertEqual(
                len(cache_dirs),
                len(set(cache_dirs)),
                "cache_dir should change when root/tables/dataset_name/dev change",
            )

    def test_event_df_cache_is_physically_sorted(self):
        unsorted_data = pl.LazyFrame(
            {
                "patient_id": ["3", "1", "2", "1"],
                "event_type": ["test"] * 4,
                "timestamp": pl.Series([None] * 4, dtype=pl.Datetime("ms")),
                "test/value": [10, 20, 30, 40],
            }
        )
        original_order = (
            unsorted_data.select("patient_id").collect().to_series().to_list()
        )

        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ):
            dataset = MockDataset(
                data=unsorted_data,
                root="/data/root_sort",
                tables=["table_a"],
                dataset_name="SortingDataset",
                dev=False,
            )

            # Trigger caching of global_event_df.parquet
            _ = dataset.global_event_df
            cache_path = dataset.cache_dir / "global_event_df.parquet"
            self.assertTrue(cache_path.exists(), "global_event_df cache should be created")

            cached_df = pl.read_parquet(cache_path)
            cached_order = cached_df["patient_id"].to_list()

            self.assertNotEqual(
                cached_order, original_order, "cache should not keep the unsorted order"
            )
            self.assertEqual(
                cached_order,
                sorted(cached_order),
                "cached global_event_df parquet must be sorted by patient_id",
            )

    def test_event_df_cache_is_physically_sorted_across_shards(self):
        # Force multiple output shards and verify patient_id order across them.
        n = 300_000
        unsorted_ids = [f"p{(i * 37) % n:06d}" for i in range(n)]
        unsorted_data = pl.LazyFrame(
            {
                "patient_id": unsorted_ids,
                "event_type": ["test"] * n,
                "timestamp": pl.Series([None] * n, dtype=pl.Datetime("ms")),
                "test/value": list(range(n)),
            }
        )
        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ), patch("pyhealth.datasets.base_dataset._EVENT_CACHE_SHARD_BYTES", 1024):
            dataset = MockDataset(
                data=unsorted_data,
                root="/data/root_sort_shards",
                tables=["table_a"],
                dataset_name="SortingShardsDataset",
                dev=False,
            )
            _ = dataset.global_event_df
            cache_path = dataset.cache_dir / "global_event_df.parquet"
            shards = sorted(cache_path.glob("*.parquet"))
            self.assertGreater(len(shards), 1)
            cached_order = []
            for shard in shards:
                cached_order.extend(pl.read_parquet(shard)["patient_id"].to_list())
            self.assertEqual(cached_order, sorted(unsorted_ids))

    def test_empty_event_df_cache_builds_and_scans_validly(self):
        # Empty event tables (normal mode, dev mode, or a sink that emits no
        # shard files) must still publish a valid, scannable Parquet cache.
        for dev in (False, True):
            empty_data = pl.LazyFrame(
                schema={
                    "patient_id": pl.String,
                    "event_type": pl.String,
                    "timestamp": pl.Datetime("ms"),
                    "test/value": pl.Int64,
                }
            )
            with tempfile.TemporaryDirectory() as cache_root, patch(
                "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
                return_value=cache_root,
            ):
                dataset = MockDataset(
                    data=empty_data,
                    root=f"/data/root_empty_{dev}",
                    tables=["table_a"],
                    dataset_name="EmptyDataset",
                    dev=dev,
                )
                out = dataset.global_event_df.collect()
                self.assertEqual(len(out), 0)
                self.assertEqual(
                    out.columns,
                    ["patient_id", "event_type", "timestamp", "test/value"],
                )
                cache_path = dataset.cache_dir / "global_event_df.parquet"
                self.assertTrue(BaseDataset._event_cache_valid(cache_path))

        # Also cover the fallback when PartitionBy sink emits no shard files.
        empty_data = pl.LazyFrame(
            schema={
                "patient_id": pl.String,
                "event_type": pl.String,
                "timestamp": pl.Datetime("ms"),
                "test/value": pl.Int64,
            }
        )
        orig_sink = pl.LazyFrame.sink_parquet

        def _noop_partition_sink(self_lf, path, *args, **kwargs):
            if isinstance(path, pl.PartitionBy):
                return None
            return orig_sink(self_lf, path, *args, **kwargs)

        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ), patch.object(pl.LazyFrame, "sink_parquet", _noop_partition_sink):
            dataset = MockDataset(
                data=empty_data,
                root="/data/root_empty_fallback",
                tables=["table_a"],
                dataset_name="EmptyFallbackDataset",
                dev=False,
            )
            out = dataset.global_event_df.collect()
            self.assertEqual(len(out), 0)
            self.assertTrue(
                BaseDataset._event_cache_valid(
                    dataset.cache_dir / "global_event_df.parquet"
                )
            )

    def test_dev_mode_keeps_1000_patients_across_partitions(self):
        # Dev mode must keep 1000 unique patients across the whole dataset.
        data = pl.LazyFrame(
            {
                "patient_id": [str(i) for i in range(1500)],
                "event_type": ["test"] * 1500,
                "timestamp": pl.Series([None] * 1500, dtype=pl.Datetime("ms")),
                "test/value": list(range(1500)),
            }
        )
        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ):
            dataset = MockDataset(
                data=data,
                root="/data/root_dev",
                tables=["table_a"],
                dataset_name="DevDataset",
                dev=True,
            )
            patients = dataset.global_event_df.select("patient_id").collect()
            self.assertEqual(patients["patient_id"].n_unique(), 1000)

    @unittest.skipIf(os.name == "nt", "open file descriptor counts are POSIX-only")
    def test_event_df_build_does_not_leak_file_descriptors(self):
        # Repeated event-table builds must not leak open file descriptors.
        proc = psutil.Process()

        def build(i: int) -> None:
            with tempfile.TemporaryDirectory() as cache_root, patch(
                "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
                return_value=cache_root,
            ):
                dataset = MockDataset(
                    data=self._single_row_data(),
                    root=f"/data/root_fd_{i}",
                    tables=["table_a"],
                    dataset_name="FdLeakDataset",
                    dev=False,
                )
                _ = dataset.global_event_df

        build(0)  # warm up one-time imports and handles
        before = proc.num_fds()
        for i in range(1, 5):
            build(i)
        leaked = proc.num_fds() - before
        self.assertLess(
            leaked, 4, f"{leaked} file descriptors leaked across 4 dataset builds"
        )

    def test_interrupted_event_df_build_is_not_reused(self):
        # A build interrupted (Ctrl-C) after writing part of the table must not
        # leave that part at the cache path, where the next run would reuse it.
        data = pl.LazyFrame(
            {
                "patient_id": ["1", "2", "3"],
                "event_type": ["test"] * 3,
                "timestamp": pl.Series([None] * 3, dtype=pl.Datetime("ms")),
                "test/value": [1, 2, 3],
            }
        )

        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ):
            def dataset():
                return MockDataset(
                    data=data,
                    root="/data/root_interrupt",
                    tables=["table_a"],
                    dataset_name="InterruptDataset",
                    dev=False,
                )

            first = dataset()
            cache_path = first.cache_dir / "global_event_df.parquet"

            def interrupted(output_dir):
                # one part file is on disk when Ctrl-C arrives
                output_dir.mkdir(parents=True)
                data.head(1).collect().write_parquet(output_dir / "part.0.parquet")
                self.assertFalse(cache_path.exists())  # nothing published yet
                raise KeyboardInterrupt

            with patch.object(first, "_event_transform", interrupted), \
                    self.assertRaises(KeyboardInterrupt):
                _ = first.global_event_df
            self.assertFalse(cache_path.exists())
            self.assertEqual(list(first.cache_dir.glob("*.building")), [])

            second = dataset()
            patients = second.global_event_df.collect()["patient_id"].to_list()
            self.assertEqual(sorted(patients), ["1", "2", "3"])
            self.assertEqual(list(second.cache_dir.glob("*.building")), [])

    def test_concurrent_event_df_builds_run_once(self):
        # Two datasets on the same cache: while the first builds (holding the
        # lock), the second waits, then finds the published table and does not
        # build it again.
        data = pl.LazyFrame(
            {
                "patient_id": ["1", "2", "3"],
                "event_type": ["test"] * 3,
                "timestamp": pl.Series([None] * 3, dtype=pl.Datetime("ms")),
                "test/value": [1, 2, 3],
            }
        )

        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ):
            def dataset():
                return MockDataset(
                    data=data,
                    root="/data/root_concurrent",
                    tables=["table_a"],
                    dataset_name="ConcurrentDataset",
                    dev=False,
                )

            first, second = dataset(), dataset()
            self.assertEqual(first.cache_dir, second.cache_dir)
            building, release = threading.Event(), threading.Event()
            builds, errors = [], []

            def transform(name):
                def build(output_dir):
                    builds.append(name)
                    building.set()
                    self.assertTrue(release.wait(30))
                    output_dir.mkdir(parents=True)
                    data.collect().write_parquet(output_dir / "part.0.parquet")

                return build

            def read(ds):
                try:
                    _ = ds.global_event_df
                except BaseException as e:  # surfaced by the main thread
                    errors.append(e)

            with patch.object(first, "_event_transform", transform("first")), \
                    patch.object(second, "_event_transform", transform("second")):
                a = threading.Thread(target=read, args=(first,))
                a.start()
                self.assertTrue(building.wait(30))
                b = threading.Thread(target=read, args=(second,))
                b.start()
                b.join(1.0)
                self.assertTrue(b.is_alive())  # waiting for the lock
                release.set()
                a.join(30)
                b.join(30)

            self.assertEqual(errors, [])
            self.assertEqual(builds, ["first"])
            patients = second.global_event_df.collect()["patient_id"].to_list()
            self.assertEqual(sorted(patients), ["1", "2", "3"])
            self.assertEqual(list(second.cache_dir.glob("*.building")), [])

    def test_event_df_builds_in_notebook(self):
        with tempfile.TemporaryDirectory() as cache_root, patch(
            "pyhealth.datasets.base_dataset.platformdirs.user_cache_dir",
            return_value=cache_root,
        ), patch(
            "pyhealth.datasets.base_dataset.in_notebook", return_value=True
        ):
            dataset = MockDataset(
                data=self._single_row_data(),
                root="/data/root_notebook",
                tables=["table_a"],
                dataset_name="NotebookDataset",
                dev=False,
            )
            _ = dataset.global_event_df
            self.assertTrue(
                (dataset.cache_dir / "global_event_df.parquet").exists()
            )

    def test_empty_string_handling(self):
        import os
        from dataclasses import dataclass
        from typing import List

        # Create a temporary directory and a CSV file
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "data.csv")
            # Create CSV with empty strings
            # pid, time, val
            # p1, 2020-01-01, v1
            # p2, "", v2  -> missing time
            # "", 2020-01-02, v3 -> missing pid
            # p3, 2020-01-03, "" -> missing val
            with open(csv_path, "w") as f:
                f.write("pid,time,val\n")
                f.write("p1,2020-01-01,v1\n")
                f.write("p2,,v2\n")
                f.write(",2020-01-02,v3\n")
                f.write("p3,2020-01-03,\n")

            @dataclass
            class TableConfig:
                file_path: str
                patient_id: str
                timestamp: str
                timestamp_format: str
                attributes: List[str]
                join: List = None

                def __post_init__(self):
                    if self.join is None:
                        self.join = []

            @dataclass
            class Config:
                tables: dict

            config = Config(
                tables={
                    "table1": TableConfig(
                        file_path="data.csv",
                        patient_id="pid",
                        timestamp="time",
                        timestamp_format="%Y-%m-%d",
                        attributes=["val"]
                    )
                }
            )
            
            class ConcreteDataset(BaseDataset):
                pass

            dataset = ConcreteDataset(
                root=tmp_dir,
                tables=["table1"],
                dataset_name="TestDataset",
                cache_dir=tmp_dir
            )
            dataset.config = config

            # Load data
            # load_table returns a Polars LazyFrame
            df = dataset.load_table("table1")
            out = df.collect()

            # Verify
            # Row 0: p1, 2020-01-01, v1
            self.assertEqual(out["patient_id"][0], "p1")
            self.assertEqual(out["timestamp"][0], datetime(2020, 1, 1))
            self.assertEqual(out["table1/val"][0], "v1")

            # Row 1: p2, None, v2
            self.assertEqual(out["patient_id"][1], "p2")
            self.assertIsNone(out["timestamp"][1])
            self.assertEqual(out["table1/val"][1], "v2")

            # Row 2: None, 2020-01-02, v3
            self.assertIsNone(out["patient_id"][2])
            self.assertEqual(out["timestamp"][2], datetime(2020, 1, 2))
            self.assertEqual(out["table1/val"][2], "v3")

            # Row 3: p3, 2020-01-03, None
            self.assertEqual(out["patient_id"][3], "p3")
            self.assertEqual(out["timestamp"][3], datetime(2020, 1, 3))
            self.assertIsNone(out["table1/val"][3])

    def test_empty_string_handling_composite_timestamp(self):
        import os
        from dataclasses import dataclass
        from typing import List

        # Create a temporary directory and a CSV file
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = os.path.join(tmp_dir, "data_composite.csv")
            # Create CSV with empty strings in composite timestamp fields
            # pid, year, month, day, val
            # p1, 2020, 01, 01, v1 -> 2020-01-01
            # p2, 2020, , 02, v2   -> missing month -> NaT
            # p3, , 01, 03, v3     -> missing year -> NaT
            with open(csv_path, "w") as f:
                f.write("pid,year,month,day,val\n")
                f.write("p1,2020,01,01,v1\n")
                f.write("p2,2020,,02,v2\n")
                f.write("p3,,01,03,v3\n")

            @dataclass
            class TableConfig:
                file_path: str
                patient_id: str
                timestamp: List[str]
                timestamp_format: str
                attributes: List[str]
                join: List = None

                def __post_init__(self):
                    if self.join is None:
                        self.join = []

            @dataclass
            class Config:
                tables: dict

            config = Config(
                tables={
                    "table1": TableConfig(
                        file_path="data_composite.csv",
                        patient_id="pid",
                        timestamp=["year", "month", "day"],
                        timestamp_format="%Y%m%d",
                        attributes=["val"]
                    )
                }
            )
            
            class ConcreteDataset(BaseDataset):
                pass

            dataset = ConcreteDataset(
                root=tmp_dir,
                tables=["table1"],
                dataset_name="TestDatasetComposite",
                cache_dir=tmp_dir
            )
            dataset.config = config

            # Load data
            df = dataset.load_table("table1")
            out = df.collect()

            # Verify
            # Row 0: p1, 2020-01-01
            self.assertEqual(out["patient_id"][0], "p1")
            self.assertEqual(out["timestamp"][0], datetime(2020, 1, 1))
            self.assertEqual(out["table1/val"][0], "v1")

            # Row 1: p2, None
            self.assertEqual(out["patient_id"][1], "p2")
            self.assertIsNone(out["timestamp"][1])
            self.assertEqual(out["table1/val"][1], "v2")

            # Row 2: p3, None
            self.assertEqual(out["patient_id"][2], "p3")
            self.assertIsNone(out["timestamp"][2])
            self.assertEqual(out["table1/val"][2], "v3")

    def test_null_patient_id_unique_across_partitions(self):
        """A table config with ``patient_id: null`` must give every row a
        globally unique ``patient_id``.
        """
        from pyhealth.datasets.configs.config import DatasetConfig

        class _NullPatientDataset(BaseDataset):
            def __init__(self, config, root="/tmp/x"):
                self.config = config
                self.root = root

        ds = _NullPatientDataset(
            DatasetConfig(
                version="1.0",
                tables={"t": {"file_path": "t.csv", "attributes": ["value"]}},
            )
        )
        frame = pl.LazyFrame({"value": list(range(6))})
        with patch.object(ds, "_scan_table", return_value=frame):
            out = ds.load_table("t").collect()
        self.assertEqual(len(out), 6)
        self.assertEqual(out["patient_id"].n_unique(), 6)
        self.assertEqual(sorted(out["patient_id"].to_list()), [str(i) for i in range(6)])

    def test_tz_aware_parquet_timestamp_converted_to_naive_utc(self):
        """Timezone-aware Parquet timestamps normalize to naive UTC ms."""
        from pyhealth.datasets.configs.config import DatasetConfig

        with tempfile.TemporaryDirectory() as tmp_dir:
            pq_path = os.path.join(tmp_dir, "events.parquet")
            # 08:00 America/New_York (EST, UTC-5) == 13:00 UTC
            pl.DataFrame(
                {
                    "pid": ["p1", "p2"],
                    "ts": pl.Series(
                        [datetime(2020, 1, 1, 8, 0), None],
                        dtype=pl.Datetime("us"),
                    ).dt.replace_time_zone("America/New_York"),
                    "val": ["a", "b"],
                }
            ).write_parquet(pq_path)

            config = DatasetConfig(
                version="1.0",
                tables={
                    "events": {
                        "file_path": "events.parquet",
                        "patient_id": "pid",
                        "timestamp": "ts",
                        "attributes": ["val"],
                    }
                },
            )

            class _ParquetDataset(BaseDataset):
                pass

            ds = _ParquetDataset(
                root=tmp_dir,
                tables=["events"],
                dataset_name="TzAwareParquetDataset",
                cache_dir=tmp_dir,
            )
            ds.config = config
            out = ds.load_table("events").collect()
            self.assertEqual(out["timestamp"].dtype, pl.Datetime("ms", time_zone=None))
            self.assertEqual(out["timestamp"][0], datetime(2020, 1, 1, 13, 0))
            self.assertIsNone(out["timestamp"][1])

    def test_csv_multiline_quoted_fields_and_invalid_utf8(self):
        """CSV scanning preserves quoted newlines and decodes invalid UTF-8 lossily."""
        import gzip
        from pathlib import Path
        from pyhealth.datasets.configs.config import DatasetConfig

        raw_csv = (
            b"pid,time,note\n"
            b'p1,2020-01-01,"line 1\nline 2"\n'
            b"p2,2020-01-02,bad\xffbyte\n"
        )
        for filename, compressed in (("notes.csv", False), ("notes.csv.gz", True)):
            with tempfile.TemporaryDirectory() as tmp_dir:
                out_path = Path(tmp_dir) / filename
                if compressed:
                    with gzip.open(out_path, "wb") as f:
                        f.write(raw_csv)
                else:
                    out_path.write_bytes(raw_csv)
                config = DatasetConfig(
                    version="1.0",
                    tables={
                        "notes": {
                            "file_path": filename,
                            "patient_id": "pid",
                            "timestamp": "time",
                            "timestamp_format": "%Y-%m-%d",
                            "attributes": ["note"],
                        }
                    },
                )

                class _NotesDataset(BaseDataset):
                    pass

                ds = _NotesDataset(
                    root=tmp_dir,
                    tables=["notes"],
                    dataset_name=f"Notes_{filename}",
                    cache_dir=tmp_dir,
                )
                ds.config = config
                out = ds.load_table("notes").collect()
                self.assertEqual(out["patient_id"].to_list(), ["p1", "p2"])
                self.assertEqual(out["notes/note"][0], "line 1\nline 2")
                self.assertEqual(out["notes/note"][1], "bad\ufffdbyte")


if __name__ == "__main__":
    unittest.main()
