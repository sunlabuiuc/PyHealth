"""Tests for SHHSDataset (PyHealth 2.0 migration).

Covers:
- ``_parse_patient_id`` / ``_label_rel_path`` helpers
- ``prepare_metadata`` producing per-visit CSVs with **absolute**
  ``signal_file`` and ``label_file`` paths
- EDFs without a Profusion annotation are skipped (matching
  ``NSRRSleepDataset``)
- the ``SHHSDataset`` constructor (covers ``__init__``)
- the metadata cache-fallback branch (CSV present only in the home cache),
  using a temporary ``HOME`` so the test does not pollute the real cache
- dev-mode semantics: the metadata CSV always holds the full patient set
  (``dev`` is applied by ``BaseDataset`` at load time, not by truncating the
  CSV)
"""

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd
import polars as pl

from pyhealth.datasets.shhs import (
    SHHSDataset,
    _label_candidates,
    _label_rel_path,
    _parse_patient_id,
)


class TestHelpers(unittest.TestCase):
    def test_parse_patient_id_shhs1(self):
        self.assertEqual(_parse_patient_id("shhs1-200001.edf"), "200001")

    def test_parse_patient_id_shhs2(self):
        self.assertEqual(_parse_patient_id("shhs2-300002.edf"), "300002")

    def test_parse_patient_id_various(self):
        self.assertEqual(_parse_patient_id("shhs1-123456.edf"), "123456")
        self.assertEqual(_parse_patient_id("shhs2-999999.edf"), "999999")

    def test_label_rel_path_shhs1(self):
        self.assertEqual(
            _label_rel_path("shhs1", "200001"),
            "annotations-events-profusion/shhs1/shhs1-200001-profusion.xml",
        )

    def test_label_rel_path_shhs2_uses_label_subdir(self):
        self.assertEqual(
            _label_rel_path("shhs2", "200001"),
            "annotations-events-profusion/label/shhs2-200001-profusion.xml",
        )


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"")


def _label_path(root: Path, visit: str, patient_id: str) -> Path:
    subdir = "shhs1" if visit == "shhs1" else "label"
    return root / "annotations-events-profusion" / subdir / (
        f"{visit}-{patient_id}-profusion.xml"
    )


def _make_shhs_layout(
    root: Path, n_shhs1: int = 3, n_shhs2: int = 2, with_labels: bool = True
) -> None:
    for i in range(n_shhs1):
        pid = str(100001 + i)
        _touch(root / "edfs" / "shhs1" / f"shhs1-{pid}.edf")
        if with_labels:
            _touch(_label_path(root, "shhs1", pid))
    for i in range(n_shhs2):
        pid = str(100001 + i)
        _touch(root / "edfs" / "shhs2" / f"shhs2-{pid}.edf")
        if with_labels:
            _touch(_label_path(root, "shhs2", pid))


class TestPrepareMetadata(unittest.TestCase):
    def test_creates_expected_csvs(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=2, n_shhs2=1)

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()

            shhs1_csv = root / "shhs-shhs1-pyhealth.csv"
            shhs2_csv = root / "shhs-shhs2-pyhealth.csv"
            self.assertTrue(shhs1_csv.exists())
            self.assertTrue(shhs2_csv.exists())

            df1 = pd.read_csv(shhs1_csv)
            df2 = pd.read_csv(shhs2_csv)
            self.assertEqual(len(df1), 2)
            self.assertEqual(len(df2), 1)
            for col in ("patient_id", "signal_file", "label_file"):
                self.assertIn(col, df1.columns)
                self.assertIn(col, df2.columns)

            self.assertEqual(str(df1.loc[0, "patient_id"]), "100001")
            self.assertTrue(str(df1.loc[0, "signal_file"]).endswith("shhs1-100001.edf"))
            self.assertIn("shhs1-100001-profusion.xml", str(df1.loc[0, "label_file"]))

            self.assertEqual(str(df2.loc[0, "patient_id"]), "100001")
            self.assertTrue(str(df2.loc[0, "signal_file"]).endswith("shhs2-100001.edf"))
            self.assertIn("shhs2-100001-profusion.xml", str(df2.loc[0, "label_file"]))

    def test_signal_file_is_absolute(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()

            df1 = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            sig = str(df1.loc[0, "signal_file"])
            self.assertTrue(os.path.isabs(sig), f"signal_file not absolute: {sig}")
            self.assertTrue(Path(sig).exists(), "signal_file does not exist on disk")

            df2 = pd.read_csv(root / "shhs-shhs2-pyhealth.csv")
            lab = str(df2.loc[0, "label_file"])
            self.assertTrue(os.path.isabs(lab), f"label_file not absolute: {lab}")
            self.assertIn("annotations-events-profusion/label/", lab)

    def test_label_file_is_absolute_and_under_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()

            df1 = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            lab = str(df1.loc[0, "label_file"])
            self.assertTrue(os.path.isabs(lab))
            self.assertTrue(lab.startswith(str(root.resolve())))
            self.assertIn("annotations-events-profusion/shhs1/", lab)

    def test_multiple_patients_sorted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for pid in (300003, 100001, 200002):
                _touch(root / "edfs" / "shhs1" / f"shhs1-{pid}.edf")
                _touch(_label_path(root, "shhs1", str(pid)))
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()
            df = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            self.assertEqual(len(df), 3)
            pids = [str(x) for x in df["patient_id"].tolist()]
            self.assertEqual(pids, sorted(pids))

    def test_missing_edf_dir_is_handled(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()  # should not raise
            self.assertFalse((root / "shhs-shhs1-pyhealth.csv").exists())

    def test_empty_edf_dir_writes_no_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "edfs" / "shhs1").mkdir(parents=True)
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()
            self.assertFalse((root / "shhs-shhs1-pyhealth.csv").exists())

    def test_skips_edf_without_label(self):
        # An EDF with no Profusion annotation is skipped (like NSRRSleepDataset).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "edfs" / "shhs1" / "shhs1-100001.edf")
            _touch(root / "edfs" / "shhs1" / "shhs1-100002.edf")
            _touch(_label_path(root, "shhs1", "100001"))  # label for 100001 only
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()
            df = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            self.assertEqual(len(df), 1)
            self.assertEqual(str(df.loc[0, "patient_id"]), "100001")

    def test_existing_csv_is_left_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)
            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()
            csv1 = root / "shhs-shhs1-pyhealth.csv"
            self.assertTrue(csv1.exists())
            csv1.write_text("modified\n")
            ds.prepare_metadata()
            self.assertEqual(csv1.read_text(), "modified\n")


class TestConstructor(unittest.TestCase):
    def test_constructor_builds_and_loads_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=2, n_shhs2=2)
            ds = SHHSDataset(root=str(root))
            self.assertEqual(ds.tables, ["shhs1", "shhs2"])
            self.assertEqual(ds.dataset_name, "shhs")
            self.assertTrue((root / "shhs-shhs1-pyhealth.csv").exists())
            self.assertTrue((root / "shhs-shhs2-pyhealth.csv").exists())

    def test_constructor_dev_metadata_holds_full_set(self):
        # dev mode is applied by BaseDataset at load time (caps loaded
        # patients); the metadata CSV itself must still hold the full set.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for i in range(8):
                pid = str(100001 + i)
                _touch(root / "edfs" / "shhs1" / f"shhs1-{pid}.edf")
                _touch(_label_path(root, "shhs1", pid))
            ds = SHHSDataset(root=str(root), dev=True)
            df = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            self.assertEqual(len(df), 8)


class TestCacheFallback(unittest.TestCase):
    def test_uses_cached_metadata_when_root_has_no_csv(self):
        from pyhealth.datasets.metadata_csv import metadata_cache_dir

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)

            # Use a temporary HOME so the home cache lives under tmp and the
            # test does not pollute the real ~/.cache/pyhealth.
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                cache_dir = metadata_cache_dir(str(root), "shhs")
                cache_dir.mkdir(parents=True, exist_ok=True)
                for visit in ("shhs1", "shhs2"):
                    df = pd.DataFrame(
                        [
                            {
                                "patient_id": "100001",
                                "signal_file": str(root / "edfs" / visit / f"{visit}-100001.edf"),
                                "label_file": str(root / "annotations-events-profusion" / "x.xml"),
                            }
                        ]
                    )
                    df.to_csv(cache_dir / f"shhs-{visit}-pyhealth.csv", index=False)

                ds = SHHSDataset(root=str(root))
                # The dataset should resolve to the cache directory.
                self.assertEqual(str(ds.root), str(cache_dir))


class TestConfigYaml(unittest.TestCase):
    def test_config_yaml_exists_and_valid(self):
        config_path = (
            Path(__file__).parent.parent.parent
            / "pyhealth" / "datasets" / "configs" / "shhs.yaml"
        )
        self.assertTrue(config_path.exists(), f"Config not found at {config_path}")
        content = config_path.read_text()
        for token in ("shhs1", "shhs2", "patient_id", "signal_file", "label_file"):
            self.assertIn(token, content)


# ---------------------------------------------------------------------------
# 2026-12-07 review fixes:
#   1. default_task -> SHHSMultimodalSleepStaging (reads signal_file/label_file)
#   2. refresh_cache=True rebuilds the metadata CSVs
#   3. mixed raw/cache metadata locations are staged into one directory
# ---------------------------------------------------------------------------

import numpy as np

from pyhealth.datasets.shhs import _unify_metadata_root
from pyhealth.data import Patient
from pyhealth.datasets.metadata_csv import metadata_cache_dir
from pyhealth.tasks import SHHSMultimodalSleepStaging


def _write_synthetic_edf(path: Path, n_records: int = 60, nsamp: int = 100) -> None:
    """Write a minimal valid single-channel (ECG) EDF the task can read."""
    path.parent.mkdir(parents=True, exist_ok=True)
    header_bytes = 256 + 256
    def pad(b: bytes, n: int) -> bytes:
        return b.ljust(n, b" ")

    header = bytearray(256)
    header[0:8] = pad(b"0", 8)
    header[184:192] = pad(str(header_bytes).encode(), 8)
    header[236:244] = pad(str(n_records).encode(), 8)
    header[244:252] = pad(b"1.0", 8)
    header[252:256] = pad(b"1", 4)

    desc = bytearray(256)
    desc[0:16] = pad(b"ECG", 16)
    desc[96:104] = pad(b"uV", 8)
    desc[104:112] = pad(b"-1.0", 8)
    desc[112:120] = pad(b"1.0", 8)
    desc[120:128] = pad(b"-32768", 8)
    desc[128:136] = pad(b"32767", 8)
    desc[216:224] = pad(str(nsamp).encode(), 8)

    t = np.arange(n_records * nsamp, dtype=np.float64)
    wave = ((np.sin(t / 40.0) * 0.6 + 0.4 * np.sin(t / 7.0)) * 30000).astype(np.int16)
    with open(path, "wb") as f:
        f.write(bytes(header))
        f.write(bytes(desc))
        f.write(wave.astype("<i2").tobytes())


def _write_synthetic_xml(path: Path, codes=(0, 3)) -> None:
    """Write a Profusion-style XML with one stage code per 30 s epoch."""
    path.parent.mkdir(parents=True, exist_ok=True)
    stages = "\n".join(f"<SleepStage>{c}</SleepStage>" for c in codes)
    path.write_text(f"<Profusion><SleepStages>{stages}</SleepStages></Profusion>")


class _FakeEvent:
    def __init__(self, signal_file: str, label_file: str):
        self.signal_file = signal_file
        self.label_file = label_file


class _FakePatient:
    """Just enough surface for SHHSMultimodalSleepStaging.__call__."""

    def __init__(self, events, patient_id: str):
        self._events = events
        self.patient_id = patient_id

    def get_events(self, *args, **kwargs):
        return self._events


class TestDefaultTask(unittest.TestCase):
    def test_default_task_is_shhs_multimodal(self):
        task = SHHSDataset.default_task.fget(None)  # property getter
        self.assertIsInstance(task, SHHSMultimodalSleepStaging)
        self.assertEqual(task.task_name, "SHHSMultimodalSleepStaging")

    def test_default_task_reads_signal_and_label_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            edf = root / "edfs" / "shhs1" / "shhs1-200001.edf"
            xml = _label_path(root, "shhs1", "200001")
            _write_synthetic_edf(edf)
            _write_synthetic_xml(xml, codes=(0, 3))

            task = SHHSDataset.default_task.fget(None)  # property getter
            patient = _FakePatient([_FakeEvent(str(edf), str(xml))], "200001")
            samples = task(patient)

            self.assertGreater(len(samples), 0)
            first = samples[0]
            for key in ("ecg", "availability_mask", "label", "epoch_index"):
                self.assertIn(key, first)
            self.assertEqual(first["epoch_index"], 0)
            self.assertEqual([s["label"] for s in samples], [0, 2])


class TestRefreshCache(unittest.TestCase):
    def test_refresh_cache_rebuilds_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=2, n_shhs2=0)
            SHHSDataset(root=str(root))
            self.assertEqual(len(pd.read_csv(root / "shhs-shhs1-pyhealth.csv")), 2)

            _touch(root / "edfs" / "shhs1" / "shhs1-100003.edf")
            _touch(_label_path(root, "shhs1", "100003"))
            SHHSDataset(root=str(root))
            self.assertEqual(len(pd.read_csv(root / "shhs-shhs1-pyhealth.csv")), 2)

            SHHSDataset(root=str(root), refresh_cache=True)
            df = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
            self.assertEqual(len(df), 3)
            self.assertIn("100003", [str(x) for x in df["patient_id"].tolist()])

    def test_refresh_cache_accepts_kwarg_without_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)
            ds = SHHSDataset(root=str(root), refresh_cache=True)
            self.assertEqual(ds.tables, ["shhs1", "shhs2"])


class TestMixedMetadataLocations(unittest.TestCase):
    def test_stages_split_csvs_into_one_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=1)

            with mock.patch.dict(os.environ, {"HOME": tmp}):
                cache_dir = metadata_cache_dir(str(root), "shhs")
                cache_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame(
                    [
                        {
                            "patient_id": "100001",
                            "signal_file": str(root / "edfs" / "shhs1" / "shhs1-100001.edf"),
                            "label_file": str(_label_path(root, "shhs1", "100001")),
                        }
                    ]
                ).to_csv(root / "shhs-shhs1-pyhealth.csv", index=False)
                pd.DataFrame(
                    [
                        {
                            "patient_id": "100001",
                            "signal_file": str(root / "edfs" / "shhs2" / "shhs2-100001.edf"),
                            "label_file": str(_label_path(root, "shhs2", "100001")),
                        }
                    ]
                ).to_csv(cache_dir / "shhs-shhs2-pyhealth.csv", index=False)

                unified = Path(_unify_metadata_root(str(root)))
                self.assertTrue((unified / "shhs-shhs1-pyhealth.csv").exists())
                self.assertTrue((unified / "shhs-shhs2-pyhealth.csv").exists())

                ds = SHHSDataset(root=str(root))
                ds_root = Path(ds.root)
                self.assertTrue((ds_root / "shhs-shhs1-pyhealth.csv").exists())
                self.assertTrue((ds_root / "shhs-shhs2-pyhealth.csv").exists())



# ---------------------------------------------------------------------------
# 2026-12-11 review fixes:
#   1. single-visit root (only shhs1) loads instead of failing on a missing
#      table (solarsys AI review)
#   2. a complete raw root is not clobbered by a stale cache copy of a single
#      visit (anaba5is review)
# ---------------------------------------------------------------------------


class TestSingleVisitRoot(unittest.TestCase):
    def test_single_visit_root_loads(self):
        # A root with only shhs1 (no shhs2) must load instead of failing on a
        # missing table. The 1.x class accepted a root with a single visit, so
        # declaring both tables unconditionally was a regression.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            edf = root / "edfs" / "shhs1" / "shhs1-200001.edf"
            xml = _label_path(root, "shhs1", "200001")
            _write_synthetic_edf(edf)
            _write_synthetic_xml(xml, codes=(0, 3))

            ds = SHHSDataset(root=str(root))
            self.assertEqual(ds.tables, ["shhs1"])
            # load_data() must not raise FileNotFoundError for the absent shhs2.
            df = ds.load_data()
            self.assertIn("shhs1/signal_file", df.columns)
            self.assertNotIn("shhs2/signal_file", df.columns)

    def test_empty_root_raises_clear_error(self):
        # A root with no SHHS metadata at all raises a clear error rather than
        # a confusing FileNotFoundError deep in BaseDataset.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                SHHSDataset(root=str(root))


class TestCompleteRawWinsOverStaleCache(unittest.TestCase):
    def test_complete_raw_dir_not_clobbered_by_stale_cache(self):
        # Regression (Dec 11 review): when raw holds a complete set (shhs1 +
        # shhs2) and the cache holds a stale single-visit copy, the raw root
        # must win untouched -- the original shhs1 bytes are preserved and both
        # visits load.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                cache_dir = metadata_cache_dir(str(root), "shhs")
                cache_dir.mkdir(parents=True, exist_ok=True)
                # Stale cache copy of shhs1.
                pd.DataFrame(
                    [
                        {
                            "patient_id": "stale",
                            "signal_file": str(root / "edfs" / "shhs1" / "shhs1-stale.edf"),
                            "label_file": str(_label_path(root, "shhs1", "stale")),
                        }
                    ]
                ).to_csv(cache_dir / "shhs-shhs1-pyhealth.csv", index=False)
                # Complete raw root: shhs1 (fresh) + shhs2 (second).
                pd.DataFrame(
                    [
                        {
                            "patient_id": "fresh",
                            "signal_file": str(root / "edfs" / "shhs1" / "shhs1-fresh.edf"),
                            "label_file": str(_label_path(root, "shhs1", "fresh")),
                        }
                    ]
                ).to_csv(root / "shhs-shhs1-pyhealth.csv", index=False)
                pd.DataFrame(
                    [
                        {
                            "patient_id": "second",
                            "signal_file": str(root / "edfs" / "shhs2" / "shhs2-second.edf"),
                            "label_file": str(_label_path(root, "shhs2", "second")),
                        }
                    ]
                ).to_csv(root / "shhs-shhs2-pyhealth.csv", index=False)

                ds = SHHSDataset(root=str(root))
                self.assertEqual(ds.tables, ["shhs1", "shhs2"])
                self.assertEqual(str(ds.root), str(root))
                # The original raw shhs1 CSV bytes are preserved (not replaced
                # by the stale cache copy).
                df1 = pd.read_csv(root / "shhs-shhs1-pyhealth.csv")
                self.assertEqual(
                    [str(x) for x in df1["patient_id"].tolist()], ["fresh"]
                )
                # Both visits load.
                df = ds.load_data()
                self.assertIn("shhs1/signal_file", df.columns)
                self.assertIn("shhs2/signal_file", df.columns)



# ---------------------------------------------------------------------------
# 2026-12-12 review fix (anaba5is):
#   visit discovery must use the configured table paths and the base loader's
#   gzip fallback, so a table stored as .csv.gz (or named via config_path) is
#   discovered exactly as BaseDataset.load_table reads it. Previously the
#   __init__ check only looked for the plain .csv name and silently dropped a
#   gzip or custom-named table.
# ---------------------------------------------------------------------------


class TestGzipAndCustomNameDiscovery(unittest.TestCase):
    def _row(self, pid: str, visit: str, root: Path) -> dict:
        return {
            "patient_id": pid,
            "signal_file": str(root / "edfs" / visit / f"{visit}-{pid}.edf"),
            "label_file": str(_label_path(root, visit, pid)),
        }

    def test_mixed_plain_and_gzip_tables_both_load(self):
        # Regression (Dec 12): a raw dir holding shhs1 as .csv and shhs2 as
        # .csv.gz must load BOTH patients. The base loader reads the .gz twin,
        # so discovery must too -- the old plain-.csv check dropped shhs2.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([self._row("100001", "shhs1", root)]).to_csv(
                root / "shhs-shhs1-pyhealth.csv", index=False
            )
            pd.DataFrame([self._row("200002", "shhs2", root)]).to_csv(
                root / "shhs-shhs2-pyhealth.csv.gz", index=False
            )
            self.assertTrue((root / "shhs-shhs1-pyhealth.csv").exists())
            self.assertTrue((root / "shhs-shhs2-pyhealth.csv.gz").exists())
            self.assertFalse((root / "shhs-shhs2-pyhealth.csv").exists())

            ds = SHHSDataset(root=str(root))
            self.assertEqual(ds.tables, ["shhs1", "shhs2"])

            df = ds.load_data()
            # Both tables loaded: the per-visit attribute columns are present.
            self.assertIn("shhs1/signal_file", df.columns)
            self.assertIn("shhs2/signal_file", df.columns)
            # And both patients are present (patient_id is the shared join key).
            mat = df.compute() if hasattr(df, "compute") else df.collect()
            if hasattr(mat, "to_pandas"):
                mat = mat.to_pandas()
            pids = sorted({str(x) for x in mat["patient_id"].tolist()})
            self.assertEqual(pids, ["100001", "200002"])

    def test_custom_table_names_via_config_path(self):
        # Regression (Dec 12): two custom CSV names supplied via config_path
        # must both be discovered (the old check only knew the default names).
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([self._row("100001", "shhs1", root)]).to_csv(
                root / "shhs1_custom.csv", index=False
            )
            pd.DataFrame([self._row("200002", "shhs2", root)]).to_csv(
                root / "shhs2_custom.csv", index=False
            )
            cfg = root / "shhs_custom.yaml"
            cfg.write_text(
                'version: "2.0.1"\n'
                "tables:\n"
                "  shhs1:\n"
                '    file_path: "shhs1_custom.csv"\n'
                '    patient_id: "patient_id"\n'
                "    timestamp: null\n"
                '    attributes: ["signal_file", "label_file"]\n'
                "  shhs2:\n"
                '    file_path: "shhs2_custom.csv"\n'
                '    patient_id: "patient_id"\n'
                "    timestamp: null\n"
                '    attributes: ["signal_file", "label_file"]\n'
            )

            ds = SHHSDataset(root=str(root), config_path=str(cfg))
            self.assertEqual(ds.tables, ["shhs1", "shhs2"])

            df = ds.load_data()
            # Both tables loaded: the per-visit attribute columns are present.
            self.assertIn("shhs1/signal_file", df.columns)
            self.assertIn("shhs2/signal_file", df.columns)
            # And both patients are present (patient_id is the shared join key).
            mat = df.compute() if hasattr(df, "compute") else df.collect()
            if hasattr(mat, "to_pandas"):
                mat = mat.to_pandas()
            pids = sorted({str(x) for x in mat["patient_id"].tolist()})
            self.assertEqual(pids, ["100001", "200002"])




class TestLabelCandidates(unittest.TestCase):
    def test_primary_layout_first(self):
        self.assertEqual(
            _label_candidates("shhs1", "200001")[0],
            "annotations-events-profusion/shhs1/shhs1-200001-profusion.xml",
        )
        self.assertEqual(
            _label_candidates("shhs2", "200001")[0],
            "annotations-events-profusion/label/shhs2-200001-profusion.xml",
        )

    def test_fallback_is_the_other_subdir(self):
        self.assertEqual(
            _label_candidates("shhs2", "200001")[1],
            "annotations-events-profusion/shhs1/shhs2-200001-profusion.xml",
        )
        self.assertEqual(
            _label_candidates("shhs1", "200001")[1],
            "annotations-events-profusion/label/shhs1-200001-profusion.xml",
        )

    def test_shhs2_annotation_in_shhs1_subdir_is_indexed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _touch(root / "edfs" / "shhs2" / "shhs2-100001.edf")
            fallback = root / "annotations-events-profusion" / "shhs1" / (
                "shhs2-100001-profusion.xml"
            )
            _touch(fallback)

            ds = SHHSDataset.__new__(SHHSDataset)
            ds.root = str(root)
            ds.prepare_metadata()

            df = pd.read_csv(root / "shhs-shhs2-pyhealth.csv")
            self.assertEqual(len(df), 1)
            self.assertEqual(str(df.loc[0, "patient_id"]), "100001")
            self.assertTrue(str(df.loc[0, "label_file"]).endswith(
                "annotations-events-profusion/shhs1/shhs2-100001-profusion.xml"
            ))


class TestGzipOnlyMetadataExists(unittest.TestCase):
    def _row(self, pid: str, visit: str, root: Path) -> dict:
        return {
            "patient_id": pid,
            "signal_file": str(root / "edfs" / visit / f"{visit}-{pid}.edf"),
            "label_file": str(_label_path(root, visit, pid)),
        }

    def test_gz_only_table_in_root_is_not_shadowed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=0)
            pd.DataFrame([self._row("100001", "shhs1", root)]).to_csv(
                root / "shhs-shhs1-pyhealth.csv.gz", index=False
            )
            self.assertFalse((root / "shhs-shhs1-pyhealth.csv").exists())

            ds = SHHSDataset(root=str(root))
            self.assertEqual(ds.tables, ["shhs1"])
            self.assertTrue((root / "shhs-shhs1-pyhealth.csv.gz").exists())
            self.assertFalse((root / "shhs-shhs1-pyhealth.csv").exists())

            df = ds.load_data()
            mat = df.compute() if hasattr(df, "compute") else df.collect()
            if hasattr(mat, "to_pandas"):
                mat = mat.to_pandas()
            self.assertEqual(
                sorted({str(x) for x in mat["patient_id"].tolist()}), ["100001"]
            )

    def test_gz_only_table_in_cache_is_reused(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=0)
            with mock.patch.dict(os.environ, {"HOME": tmp}):
                cache_dir = metadata_cache_dir(str(root), "shhs")
                cache_dir.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([self._row("100001", "shhs1", root)]).to_csv(
                    cache_dir / "shhs-shhs1-pyhealth.csv.gz", index=False
                )

                ds = SHHSDataset(root=str(root))
                self.assertEqual(str(ds.root), str(cache_dir))
                self.assertFalse((root / "shhs-shhs1-pyhealth.csv").exists())
                self.assertFalse((root / "shhs-shhs1-pyhealth.csv.gz").exists())

    def test_refresh_cache_removes_gz_only_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_shhs_layout(root, n_shhs1=1, n_shhs2=0)
            pd.DataFrame([self._row("100001", "shhs1", root)]).to_csv(
                root / "shhs-shhs1-pyhealth.csv.gz", index=False
            )
            ds = SHHSDataset(root=str(root), refresh_cache=True)
            self.assertEqual(ds.tables, ["shhs1"])
            self.assertFalse((root / "shhs-shhs1-pyhealth.csv.gz").exists())
            self.assertTrue((root / "shhs-shhs1-pyhealth.csv").exists())
            self.assertEqual(
                len(pd.read_csv(root / "shhs-shhs1-pyhealth.csv")), 1
            )


class TestDefaultTaskEndToEnd(unittest.TestCase):
    def test_set_task_path_via_real_patient_from_load_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for visit, pid in (("shhs1", "200001"), ("shhs2", "200002")):
                _write_synthetic_edf(root / "edfs" / visit / f"{visit}-{pid}.edf")
                _write_synthetic_xml(
                    _label_path(root, visit, pid), codes=(0, 3)
                )

            ds = SHHSDataset(root=str(root))
            self.assertEqual(ds.tables, ["shhs1", "shhs2"])

            loaded = ds.load_data()
            mat = loaded.compute() if hasattr(loaded, "compute") else loaded.collect()
            if hasattr(mat, "to_pandas"):
                mat = mat.to_pandas()
            pdf = pl.from_pandas(mat)
            self.assertIn("shhs1/signal_file", pdf.columns)
            self.assertIn("shhs2/signal_file", pdf.columns)

            for pid, visit in (("200001", "shhs1"), ("200002", "shhs2")):
                patient = Patient(
                    patient_id=pid,
                    data_source=pdf.filter(pl.col("patient_id") == pid),
                )
                events = patient.get_events()
                self.assertEqual(len(events), 1)
                self.assertEqual(events[0].event_type, visit)
                self.assertTrue(events[0].signal_file.endswith(f"{visit}-{pid}.edf"))
                self.assertTrue(
                    events[0].label_file.endswith(f"{visit}-{pid}-profusion.xml")
                )

                samples = ds.default_task(patient)
                self.assertEqual(len(samples), 2)
                self.assertEqual([s["label"] for s in samples], [0, 2])
                self.assertEqual([s["epoch_index"] for s in samples], [0, 1])
                self.assertEqual(
                    {s["patient_id"] for s in samples}, {pid}
                )
                self.assertEqual(
                    {s["recording_id"] for s in samples}, {f"{visit}-{pid}"}
                )
                self.assertIn("ecg", samples[0])
                self.assertIn("availability_mask", samples[0])



class TestSetTask(unittest.TestCase):
    def test_set_task_default_task_on_synthetic_root(self):
        # The real set_task() path: event-table construction, task
        # transformation and sample generation, with the default task.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "root"
            cache = Path(tmp) / "cache"
            _write_synthetic_edf(root / "edfs" / "shhs1" / "shhs1-200001.edf")
            _write_synthetic_xml(
                _label_path(root, "shhs1", "200001"), codes=(0, 3)
            )

            ds = SHHSDataset(root=str(root), cache_dir=str(cache))
            samples = ds.set_task(num_workers=1)

            self.assertEqual(len(samples), 2)
            self.assertEqual([s["label"].item() for s in samples], [0, 2])
            self.assertEqual(
                [int(s["epoch_index"]) for s in samples], [0, 1]
            )
            self.assertEqual(
                {s["patient_id"] for s in samples}, {"200001"}
            )
            self.assertEqual(
                {s["recording_id"] for s in samples}, {"shhs1-200001"}
            )
            self.assertEqual(tuple(samples[0]["ecg"].shape), (1024,))
            self.assertEqual(tuple(samples[0]["abd"].shape), (256,))
            self.assertEqual(tuple(samples[0]["thx"].shape), (256,))
            self.assertEqual(
                tuple(samples[0]["availability_mask"].shape), (3,)
            )



class TestDevCap(unittest.TestCase):
    def test_dev_caps_event_table_at_1000_patients(self):
        # dev=True caps the event table (global_event_df, used by set_task)
        # at 1000 patients; the metadata CSV still holds the full set.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "root"
            for i in range(1005):
                pid = str(100001 + i)
                _touch(root / "edfs" / "shhs1" / f"shhs1-{pid}.edf")
                _touch(_label_path(root, "shhs1", pid))

            ds = SHHSDataset(
                root=str(root), cache_dir=str(Path(tmp) / "cache"), dev=True
            )
            self.assertEqual(len(pd.read_csv(root / "shhs-shhs1-pyhealth.csv")), 1005)
            self.assertEqual(len(ds.unique_patient_ids), 1000)

if __name__ == "__main__":
    unittest.main()
