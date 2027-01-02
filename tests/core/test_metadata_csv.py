"""Shared metadata-CSV and subject-id helpers."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pyhealth.datasets.metadata_csv import (
    metadata_cache_dir,
    metadata_csv_exists,
    resolve_metadata_root,
    write_metadata_csv,
)
from pyhealth.tasks.subject_ids import normalize_prefixed_subject


class TestMetadataCsv(unittest.TestCase):
    def test_cache_dir_is_keyed_by_dataset_and_root(self):
        with tempfile.TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            with patch("pathlib.Path.home", return_value=home):
                self.assertNotEqual(
                    metadata_cache_dir(a, "demo"), metadata_cache_dir(b, "demo")
                )
                self.assertNotEqual(
                    metadata_cache_dir(a, "demo"), metadata_cache_dir(a, "other")
                )
                self.assertEqual(metadata_cache_dir(a, "demo").parent.name, "demo")

    def test_write_prefers_root_and_exists_sees_it(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            df = pd.DataFrame({"patient_id": ["a"]})
            with patch("pathlib.Path.home", return_value=root / "home"):
                self.assertFalse(metadata_csv_exists(root, "demo", "demo.csv"))
                path = write_metadata_csv(df, root, "demo", "demo.csv")
                self.assertEqual(path, root / "demo.csv")
                self.assertTrue(metadata_csv_exists(root, "demo", "demo.csv"))
                self.assertEqual(
                    resolve_metadata_root(root, "demo", "demo.csv"), str(root)
                )

    def test_write_falls_back_to_cache_when_root_is_not_writable(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "raw"
            root.mkdir()
            home = Path(tmp) / "home"
            df = pd.DataFrame({"patient_id": ["a"]})
            real_to_csv = pd.DataFrame.to_csv

            def fail_in_root(self_df, target, *args, **kwargs):
                if Path(target).parent == root:
                    raise PermissionError("read-only")
                return real_to_csv(self_df, target, *args, **kwargs)

            with (
                patch("pathlib.Path.home", return_value=home),
                patch.object(pd.DataFrame, "to_csv", fail_in_root),
            ):
                path = write_metadata_csv(df, root, "demo", "demo.csv")
                self.assertEqual(path.parent, metadata_cache_dir(root, "demo"))
                self.assertTrue(path.is_file())
                self.assertFalse((root / "demo.csv").exists())
                # BaseDataset must now read from the cache directory.
                self.assertEqual(
                    resolve_metadata_root(root, "demo", "demo.csv"),
                    str(metadata_cache_dir(root, "demo")),
                )


class TestAtomicMetadataWrite(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name) / "raw"
        self.root.mkdir()
        home = patch("pathlib.Path.home", return_value=Path(tmp.name) / "home")
        home.start()
        self.addCleanup(home.stop)
        self.csv = self.root / "demo.csv"
        self.old = pd.DataFrame({"patient_id": ["a"]})
        self.new = pd.DataFrame({"patient_id": ["b", "c"]})

    def write(self, df, name="demo.csv"):
        return write_metadata_csv(df, self.root, "demo", name)

    def names_in_root(self):
        return sorted(p.name for p in self.root.iterdir())

    def test_reader_sees_the_old_file_until_the_new_one_is_complete(self):
        self.write(self.old)
        real_replace = os.replace
        seen = []

        def replace(source, target):
            seen.append((pd.read_csv(target), pd.read_csv(source, compression=None)))
            real_replace(source, target)

        with patch("os.replace", replace):
            self.write(self.new)

        [(before, incoming)] = seen
        pd.testing.assert_frame_equal(before, self.old)
        pd.testing.assert_frame_equal(incoming, self.new)
        pd.testing.assert_frame_equal(pd.read_csv(self.csv), self.new)
        self.assertEqual(self.names_in_root(), ["demo.csv"])

    def test_failed_write_keeps_the_old_file_and_uses_the_cache(self):
        self.write(self.old)
        real_to_csv = pd.DataFrame.to_csv

        def disk_full(df, target, *args, **kwargs):
            if Path(target).parent == self.root:
                Path(target).write_text("patient_")
                raise OSError("no space left on device")
            return real_to_csv(df, target, *args, **kwargs)

        with patch.object(pd.DataFrame, "to_csv", disk_full):
            path = self.write(self.new)

        self.assertEqual(path, metadata_cache_dir(self.root, "demo") / "demo.csv")
        pd.testing.assert_frame_equal(pd.read_csv(path), self.new)
        pd.testing.assert_frame_equal(pd.read_csv(self.csv), self.old)
        self.assertEqual(self.names_in_root(), ["demo.csv"])

    def test_unchanged_rows_are_still_rewritten(self):
        # WESAD depends on this: its cache key follows the CSV, not the archive.
        self.write(self.old)
        os.utime(self.csv, ns=(0, 0))

        self.write(self.old)

        self.assertGreater(self.csv.stat().st_mtime_ns, 0)

    def test_gzip_name_is_still_compressed(self):
        path = self.write(self.new, name="demo.csv.gz")

        self.assertEqual(path.read_bytes()[:2], b"\x1f\x8b")
        pd.testing.assert_frame_equal(pd.read_csv(path), self.new)
        self.assertEqual(self.names_in_root(), ["demo.csv.gz"])

    def test_busy_file_is_retried(self):
        self.write(self.old)
        real_replace = os.replace
        calls = []

        def busy_twice(source, target):
            calls.append(target)
            if len(calls) < 3:
                raise PermissionError("in use")
            real_replace(source, target)

        with patch("os.replace", busy_twice), patch("time.sleep"):
            path = self.write(self.new)

        self.assertEqual(path, self.csv)
        pd.testing.assert_frame_equal(pd.read_csv(self.csv), self.new)

    def test_file_that_stays_busy_falls_back_to_the_cache(self):
        self.write(self.old)
        real_replace = os.replace

        def busy_in_root(source, target):
            if Path(target).parent == self.root:
                raise PermissionError("in use")
            real_replace(source, target)

        with patch("os.replace", busy_in_root), patch("time.sleep"):
            path = self.write(self.new)

        self.assertEqual(path.parent, metadata_cache_dir(self.root, "demo"))
        pd.testing.assert_frame_equal(pd.read_csv(self.csv), self.old)
        self.assertEqual(self.names_in_root(), ["demo.csv"])

    @unittest.skipIf(os.name == "nt", "creating symlinks needs extra rights")
    def test_symlinked_file_is_replaced_and_its_target_kept(self):
        target = self.root.parent / "elsewhere.csv"
        self.old.to_csv(target, index=False)
        self.csv.symlink_to(target)

        path = self.write(self.new)

        self.assertEqual(path, self.csv)
        self.assertFalse(self.csv.is_symlink())
        pd.testing.assert_frame_equal(pd.read_csv(self.csv), self.new)
        pd.testing.assert_frame_equal(pd.read_csv(target), self.old)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_permissions_are_kept(self):
        self.write(self.old)
        self.csv.chmod(0o640)

        self.write(self.new)

        self.assertEqual(self.csv.stat().st_mode & 0o777, 0o640)


class TestNormalizePrefixedSubject(unittest.TestCase):
    def test_separator_and_width(self):
        for raw in ("7", "sub7", "SUB-7", "sub-007"):
            self.assertEqual(normalize_prefixed_subject(raw, "sub", 3, "-"), "sub-007")

    def test_no_separator(self):
        for raw in ("2", "CHB2", "chb02"):
            self.assertEqual(normalize_prefixed_subject(raw, "chb", 2), "chb02")

    def test_non_numeric_ids_pass_through_lowercased(self):
        self.assertEqual(
            normalize_prefixed_subject("Cohort-A", "sub", 3, "-"), "cohort-a"
        )
        self.assertEqual(normalize_prefixed_subject("chb-1", "chb", 2), "chb-1")


if __name__ == "__main__":
    unittest.main()
