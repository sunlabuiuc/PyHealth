"""Tests for how :class:`~pyhealth.datasets.MIMIC4CXRDataset` writes its index.

Several processes may load one MIMIC-CXR folder at once, so the index must never
be visible half-written. The metadata here is synthetic: invented IDs, no images.
"""

import os
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from pyhealth.datasets import MIMIC4CXRDataset

SOURCE = "mimic-cxr-2.0.0-metadata.csv.gz"
INDEX = "mimic-cxr-2.0.0-metadata-pyhealth.csv"


class TestMIMIC4CXRMetadataIndex(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.index = self.root / INDEX
        self._write_source(["a1"])

    def _write_source(self, dicom_ids):
        pd.DataFrame(
            {
                "dicom_id": dicom_ids,
                "subject_id": "10000001",
                "study_id": "50000001",
                "StudyDate": "21800101",
                "StudyTime": "123.002",
            }
        ).to_csv(self.root / SOURCE, index=False)

    def _prepare(self):
        # prepare_metadata alone: building the whole dataset is tested elsewhere
        dataset = MIMIC4CXRDataset.__new__(MIMIC4CXRDataset)
        dataset.prepare_metadata(str(self.root))

    def _dicom_ids(self):
        return pd.read_csv(self.index)["dicom_id"].tolist()

    def _leftovers(self):
        return sorted(set(os.listdir(self.root)) - {SOURCE, INDEX})

    def test_writes_the_index(self):
        self._prepare()
        row = pd.read_csv(self.index, dtype=str).iloc[0]
        self.assertEqual(row["StudyTime"], "000123")
        self.assertEqual(
            row["image_path"],
            os.path.join(
                str(self.root), "files", "p10", "p10000001", "s50000001", "a1.jpg"
            ),
        )
        self.assertEqual(self._leftovers(), [])

    def test_an_up_to_date_index_is_not_rewritten(self):
        self._prepare()
        os.utime(self.index, (1, 1))
        with patch("os.replace") as replace:
            self._prepare()
        replace.assert_not_called()
        self.assertEqual(self.index.stat().st_mtime, 1)

    def test_an_index_written_by_to_csv_counts_as_up_to_date(self):
        # earlier releases wrote the file with DataFrame.to_csv(path)
        self._prepare()
        pd.read_csv(self.index, dtype=str).to_csv(self.index, index=False)
        os.utime(self.index, (1, 1))
        self._prepare()
        self.assertEqual(self.index.stat().st_mtime, 1)

    def test_a_truncated_index_is_repaired(self):
        self._prepare()
        complete = self.index.read_bytes()
        self.index.write_bytes(complete[: len(complete) // 2])
        self._prepare()
        self.assertEqual(self.index.read_bytes(), complete)

    def test_a_changed_index_is_moved_into_place_whole(self):
        self._prepare()
        old = self.index.read_bytes()
        self._write_source(["a1", "a2"])
        real_replace = os.replace
        seen = []

        def replace(src, dst):
            # what another process would read just before and after the move
            seen.append((Path(src).parent, Path(dst).read_bytes()))
            seen.append(pd.read_csv(src)["dicom_id"].tolist())
            real_replace(src, dst)

        with patch("os.replace", replace):
            self._prepare()

        self.assertEqual(seen, [(self.root, old), ["a1", "a2"]])
        self.assertEqual(self._dicom_ids(), ["a1", "a2"])
        self.assertEqual(self._leftovers(), [])

    def test_a_failed_write_keeps_the_old_index(self):
        self._prepare()
        old = self.index.read_bytes()
        self._write_source(["a1", "a2"])
        failing = patch("os.replace", side_effect=OSError("disk full"))
        with failing, self.assertRaises(OSError):
            self._prepare()
        self.assertEqual(self.index.read_bytes(), old)
        self.assertEqual(self._leftovers(), [])

    def test_a_busy_index_is_retried(self):
        # Windows raises PermissionError while another process has the file open
        self._prepare()
        self._write_source(["a1", "a2"])
        real_replace = os.replace
        calls = []

        def busy_twice(src, dst):
            calls.append(src)
            if len(calls) < 3:
                raise PermissionError("file in use")
            real_replace(src, dst)

        with patch("os.replace", busy_twice), patch("time.sleep"):
            self._prepare()
        self.assertEqual(len(calls), 3)
        self.assertEqual(self._dicom_ids(), ["a1", "a2"])
        self.assertEqual(self._leftovers(), [])

    def test_an_index_that_stays_busy_is_left_in_place(self):
        self._prepare()
        old = self.index.read_bytes()
        self._write_source(["a1", "a2"])
        busy = patch("os.replace", side_effect=PermissionError("file in use"))
        raises = self.assertRaises(PermissionError)
        with busy as replace, patch("time.sleep"), raises:
            self._prepare()
        self.assertEqual(replace.call_count, 10)
        self.assertEqual(self.index.read_bytes(), old)
        self.assertEqual(self._leftovers(), [])

    def test_another_writer_finishing_first_is_enough(self):
        self._prepare()
        self._write_source(["a1", "a2"])

        def beaten_to_it(src, dst):
            Path(dst).write_bytes(Path(src).read_bytes())
            raise PermissionError("file in use")

        with patch("os.replace", beaten_to_it), patch("time.sleep") as sleep:
            self._prepare()
        sleep.assert_not_called()
        self.assertEqual(self._dicom_ids(), ["a1", "a2"])
        self.assertEqual(self._leftovers(), [])

    @unittest.skipIf(os.name == "nt", "creating symlinks needs extra rights")
    def test_a_changed_symlinked_index_replaces_the_link(self):
        self._prepare()
        elsewhere = tempfile.TemporaryDirectory()
        self.addCleanup(elsewhere.cleanup)
        target = Path(elsewhere.name) / INDEX
        target.write_bytes(self.index.read_bytes())
        self.index.unlink()
        self.index.symlink_to(target)
        old = target.read_bytes()

        self._prepare()
        self.assertTrue(self.index.is_symlink())  # nothing to change yet

        self._write_source(["a1", "a2"])
        self._prepare()
        self.assertFalse(self.index.is_symlink())
        self.assertEqual(self._dicom_ids(), ["a1", "a2"])
        self.assertEqual(target.read_bytes(), old)

    @unittest.skipIf(os.name == "nt", "Windows has no group permission bits")
    def test_a_replaced_index_keeps_its_permissions(self):
        self._prepare()
        os.chmod(self.index, 0o664)
        self._write_source(["a1", "a2"])
        self._prepare()
        self.assertEqual(stat.S_IMODE(self.index.stat().st_mode), 0o664)


if __name__ == "__main__":
    unittest.main()
