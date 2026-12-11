"""Unit tests for lazy cache directory creation and PYHEALTH_CACHE_DIR."""

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pyhealth import ensure_cache_dir
from pyhealth.utils import create_directory, download_file, load_pickle, save_pickle


class TestLazyCache(unittest.TestCase):
    def test_import_does_not_create_cache_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = os.path.join(tmp, "should_not_be_created")
            env = {**os.environ, "PYHEALTH_CACHE_DIR": target}
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    (
                        "import pyhealth, pyhealth.datasets.utils, "
                        "pyhealth.medcode.utils; print(pyhealth.BASE_CACHE_PATH)"
                    ),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(result.stdout.strip(), target)
            self.assertFalse(os.path.exists(target))

    def test_empty_env_var_falls_back_to_default_cache_path(self):
        env = {**os.environ, "PYHEALTH_CACHE_DIR": ""}
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                "import pyhealth; print(pyhealth.BASE_CACHE_PATH)",
            ],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        expected = os.path.join(str(Path.home()), ".cache/pyhealth/")
        self.assertEqual(result.stdout.strip(), expected)

    def test_ensure_cache_dir_is_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "a", "b")
            self.assertFalse(os.path.exists(nested))
            self.assertEqual(ensure_cache_dir(nested), nested)
            self.assertTrue(os.path.isdir(nested))
            # Calling again must not raise FileExistsError
            self.assertEqual(ensure_cache_dir(nested), nested)

    def test_utils_create_parent_directories_lazily(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested_dir = os.path.join(tmp, "nested", "dir")
            create_directory(nested_dir)
            create_directory(nested_dir)  # idempotent
            self.assertTrue(os.path.isdir(nested_dir))

            pkl_path = os.path.join(tmp, "pkl_parent", "obj.pkl")
            save_pickle({"k": 42}, pkl_path)
            self.assertEqual(load_pickle(pkl_path), {"k": 42})

            src_file = Path(tmp) / "source.txt"
            src_file.write_text("hello", encoding="utf-8")
            dst_path = os.path.join(tmp, "dl_parent", "dest.txt")
            download_file(src_file.as_uri(), dst_path)
            self.assertEqual(Path(dst_path).read_text(encoding="utf-8"), "hello")


if __name__ == "__main__":
    unittest.main()
