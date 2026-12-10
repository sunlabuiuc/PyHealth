"""Tests for tools/validate_upload.py: which version steps may be uploaded."""

import importlib.util
import unittest
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "validate_upload.py"
_spec = importlib.util.spec_from_file_location("validate_upload", _PATH)
validate_upload = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(validate_upload)


class TestIsNextVersion(unittest.TestCase):
    def test_next_versions_are_accepted(self):
        for current, proposed in [
            ("2.1.0", "2.1.1"),  # patch
            ("2.1.0", "2.2.0"),  # minor
            ("2.1.3", "2.2.0"),
            ("2.1.0", "3.0.0"),  # major
            ("2.0a7", "2.0a8"),  # alpha
            ("2.0a7", "2.0.0"),  # alpha to release
        ]:
            with self.subTest(current=current, proposed=proposed):
                self.assertTrue(validate_upload.is_next_version(current, proposed))

    def test_other_versions_are_rejected(self):
        for current, proposed in [
            ("2.1.0", "2.1.0"),  # same
            ("2.1.0", "2.0.9"),  # older
            ("2.1.0", "2.1.2"),  # skips a patch
            ("2.1.0", "2.3.0"),  # skips a minor
            ("2.1.0", "2.2.1"),
            ("2.1.0", "3.1.0"),
            ("2.1.0", "4.0.0"),  # skips a major
        ]:
            with self.subTest(current=current, proposed=proposed):
                self.assertFalse(validate_upload.is_next_version(current, proposed))


if __name__ == "__main__":
    unittest.main()
