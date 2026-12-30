"""Data-free publication and input-selection checks for the Novartis notebook."""

import ast
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


NOTEBOOK = (
    Path(__file__).resolve().parents[2]
    / "examples/novartis/novartis_pyhealth_exploration.ipynb"
)


class TestNovartisNotebook(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.notebook = json.loads(NOTEBOOK.read_text())
        # Load just the stdlib-only path resolver, without importing PyHealth or
        # running any notebook installation, data loading or model-training code.
        functions = [
            node
            for cell in cls.notebook["cells"]
            if cell["cell_type"] == "code"
            for node in ast.parse("".join(cell["source"])).body
            if isinstance(node, ast.FunctionDef) and node.name == "find_data_dir"
        ]
        if len(functions) != 1:
            raise AssertionError("Expected one notebook data-path resolver")
        namespace = {"Path": Path, "os": os}
        code = compile(ast.Module(body=functions, type_ignores=[]), "notebook", "exec")
        exec(code, namespace)
        cls.find_data_dir = staticmethod(namespace["find_data_dir"])

    def test_notebook_is_safe_to_publish(self):
        self.assertEqual(self.notebook["nbformat"], 4)
        self.assertEqual(
            set(self.notebook["metadata"]), {"kernelspec", "language_info"}
        )
        for cell in self.notebook["cells"]:
            with self.subTest(cell=cell.get("id")):
                self.assertFalse(cell.get("attachments"))
                self.assertEqual(cell["metadata"], {})
                if cell["cell_type"] == "code":
                    self.assertEqual(cell["outputs"], [])
                    self.assertIsNone(cell["execution_count"])
                    compile("".join(cell["source"]), str(NOTEBOOK), "exec")

    def test_explicit_folder_requires_all_input_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.dict(os.environ, {"NOVARTIS_DATA_DIR": directory}):
                # Empty files suffice: this tests selection, without patient data.
                (root / "train.csv").touch()
                with self.assertRaisesRegex(FileNotFoundError, "NOVARTIS_DATA_DIR"):
                    self.find_data_dir()
                (root / "train").mkdir()
                for name in ("VS", "ECOG", "ECG", "QS1", "QS2"):
                    (root / "train" / f"{name}.csv").touch()
                self.assertEqual(self.find_data_dir(), root)

    def test_bad_explicit_folder_does_not_fall_back_to_other_data(self):
        with tempfile.TemporaryDirectory() as directory:
            missing = str(Path(directory) / "missing")
            with patch.dict(os.environ, {"NOVARTIS_DATA_DIR": missing}):
                with self.assertRaisesRegex(FileNotFoundError, "competition rules"):
                    self.find_data_dir()


if __name__ == "__main__":
    unittest.main()
