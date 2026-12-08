"""Tests for RunStore durability, locking, path safety and backward compatibility."""

import json
import os
import tempfile
import unittest

import numpy as np

from pyhealth.autoimprove.utils.store import RunStore


class TestRunStore(unittest.TestCase):
    def test_atomic_json_text_and_cache_invalidation(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            store.save_result("test.json", {"auc": 0.75}, default=float)
            first = store.read_json("test.json")
            first["auc"] = 0.0  # mutating returned copy must not pollute cache
            self.assertEqual(store.read_json("test.json")["auc"], 0.75)

            # write_json invalidates cached _results entry
            store.write_json("test.json", {"auc": 0.9})
            self.assertEqual(store.read_json("test.json")["auc"], 0.9)

            # UTF-8 round-trip
            store.write_text("code/trial_0.py", "# arrow → ≥ ≤ α\nx = 1\n")
            self.assertIn("→ ≥ ≤ α", store.read_text("code/trial_0.py"))

            store.remove("test.json")
            self.assertIsNone(store.read_json("test.json"))
            self.assertFalse(store.exists("test.json"))

    def test_path_traversal_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            with self.assertRaises(ValueError):
                store.path("../escape.json")
            with self.assertRaises(ValueError):
                store.path("/etc/passwd")
            self.assertTrue(os.path.isabs(store.path("meta.json")))

    def test_shared_lessons_creates_parent_dir_and_handles_legacy_list(self):
        with tempfile.TemporaryDirectory() as tmp:
            nested = os.path.join(tmp, "sub", "dir", "lessons.json")
            store = RunStore(os.path.join(tmp, "run"), lessons_path=nested)
            store.save_lessons(["use small lr"], "fp1", "search1")
            self.assertTrue(os.path.exists(nested))
            shared = store.read_shared_lessons()
            self.assertEqual(shared["fp1"]["lessons"], ["use small lr"])

            # Legacy plain-list format is handled safely
            with open(nested, "w", encoding="utf-8") as f:
                json.dump(["old"], f)
            self.assertEqual(store.read_shared_lessons(), {})

    def test_arrays_and_truncated_trials_recovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            store.save_arrays("preds/t0.npz", y=np.array([0, 1]), p=np.array([0.2, 0.8]))
            loaded = store.load_arrays("preds/t0.npz")
            self.assertEqual(loaded["y"].tolist(), [0, 1])

            store.append_trial({"trial_id": 0, "score": 0.5})
            with open(store.path("trials.jsonl"), "a", encoding="utf-8") as f:
                f.write('{"trial_id": 1, "score": ')  # truncated trailing line
            trials = store.read_trials()
            self.assertEqual(len(trials), 1)
            self.assertEqual(trials[0]["trial_id"], 0)

    def test_update_code_handles_missing_detail_file_and_reserved_keys(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            n = store.log_code(
                "code", "def build_and_train(): pass\n",
                status="proposed", number=999, file="evil.json",
            )
            self.assertEqual(n, 0)
            rec = store.generated()[0]
            self.assertEqual(rec["number"], 0)
            self.assertEqual(rec["file"], "0000_code.json")

            # Remove detail file so reload falls back to index row (no "code" key)
            os.remove(store.path("generated/0000_code.json"))
            reloaded = RunStore(tmp)
            reloaded.update_code(0, status="scored", score=0.81, file="hijack.json")
            updated = reloaded.generated()[0]
            self.assertEqual(updated["status"], "scored")
            self.assertEqual(updated["file"], "0000_code.json")

    def test_check_settings_resume_and_space_change(self):
        with tempfile.TemporaryDirectory() as tmp:
            store = RunStore(tmp)
            base = {"metric": "pr_auc", "seed": 0, "space": "A"}
            store.check_settings(base)
            store.check_settings(base)  # identical OK
            store.check_settings({**base, "space": "B"})  # space change allowed
            with self.assertRaisesRegex(ValueError, "seed"):
                store.check_settings({**base, "space": "B", "seed": 1})


if __name__ == "__main__":
    unittest.main()
