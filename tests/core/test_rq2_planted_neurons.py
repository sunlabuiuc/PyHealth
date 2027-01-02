# Author: Zhaojie Chai
# Description: Test multi-seed RQ2 exports, blinded decoding and delayed scoring.

"""End-to-end checks with synthetic records and a local JSON reply fixture."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from examples.interpretability import planted_neurons as demo


class PlantedNeuronsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(demo.torch.set_num_threads, demo.torch.get_num_threads())
        demo.torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        build = demo._build_records
        cls.logs = []
        cls.fits = []
        fit = demo._fit

        class ExportRows:
            def __init__(self, *args):
                self.rows = build(*args)
                self.reads = []
                cls.logs.append((args, self.reads))

            def __getitem__(self, i):
                self.reads.append(i)
                row = self.rows[i]
                if len(self.reads) > 140:
                    # Calibration cannot use labels, signal names or masks.
                    return {"codes": row["codes"], "patient_id": row["patient_id"]}
                return row

        def fitting(rows, vocab, seed):
            model, losses = fit(rows, vocab, seed)
            cls.fits.append((seed, model, losses))
            return model, losses

        with (
            patch.object(demo, "_build_records", ExportRows),
            patch.object(demo, "_fit", fitting),
        ):
            demo.export(cls.root)
        cls.table = json.loads((cls.root / "private_map.json").read_text())
        cls.users = {
            p.stem: p.read_text() for p in (cls.root / "public_inputs").glob("*.json")
        }

    def test_fixed_generation_independent_training_and_split(self):
        self.assertEqual(len(self.logs), 6)
        self.assertEqual(len({id(net) for _, net, _ in self.fits}), 6)
        splits = {}
        for key, log, fit in zip(self.table, self.logs, self.fits, strict=True):
            cfg = self.table[key]
            args, reads = log
            seed, model, losses = fit
            self.assertEqual(args, (cfg["task"], 200, (8, 14), 32, 42))
            self.assertEqual(seed, cfg["seed"])
            self.assertEqual(list(losses), cfg["training_bce"])
            ids = {f"patient_{i:04d}": [i] for i in range(200)}
            parts = demo.PatientSplit((0.7, 0.15, 0.15), seed=seed).split_indices(ids)
            train, cal, test = [list(map(int, part)) for part in parts]
            self.assertEqual(reads, train + cal)
            self.assertFalse(set(reads) & set(test))
            self.assertEqual(len(set(reads)), 170)
            self.assertEqual(splits.setdefault(seed, cfg["split"]), cfg["split"])
            net = demo._restore(json.loads(self.users[key]))
            for a, b in zip(model.parameters(), net.parameters(), strict=True):
                self.assertEqual(a.tolist(), b.tolist())
        self.assertEqual(set(splits), {42, 1337, 2024})
        self.assertEqual(len(set(splits.values())), 3)

    def test_blind_wire_and_actual_decoder_calls(self):
        self.assertEqual(len(self.users), 6)
        self.assertEqual(len(set(map(len, self.users.values()))), 1)
        self.assertEqual((self.root / "system.txt").read_text(), demo.SYSTEM)
        for key, user in self.users.items():
            self.assertEqual(key, hashlib.sha256(user.encode()).hexdigest()[:16])
            d = json.loads(user)
            w = d["weights"]
            self.assertEqual(set(d), {"weights", "mean", "std"})
            self.assertEqual(set(w), {"hidden", "output"})
            self.assertEqual([len(d[k]) for k in ("mean", "std")], [8, 8])
            self.assertEqual([len(r) for r in w["hidden"]], [35] * 8)
            self.assertEqual(len(w["output"]), 9)
            self.assertEqual(demo._wire(d), user)
            self.assertNotIn("patient_", user)
            with patch.object(demo, "decode", wraps=demo.decode) as spy:
                tuple(demo._baselines(user))
            self.assertEqual(spy.call_count, 2)
            first, second = spy.call_args_list
            self.assertEqual(first.args, (demo.SYSTEM, user))
            self.assertEqual(second.args[0], demo.SYSTEM)
            self.assertEqual(json.loads(second.args[1]), {"weights": w})
            self.assertFalse(first.kwargs or second.kwargs)

    def test_freeze_all_before_first_test_read_and_account_failures(self):
        responses = {
            k: {
                "reply": demo.decode(demo.SYSTEM, v),
                "prompt_tokens": 10,
                "completion_tokens": 7,
                "wall_seconds": 1.25,
            }
            for k, v in self.users.items()
        }
        missing, bad = sorted(responses)[:2]
        del responses[missing]
        responses[bad]["reply"] = "bad"
        path = self.root / "replies.json"
        demo.dump(path, {"responses": responses})
        read = demo.Cohort.read
        calls = []

        def guarded(source, part):
            if part == "test":
                self.assertEqual(freeze.call_count, 6)
                self.assertEqual(source.events, ["train", "calibration", "freeze"])
                calls.append(part)
            return read(source, part)

        with (
            patch.object(demo, "_fit", side_effect=AssertionError),
            patch.object(demo, "_external", wraps=demo._external) as freeze,
            patch.object(demo.Cohort, "read", guarded),
        ):
            result = demo.score(self.root, path)
        self.assertEqual(len(calls), 6)
        for run in result["runs"]:
            methods = run["methods"]
            ext = methods["external"]
            if run["id"] in (missing, bad):
                self.assertEqual(ext["failed"], 1)
                self.assertNotIn("simulation_mae", ext)
                self.assertEqual(ext["recovered_per_attempt"], 0)
            else:
                for metric in ("rule_accuracy", "simulation_mae", "recovered"):
                    self.assertEqual(ext[metric], methods["analytic"][metric])
            self.assertNotIn("recovered", methods["mean"])
            self.assertEqual(
                methods["weights_only"]["rule_accuracy"],
                methods["analytic"]["rule_accuracy"],
            )
        groups = [v["methods"]["external"] for v in result["summary"].values()]
        self.assertEqual(sum(g["simulation_mae"]["n"] for g in groups), 4)
        self.assertEqual(sum(g["total_tokens"]["n"] for g in groups), 5)
        self.assertTrue(all(g["total_tokens"]["mean"] == 17 for g in groups))
        self.assertEqual(sum(g["failed"]["n"] for g in groups), 6)

    def test_malformed_and_wrong_arity(self):
        payload = demo.decode(demo.SYSTEM, next(iter(self.users.values())))
        doc = json.loads(payload)
        for kind, ids in (("single", [0]), ("both", [3, 2])):
            doc["rule"] = {"kind": kind, "features": ids}
            p = demo._freeze(json.dumps(doc))
            self.assertEqual(p.features, tuple(sorted(ids)))
            with self.assertRaises(TypeError):
                p.units[0][1] = 2
        for ids in ([0], [1, 1], [True, 2], [1, 34], [0, 1, 2]):
            doc["rule"]["features"] = ids
            self.assertEqual(demo._external(json.dumps(doc)).error, "invalid")
        for raw in (
            payload + payload,
            " " * 4097,
            "run()",
            None,
            payload.replace('"rule":', '"rule": null, "rule":'),
            payload.replace('"rule":', '"tool": 0, "rule":'),
        ):
            self.assertIsNone(demo._external(raw).proposal)

    def test_no_early_test_read_or_manifest_substitution(self):
        cohort = demo.Cohort("single", 42)
        cohort.read("train")
        cohort.read("calibration")
        with self.assertRaises(RuntimeError):
            cohort.read("test")
        with self.assertRaises(RuntimeError):
            cohort._enter("freeze")
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            demo.dump(root / "private_map.json", self.table)
            (root / "system.txt").write_text(demo.SYSTEM + " hidden")
            with self.assertRaisesRegex(ValueError, "system"):
                demo.score(root)

    def test_population_std_and_missing_values(self):
        out = demo._summary([{"x": 0}, {"x": 2}, {"x": None}])
        self.assertEqual(out["x"], {"n": 2, "mean": 1.0, "std": 1.0})
