"""pyhealth.autoimprove analysis turns: columns, small-cell suppression, findings."""

import json
import os
import random
import tempfile
import unittest

import numpy as np

from pyhealth.autoimprove import (
    AnalysisSpec,
    AutoImprover,
    Param,
    PipelineConfig,
    RunConfig,
    SearchSpace,
    sample_columns,
)
from pyhealth.autoimprove.search.analysis import Out, format_results, run_analysis_job
from pyhealth.autoimprove.search.prompts import build_analysis_prompt
from pyhealth.autoimprove.search.proposers import Proposer
from pyhealth.autoimprove.utils.sandbox import ContractError
from pyhealth.datasets import create_sample_dataset

SPACE = SearchSpace(
    train_params={
        "epochs": Param("int", 1, 2, default=1),
        "lr": Param("float", 1e-4, 1e-1, log=True, default=1e-2),
        "batch_size": Param("choice", choices=(16, 32), default=16),
    }
)
SPACE.models = {k: SPACE.models[k] for k in ("LogisticRegression",)}

BY_LENGTH = """\
import numpy as np


def analyze(data, out):
    band = np.where(data.n_conditions > 2, "long", "short")
    out.table("label by record length", by={"band": band},
              values={"label": data.label}, stats=("rate",))
    out.value("training positives", data.label, stat="sum")
    return data.patient  # ignored: only `out` leaves the process
"""


def _samples(n, seed, offset=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        codes = rng.sample([f"c{j}" for j in range(8)], rng.choice([2, 3, 3, 4]))
        out.append({
            "patient_id": f"p{offset + i}",
            "visit_id": f"v{offset + i}",
            "conditions": codes,
            "age": [float(30 + i % 50)],
            "vitals": [float(i % 7), float(i % 3)],
            "label": int("c1" in codes),
        })
    return out


def _datasets():
    schema = (
        {"conditions": "sequence", "age": "tensor", "vitals": "tensor"},
        {"label": "binary"},
    )
    train = create_sample_dataset(_samples(80, 0), *schema)
    kwargs = {
        "input_processors": train.input_processors,
        "output_processors": train.output_processors,
    }
    val = create_sample_dataset(_samples(40, 1, 1000), *schema, **kwargs)
    return train, val


class TestOut(unittest.TestCase):
    def test_small_groups_are_withheld_with_their_complement_and_redacted_labels(self):
        patients = np.array(
            [f"a{i}" for i in range(20)]
            + [f"b{i}" for i in range(15)]
            + [f"c{i}" for i in range(5)]
        )
        group = np.array(["a"] * 20 + ["b"] * 15 + ["c"] * 5)
        out = Out(patients)
        out.table("t", by={"g": group}, values={"x": np.arange(40.0)}, stats=("mean",))
        rows = out.results[0]["rows"]
        visible = [r for r in rows if not r.get("withheld")]
        withheld = [r for r in rows if r.get("withheld")]
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0]["g"], "a")
        self.assertEqual(visible[0]["patients"], 20)
        self.assertAlmostEqual(visible[0]["x_mean"], 9.5)
        # c has 5 patients; b is withheld too, and group labels are redacted
        self.assertEqual(len(withheld), 2)
        for row in withheld:
            self.assertEqual(row["g"], "(withheld)")
            self.assertIsNone(row["patients"])
            self.assertIsNone(row["x_mean"])

    def test_groups_count_distinct_patients(self):
        patients = np.array(["p1", "p2", "p3"] * 10 + [f"q{i}" for i in range(12)])
        group = np.array(["few"] * 30 + ["many"] * 12)
        out = Out(patients)
        out.table("t", by={"g": group})
        rows = out.results[0]["rows"]
        self.assertTrue(all(r.get("withheld") for r in rows))

    def test_sparse_nan_column_withholds_single_patient_value(self):
        patients = np.array([f"p{i}" for i in range(20)])
        out = Out(patients)
        sparse = np.array([np.nan] * 19 + [999.0])
        out.table("sparse_lab", by={"g": np.array(["A"] * 20)}, values={"lab": sparse})
        row = out.results[0]["rows"][0]
        self.assertEqual(row["patients"], 20)
        self.assertIsNone(row["lab_mean"])  # only 1 finite patient: withheld!

    def test_nan_and_mixed_types_in_by_and_2d_rejection(self):
        patients = np.array([f"p{i}" for i in range(30)])
        out = Out(patients)
        # 20 NaNs collapse into one "missing" group rather than 20 groups
        grp = np.array([np.nan] * 15 + [1.0] * 15)
        out.table("nan_by", by={"g": grp}, values={"x": np.arange(30.0)})
        self.assertEqual(len(out.results[0]["rows"]), 2)
        # 2D value array rejected
        with self.assertRaisesRegex(ContractError, "1D"):
            out.table("bad2d", by={"g": np.zeros(30)}, values={"x": np.ones((30, 2))})

    def test_limits_value_and_immutability(self):
        patients = np.array([f"p{i}" for i in range(60)])
        out = Out(patients)
        self.assertFalse(hasattr(out, "note"))
        with self.assertRaises(AttributeError):
            out.min_count = 0  # read-only property
        with self.assertRaisesRegex(ContractError, "disallowed stats"):
            out.table(
                "t", by={"g": np.zeros(60)}, values={"x": np.ones(60)}, stats=("max",)
            )
        with self.assertRaisesRegex(ContractError, "at most 40"):
            out.table("t", by={"g": np.arange(60)})
        with self.assertRaisesRegex(ContractError, "1D"):
            out.table("t", by={"g": np.zeros(5)})

        # Small mask in out.value() is withheld automatically by the harness
        mask_small = np.array([True] * 5 + [False] * 55)
        out.value("small", np.arange(60.0), stat="mean", mask=mask_small)
        self.assertTrue(out.results[-1]["withheld"])
        self.assertIsNone(out.results[-1]["value"])

        # Valid mask reports computed stat and distinct patient count
        out.value("all", np.ones(60), stat="mean")
        self.assertFalse(out.results[-1]["withheld"])
        self.assertEqual(out.results[-1]["patients"], 60)
        self.assertAlmostEqual(out.results[-1]["value"], 1.0)

        # Truncation when exceeding MAX_OUTPUT
        for i in range(100):
            out.value(f"v{i}", np.ones(60), stat="mean")
        self.assertTrue(out.serialized()["truncated"])


class TestColumnsAndJobs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val = _datasets()

    def test_sample_columns(self):
        cols = sample_columns(self.train)
        self.assertEqual(
            sorted(cols),
            ["age", "label", "n_conditions", "patient", "vitals_0", "vitals_1"],
        )
        self.assertEqual(cols["age"][:2].tolist(), [30.0, 31.0])
        self.assertTrue(set(cols["n_conditions"].tolist()) <= {2.0, 3.0, 4.0})
        self.assertNotIn("p0", cols["patient"].tolist())  # salted HMAC hash

    def test_analysis_runs_in_its_own_process(self):
        spec = AnalysisSpec.from_dict({"name": "length", "question": "q"}, BY_LENGTH)
        results = run_analysis_job(spec, sample_columns(self.train), timeout=120)
        kinds = [r["type"] for r in results["results"]]
        self.assertEqual(kinds, ["table", "value"])
        text = format_results(results)
        self.assertIn("table label by record length by band", text)
        self.assertNotIn("p0", json.dumps(results))
        with self.assertRaisesRegex(ValueError, "import of os"):
            AnalysisSpec.from_dict(
                {"name": "x"}, "import os\ndef analyze(data, out):\n    pass\n"
            )


class AnalysisProposer(Proposer):
    def __init__(self, analyses):
        self.analyses = list(analyses)
        self.contexts = []

    def propose(self, context):
        raise ValueError("no model turns here")

    def propose_analysis(self, context):
        self.contexts.append(context)
        return self.analyses.pop(0)


class TestAnalysisTurns(unittest.TestCase):
    def test_findings_reach_later_prompts_and_reload_on_resume(self):
        train, val = _datasets()
        failing = AnalysisSpec(
            "broken",
            "def analyze(data, out):\n    out.table('t', by={'g': data.nope})\n",
        )
        spec = AnalysisSpec.from_dict(
            {"name": "length", "question": "Is the label rarer in long records?"},
            BY_LENGTH,
        )
        proposer = AnalysisProposer([failing, spec])
        with tempfile.TemporaryDirectory() as tmp:
            cfg = RunConfig(
                search={"proposals_per_round": 1},
                budget={"rounds": 1},
                evaluation={"cv_folds": 2, "check": False},
                analysis={"enabled": True},
                output={"run_dir": tmp},
                baseline=PipelineConfig("LogisticRegression", {"embedding_dim": 16}),
            )
            improver = AutoImprover(train, val, cfg, proposer=proposer, space=SPACE)
            improver.run()
            self.assertIn(
                "your last analysis failed: ContractError: unknown column",
                proposer.contexts[1].feedback,
            )
            self.assertEqual(len(improver.findings), 1)
            self.assertIn("Is the label rarer in long records?", improver.findings[0])
            prompt = build_analysis_prompt(proposer.contexts[0])
            self.assertIn("oof_prob", prompt)
            self.assertIn("fold", prompt)
            from pyhealth.autoimprove.search import turns

            context = turns.build_context(improver.state, "agent0", "explore", "")
            self.assertEqual(list(context.findings), improver.findings)
            with open(os.path.join(tmp, "findings.json"), encoding="utf-8") as f:
                self.assertEqual(json.load(f), improver.findings)
            self.assertTrue(
                os.path.exists(os.path.join(tmp, "analysis", "0_length.json"))
            )
            self.assertTrue(
                os.path.exists(os.path.join(tmp, "analysis", "0_broken.py"))
            )
            logged = improver.generated_code("analysis")
            self.assertEqual(
                [(r["name"], r["status"]) for r in logged],
                [("broken", "failed"), ("length", "ok")],
            )
            self.assertEqual(logged[1]["tables"], ["label by record length"])
            self.assertEqual(logged[1]["findings"], improver.findings)
            report = improver.report()
            self.assertIn(
                "Findings from data analysis", [s.title for s in report.sections]
            )
            # Resuming reloads state.analyses so numbering does not reset to 0
            resumed = AutoImprover(
                train, val, cfg, proposer=AnalysisProposer([]), space=SPACE
            )
            resumed.state._load()
            self.assertEqual(len(resumed.state.analyses), 1)

    def test_table_same_name_in_by_and_values_and_memory_headroom(self):
        from pyhealth.autoimprove.search.analysis import Out, run_analysis_job
        from pyhealth.autoimprove.utils.sandbox import ContractError

        n = 40
        patients = [f"p{i}" for i in range(n)]
        binned = np.where(np.arange(n) < 20, "low", "high")
        raw = np.arange(n, dtype=float)
        out = Out(patients)
        # Same key in by= and values= must not overwrite by['age'] with values['age']
        out.table("age", by={"age": binned}, values={"age": raw}, stats=("mean",))
        rows = out.results[0]["rows"]
        self.assertEqual(len(rows), 2)
        self.assertEqual({r["age"] for r in rows}, {"low", "high"})
        self.assertIn("age_mean", rows[0])

        # Reserved grouping column names are rejected
        with self.assertRaisesRegex(ContractError, "reserved"):
            out.table("bad", by={"patients": binned})
        with self.assertRaisesRegex(ContractError, "reserved"):
            out.table("bad2", by={"withheld": binned})

        # Preloaded torch VmSize must not cause legitimate numpy allocations to OOM
        spec = AnalysisSpec(
            "alloc",
            "import numpy as np\n"
            "def analyze(data, out):\n"
            "    buf = np.zeros(5_000_000, dtype=np.float32)\n"
            "    out.value('sum', np.full(len(data.label), float(buf.sum())))\n",
        )
        cols = {
            "label": np.array([i % 2 for i in range(n)], dtype=float),
            "patient": np.array(patients),
        }
        res = run_analysis_job(spec, cols)
        self.assertEqual(res["results"][0]["value"], 0.0)


if __name__ == "__main__":
    unittest.main()
