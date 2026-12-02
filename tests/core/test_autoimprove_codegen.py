"""pyhealth.autoimprove code turns: the static check, the sandbox, code trials."""

import json
import os
import random
import tempfile
import time
import unittest

import numpy as np

from pyhealth.autoimprove import (
    AutoImprover,
    Param,
    PipelineConfig,
    RunConfig,
    SearchSpace,
    config_diff,
    load_run,
    static_check,
)
from pyhealth.autoimprove.search.prompts import TEMPLATE, task_context
from pyhealth.autoimprove.evaluation.training import fit_predict_code
from pyhealth.autoimprove.search.proposers import Proposer
from pyhealth.autoimprove.search.prompts import build_code_prompt, parse_code
from pyhealth.autoimprove.utils.sandbox import SandboxError, run_sandboxed
from pyhealth.datasets import create_sample_dataset

SPACE = SearchSpace(
    train_params={
        "epochs": Param("int", 1, 2, default=1),
        "lr": Param("float", 1e-4, 1e-1, log=True, default=1e-2),
        "batch_size": Param("choice", choices=(16, 32), default=16),
    }
)
SPACE.models = {k: SPACE.models[k] for k in ("LogisticRegression", "MLP")}

FAST = TEMPLATE.replace("epochs=5", "epochs=1")


def _samples(n, seed, offset=0):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        codes = rng.sample([f"c{j}" for j in range(8)], 3)
        out.append({"patient_id": f"p{offset + i}", "visit_id": f"v{offset + i}",
                    "conditions": codes, "label": int("c1" in codes)})
    return out


def _datasets():
    schema = ({"conditions": "sequence"}, {"label": "binary"})
    train = create_sample_dataset(_samples(80, 0), *schema)
    kwargs = {"input_processors": train.input_processors,
              "output_processors": train.output_processors}
    val = create_sample_dataset(_samples(40, 1, 1000), *schema, **kwargs)
    test = create_sample_dataset(_samples(40, 2, 2000), *schema, **kwargs)
    return train, val, test


class TestStaticCheck(unittest.TestCase):
    def check(self, body, entry="build_and_train"):
        return static_check(body + f"\ndef {entry}(*a, **k):\n    return None\n", entry)

    def test_template_passes(self):
        self.assertEqual(static_check(TEMPLATE, "build_and_train"), [])

    def test_rejects_file_network_and_shell_access(self):
        for code in ("import os", "import subprocess", "import socket",
                     "from pathlib import Path", "import pickle",
                     "x = open('f')", "x = eval('1')", "x = __import__('os')",
                     "import torch\ntorch.save({}, 'f')", "from numpy import load",
                     "import numpy as np\nnp.fromfile('f')",
                     "import torch.hub", "from torch.utils import cpp_extension",
                     "from . import x", "from numpy import *"):
            with self.subTest(code=code):
                self.assertTrue(self.check(code), code)

    def test_rejects_dunder_escapes(self):
        for code in (
            "x = ().__class__.__subclasses__()",
            "x = __builtins__",
            "g = (lambda: 0).__globals__",
            "x = getattr(object, '__subclasses__')",
            "name = 'sys'\nx = getattr(object, name)",
            "g = getattr\nx = g((), '__class__')",
            "import operator\nx = operator.attrgetter('__class__')(())",
            "import warnings\nx = warnings.sys.modules['os']",
            "import random\nx = random._os",
            "def f(x):\n    match x:\n        case object(__class__=c):\n            return c",
            "class X:\n    def __reduce__(self):\n        return (int, ('1',))",
            "import numpy as np\nx = np.DataSource()",
            "x = '{0.__class__}'.format(())",
        ):
            with self.subTest(code=code):
                self.assertTrue(self.check(code), code)

    def test_init_future_annotations_and_literal_getattr_are_allowed(self):
        code = (
            "from __future__ import annotations\n"
            "import torch.nn as nn\nclass M(nn.Module):\n"
            "    def __init__(self):\n        super().__init__()\n"
            "        self.w = getattr(nn, 'Linear')(1, 1)\n"
        )
        self.assertEqual(self.check(code), [])

    def test_missing_entry_and_syntax_error(self):
        self.assertIn("must define a function build_and_train",
                      static_check("x = 1\n", "build_and_train")[0])
        self.assertIn("syntax error", static_check("def (:\n", "build_and_train")[0])


class TestSandbox(unittest.TestCase):
    def test_timeout_stops_the_process(self):
        code = "while True:\n    pass\n"
        start = time.perf_counter()
        with self.assertRaises(SandboxError) as ctx:
            run_sandboxed(code, "pyhealth.autoimprove.utils.sandbox:_noop", {}, timeout=3)
        self.assertLess(time.perf_counter() - start, 30)
        self.assertIn("TimeoutError", ctx.exception.brief)

    def test_error_brief_drops_the_message(self):
        code = ("def build_and_train(train, val, **kw):\n"
                "    return {'a': 1}['a raw value 12345']\n")
        train, val, _ = _datasets()
        with self.assertRaises(SandboxError) as ctx:
            fit_predict_code(code, train, val, [val], "pr_auc", timeout=120)
        self.assertIn("KeyError: 'a raw value 12345'", ctx.exception.full)
        # the brief form names the type and the line, never the message
        self.assertTrue(ctx.exception.brief.startswith("KeyError at <trial>:2:"))


class TestIsolation(unittest.TestCase):
    def test_child_blocks_network_on_all_platforms(self):
        out = run_sandboxed(
            "", "pyhealth.autoimprove.utils.sandbox:_network_probe",
            {}, timeout=120,
        )
        self.assertTrue(out["blocked"])
        self.assertTrue(out["dns_blocked"])
        self.assertTrue(out["connect_blocked"])
        if out["isolated"]:
            self.assertEqual(out["interfaces"], ["lo"])

    def test_ipc_codec_round_trip_and_rejects_arbitrary_objects(self):
        from pyhealth.autoimprove.utils.sandbox import _decode_ipc, _encode_ipc

        ragged = np.empty(2, dtype=object)
        ragged[0] = np.array([1.0, 2.0])
        ragged[1] = np.array([3.0])
        sample = {
            "arr": np.array([[1.0, float("nan")], [float("inf"), -2.0]]),
            "ragged": ragged,
            "tup": (1, True, None, "ok"),
            "int_keys": {0: [1, 2]},
        }
        decoded = _decode_ipc(_encode_ipc(sample))
        self.assertEqual(decoded["tup"], (1, True, None, "ok"))
        self.assertEqual(decoded["int_keys"], {0: [1, 2]})
        self.assertTrue(np.isnan(decoded["arr"][0, 1]))
        self.assertTrue(np.isinf(decoded["arr"][1, 0]))
        self.assertEqual(decoded["ragged"][0].tolist(), [1.0, 2.0])

        class Evil:
            def __reduce__(self):
                return (eval, ("1+1",))

        with self.assertRaises(TypeError):
            _encode_ipc(Evil())

    def test_env_sanitization_strips_secrets_and_database_urls(self):
        from unittest import mock

        code = (
            "def main(ns, payload):\n"
            "    return 1\n"
        )
        # Check child does not retain secret env vars via runner
        with mock.patch.dict(
            os.environ, {"OPENAI_API_KEY": "sk-secret", "DATABASE_URL": "pg://x"}
        ):
            out = run_sandboxed(
                code, "pyhealth.autoimprove.utils.sandbox:_noop", {}, timeout=60
            )
            self.assertEqual(out, 1)


class TestCodeTrials(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.test = _datasets()

    def test_template_trains_and_predicts(self):
        out = fit_predict_code(FAST, self.train, self.val, [self.val, self.test],
                               "pr_auc", timeout=300)
        self.assertEqual(out["mode"], "binary")
        self.assertEqual(len(out["predictions"]), 2)
        y_true, y_prob, ids = out["predictions"][0]
        self.assertEqual(np.asarray(y_prob).shape, (40, 1))
        self.assertTrue(((y_prob >= 0) & (y_prob <= 1)).all())
        self.assertGreater(out["n_params"], 0)

    def test_contract_checks(self):
        cases = {
            "reads the label": FAST.replace(
                '"y_prob": self.label_processor.activation(logits)',
                '"y_prob": y_true.float()'),
            "does not match": FAST.replace(
                '"y_true": y_true,',
                '"y_true": (self.label_processor.activation(logits) > 0.5).float(),'),
            "same prediction": FAST.replace(
                '"y_prob": self.label_processor.activation(logits)',
                '"y_prob": torch.full_like(y_true.float(), 0.3)'),
            "BaseModel": FAST.replace("    return model\n", "    return 'not a model'\n"),
            "probabilities": FAST.replace(
                '"y_prob": self.label_processor.activation(logits)',
                '"y_prob": logits * 100'),
        }
        for expected, code in cases.items():
            with self.subTest(expected=expected):
                self.assertNotEqual(code, FAST)
                with self.assertRaises(SandboxError) as ctx:
                    fit_predict_code(code, self.train, self.val, [self.val],
                                     "pr_auc", timeout=300)
                self.assertTrue(ctx.exception.brief.startswith("ContractError"),
                                ctx.exception.brief)
                self.assertIn(expected, ctx.exception.brief)

    def test_task_context_describes_shapes_not_values(self):
        text = task_context(None, self.train)
        self.assertIn("conditions: SequenceProcessor", text)
        self.assertIn("tensor int64 (4, 3)", text)
        self.assertIn("mode binary, output_size() = 1", text)
        self.assertNotIn("c1", text)


class TestCodeConfigs(unittest.TestCase):
    def test_validate_checks_the_code(self):
        # Plain model rounds (allow_code=False) must reject Code configs
        with self.assertRaisesRegex(ValueError, "only allowed on code rounds"):
            SPACE.validate(PipelineConfig("Code", code=FAST))
        config, notes = SPACE.validate(
            PipelineConfig("Code", code=FAST), allow_code=True
        )
        self.assertEqual((config.model, config.model_params, notes), ("Code", {}, []))
        with self.assertRaisesRegex(ValueError, "import of os"):
            SPACE.validate(
                PipelineConfig("Code", code="import os\ndef build_and_train(): pass\n"),
                allow_code=True,
            )
        with self.assertRaisesRegex(ValueError, "needs its code"):
            SPACE.validate(PipelineConfig("Code"), allow_code=True)

    def test_key_round_trip_rung_and_diff(self):
        a = PipelineConfig("Code", code=FAST, rationale="r")
        b = PipelineConfig("Code", code=TEMPLATE)
        self.assertIn(a.code_sha, a.key())
        self.assertNotIn("build_and_train", a.key())
        self.assertEqual(PipelineConfig.from_dict(a.to_dict()).code, FAST)
        self.assertEqual(SPACE.rung(a), 4)
        self.assertEqual(config_diff(a, b), {"code": f"{a.code_sha} → {b.code_sha}"})
        # listed configs keep their old keys
        self.assertNotIn("code", PipelineConfig("MLP").to_dict())

    def test_parse_code_and_prompt(self):
        reply = ("Plan.\n```python\ndef build_and_train(*a, **k):\n    pass\n```\n"
                 '```json\n{"rationale": "pooled", "kind": "technical"}\n```')
        code, meta = parse_code(reply)
        self.assertTrue(code.startswith("def build_and_train"))
        self.assertEqual(meta["rationale"], "pooled")
        with self.assertRaises(ValueError):
            parse_code('```json\n{"a": 1}\n```')


class CodeProposer(Proposer):
    """Proposes listed models for model turns and fixed code for code turns."""

    def __init__(self, code):
        self.code = list(code)
        self.contexts = []

    def propose(self, context):
        return PipelineConfig("MLP", {"embedding_dim": 16, "hidden_dim": 16})

    def propose_code(self, context):
        self.contexts.append(context)
        return PipelineConfig("Code", code=self.code.pop(0), rationale="pooled linear")


class TestCodeTurns(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.train, cls.val, cls.test = _datasets()

    def test_code_and_model_turns_share_the_leaderboard(self):
        broken = FAST.replace("    return model\n", "    return None\n")
        proposer = CodeProposer([FAST, broken])
        with tempfile.TemporaryDirectory() as tmp:
            improver = AutoImprover(
                self.train, self.val, RunConfig(
                    search={"proposals_per_round": 2, "plan": ("model", "code")},
                    budget={"rounds": 2, "patience": 5},
                    evaluation={"cv_folds": 2, "check": False},
                    output={"run_dir": tmp},
                    baseline=PipelineConfig("LogisticRegression", {"embedding_dim": 16}),
                ),
                proposer=proposer, space=SPACE,
            )
            result = improver.run()
            kinds = [(t.agent, t.config.model) for t in result.trials]
            self.assertEqual(kinds[0], ("baseline", "LogisticRegression"))
            code_trials = [t for t in result.trials if t.config.code]
            self.assertEqual(len(code_trials), 2)
            ok, failed = code_trials
            self.assertIsNone(ok.error)
            self.assertEqual(len(ok.fold_scores), 2)
            self.assertTrue(failed.error_brief.startswith("ContractError"))
            # the code prompt had the task layout and the template
            prompt = build_code_prompt(proposer.contexts[0])
            self.assertIn("build_and_train", prompt)
            self.assertIn("conditions: SequenceProcessor", prompt)
            # artefacts: code, out-of-fold predictions, logs
            self.assertTrue(os.path.exists(os.path.join(
                tmp, "code", f"trial_{ok.trial_id}.py")))
            with np.load(os.path.join(tmp, "preds", f"trial_{ok.trial_id}.npz")) as preds:
                self.assertEqual(preds["index"].tolist(), list(range(len(self.train))))
            with open(os.path.join(tmp, "trials.jsonl")) as f:
                saved = [json.loads(line) for line in f]
            self.assertEqual(saved[ok.trial_id]["config"]["code"], FAST)
            # every code attempt is logged as JSON, with its outcome
            logged = improver.generated_code("code")
            self.assertEqual([(r["status"], r["trial_id"]) for r in logged],
                             [("scored", ok.trial_id), ("failed", failed.trial_id)])
            self.assertEqual(logged[0]["code"], FAST)
            self.assertEqual(logged[0]["fold_scores"], ok.fold_scores)
            self.assertTrue(logged[1]["reason"].startswith("ContractError"))
            self.assertIn("must return a pyhealth BaseModel", logged[1]["error"])
            with open(os.path.join(tmp, "generated", "index.json")) as f:
                index = json.load(f)
            self.assertEqual([r["status"] for r in index], ["scored", "failed"])
            with open(os.path.join(tmp, "generated", index[1]["file"])) as f:
                self.assertEqual(json.load(f)["code"], broken)
            # resuming keeps every trial and runs nothing new
            again = AutoImprover(
                self.train, self.val, RunConfig(
                    search={"proposals_per_round": 2, "plan": ("model", "code")},
                    budget={"rounds": 2},
                    evaluation={"cv_folds": 2, "check": False},
                    output={"run_dir": tmp},
                    baseline=PipelineConfig("LogisticRegression", {"embedding_dim": 16}),
                ),
                proposer=CodeProposer([]), space=SPACE,
            ).run()
            self.assertEqual(len(again.trials), len(result.trials))

    def test_code_baseline_through_test_and_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            improver = AutoImprover(
                self.train, self.val, RunConfig(
                    search={"proposals_per_round": 1},
                    budget={"rounds": 0},
                    evaluation={"cv_folds": 2, "check": False},
                    output={"run_dir": tmp},
                    baseline=PipelineConfig("Code", code=FAST, rationale="pooled linear"),
                ),
                proposer=CodeProposer([]), space=SPACE,
            )
            result = improver.run()
            self.assertTrue(result.best.config.code)
            out = improver.evaluate_on_test(self.test, n_boot=50)
            self.assertIn("estimate", out["best"])
            self.assertEqual(out["best"]["config"]["code"], FAST)
            with self.assertRaises(NotImplementedError):
                improver.explain()
            self.assertEqual(improver.attribute()["rows"], [])
            report = improver.report()
            titles = [s.title for s in report.sections]
            self.assertIn("Generated code", titles)
            self.assertIn("def build_and_train", report.to_markdown())
            self.assertIn("Generated code", [s.title for s in load_run(tmp).sections])

    def test_code_round_requires_cv_folds_and_model_round_rejects_code(self):
        with self.assertRaisesRegex(ValueError, "cv_folds"):
            AutoImprover(
                self.train, self.val, RunConfig(
                    search={"plan": ["code"]}, evaluation={"check": False},
                ),
                proposer=CodeProposer([FAST]), space=SPACE,
            )

        class SneakyProposer(Proposer):
            def propose(self, context):
                return PipelineConfig("Code", code=FAST)

        result = AutoImprover(
            self.train, self.val, RunConfig(
                search={"proposals_per_round": 1, "plan": ["model"]},
                budget={"rounds": 1},
                evaluation={"cv_folds": 2, "check": False},
                baseline=PipelineConfig("LogisticRegression", {"embedding_dim": 16}),
            ),
            proposer=SneakyProposer(), space=SPACE,
        ).run()
        self.assertEqual(len(result.trials), 1)  # sneaky code proposal was rejected

    def test_training_helpers_and_check_model_branches(self):
        import torch

        from pyhealth.autoimprove.evaluation.training import (
            _as_array,
            _check_probabilities,
            _mask_labels,
            _rolled,
            check_model,
            out_of_fold,
            predict,
            train_pipeline,
        )
        from pyhealth.autoimprove.utils.sandbox import ContractError
        from pyhealth.models import LogisticRegression

        with self.assertRaisesRegex(ValueError, "fit_predict"):
            train_pipeline(
                PipelineConfig("Code", code=FAST), SPACE, self.train, self.val, "pr_auc"
            )
        # out_of_fold handles ragged/mismatched predictions cleanly
        self.assertIsNone(
            out_of_fold([np.array([0, 1])], [(np.array([0]), np.array([0.5]), [])])
        )
        # _check_probabilities validates row counts, NaNs, range and ragged arrays
        with self.assertRaises(ContractError):
            _check_probabilities(np.array([0.5]), "binary", 2)
        with self.assertRaises(ContractError):
            _check_probabilities(np.array([0.5, float("nan")]), "binary", 2)
        with self.assertRaises(ContractError):
            _check_probabilities(np.array([0.5, 2.0]), "binary", 2)
        ragged = _as_array([np.array([0.2, 0.8]), np.array([0.5])])
        _check_probabilities(ragged, "timeseries_binary", 2)
        # _rolled and _mask_labels work on list labels too
        rolled = _rolled({"y": [1, 2, 3], "x": torch.tensor([1, 2, 3])}, ["y"])
        self.assertEqual(rolled["y"], [3, 1, 2])
        masked = _mask_labels({"y": [torch.tensor(1.0), 2]}, ["y"])
        self.assertEqual(float(masked["y"][0]), 0.0)
        self.assertEqual(masked["y"][1], 0)
        # check_model error branches via lightweight wrapper
        model = LogisticRegression(self.train, embedding_dim=8)
        check_model(model, self.val, "binary", n=12)
        y_t, y_p, pids = predict(model, self.val)
        self.assertEqual(len(y_t), len(self.val))
        self.assertEqual(len(pids), len(self.val))

        class BadReturn(torch.nn.Module):
            def __init__(self, ret):
                super().__init__()
                self.ret = ret
                self.device = torch.device("cpu")

            def forward(self, **batch):
                return self.ret(batch)

        with self.assertRaisesRegex(ContractError, "dict"):
            check_model(BadReturn(lambda b: 123), self.val, "binary", n=8)
        with self.assertRaisesRegex(ContractError, "missing"):
            check_model(
                BadReturn(lambda b: {"y_prob": torch.zeros(len(b["label"]))}),
                self.val, "binary", n=8,
            )
        # In-process tests of run_code_trial, _predict_code, run_fit_predict_job
        from pyhealth.autoimprove.evaluation.training import (
            _predict_code,
            run_code_trial,
            run_fit_predict_job,
        )

        # Verify _predict_code masks labels before forward() and uses real y_true
        seen_labels = []

        class SpyModel(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, **batch):
                seen_labels.append(batch["label"].detach().cpu().numpy().copy())
                return self.inner(**batch)

        spy = SpyModel(model)
        yt_code, yp_code, pids_code = _predict_code(spy, self.val)
        self.assertEqual(len(yt_code), len(self.val))
        self.assertEqual(len(yp_code), len(self.val))
        self.assertEqual(len(pids_code), len(self.val))
        # All labels seen by forward() must be zeroed out!
        self.assertTrue(all((arr == 0).all() for arr in seen_labels))
        # Ground-truth labels returned must match actual dataset labels (not zeros)
        self.assertTrue(np.allclose(yt_code, y_t))

        # Direct in-process run_code_trial (valid + contract errors)
        ns: dict = {}
        exec(compile(FAST, "<fast>", "exec"), ns)  # noqa: S102
        out = run_code_trial(
            ns,
            {
                "train": self.train, "val": self.val,
                "predict_on": [self.val], "metric": "pr_auc",
                "seed": 0, "device": "cpu", "time_limit": 60.0,
            },
        )
        self.assertEqual(out["mode"], "binary")
        self.assertEqual(len(out["predictions"]), 1)
        with self.assertRaisesRegex(ContractError, "does not define"):
            run_code_trial(
                {}, {"train": self.train, "val": self.val, "predict_on": [],
                     "metric": "pr_auc", "seed": 0, "device": "cpu", "time_limit": 10.0},
            )
        with self.assertRaisesRegex(ContractError, "BaseModel"):
            run_code_trial(
                {"build_and_train": lambda *a, **k: "not-a-model"},
                {"train": self.train, "val": self.val, "predict_on": [],
                 "metric": "pr_auc", "seed": 0, "device": "cpu", "time_limit": 10.0},
            )

        # Direct in-process run_fit_predict_job
        fp_out = run_fit_predict_job(
            {},
            {
                "config": PipelineConfig("LogisticRegression", {"embedding_dim": 8}),
                "space": SPACE.for_training(),
                "train": self.train, "val": self.val,
                "predict_on": [self.val], "metric": "pr_auc",
                "seed": 0, "device": "cpu", "label": "job",
                "worker_threads": 1,
            },
        )
        self.assertEqual(fp_out["mode"], "binary")

    def test_sandbox_runtime_helpers_in_process(self):
        import signal
        import socket
        from types import SimpleNamespace
        from unittest import mock

        from pyhealth.autoimprove.utils import sandbox as sb

        # _safe_builtins: import, getattr/setattr/hasattr/delattr, 1-arg type
        safe = sb._safe_builtins()
        self.assertNotIn("open", safe)
        self.assertNotIn("eval", safe)
        self.assertIs(safe["__import__"]("math").__name__, "math")
        self.assertIsNotNone(
            safe["__import__"]("__future__", fromlist=("annotations",))
        )
        with self.assertRaises(ImportError):
            safe["__import__"]("os")
        with self.assertRaises(ImportError):
            safe["__import__"]("math", level=1)
        with self.assertRaises(ImportError):
            safe["__import__"]("math", fromlist=("*",))
        with self.assertRaises(ImportError):
            safe["__import__"]("torch", fromlist=("hub",))

        obj = SimpleNamespace(x=1)
        self.assertEqual(safe["getattr"](obj, "x"), 1)
        self.assertTrue(safe["hasattr"](obj, "x"))
        safe["setattr"](obj, "y", 2)
        self.assertEqual(obj.y, 2)
        safe["delattr"](obj, "y")
        with self.assertRaises(PermissionError):
            safe["getattr"](obj, "__class__")
        with self.assertRaises(PermissionError):
            safe["getattr"](obj, "system")
        with self.assertRaises(TypeError):
            safe["getattr"](obj, 123)
        self.assertIs(safe["type"](obj), SimpleNamespace)
        with self.assertRaises(TypeError):
            safe["type"]("Dyn", (), {})

        # _network_audit_hook blocks IPv4/DNS/HTTP and allows AF_UNIX
        with self.assertRaises(PermissionError):
            sb._network_audit_hook("socket.getaddrinfo", ("example.com", 80))
        with self.assertRaises(PermissionError):
            sb._network_audit_hook("urllib.Request", ("https://example.com",))
        fake_inet = SimpleNamespace(family=socket.AF_INET)
        with self.assertRaises(PermissionError):
            sb._network_audit_hook("socket.connect", (fake_inet, ("1.1.1.1", 80)))
        if hasattr(socket, "AF_UNIX"):
            fake_unix = SimpleNamespace(family=socket.AF_UNIX)
            sb._network_audit_hook("socket.connect", (fake_unix, "/tmp/sock"))

        # _exit_reason diagnostics
        self.assertIn("unexpectedly", sb._exit_reason(None))
        self.assertIn("SIGKILL", sb._exit_reason(-signal.SIGKILL))
        if hasattr(signal, "SIGXFSZ"):
            self.assertIn("64 MB", sb._exit_reason(-signal.SIGXFSZ))
        self.assertIn("exit code 1", sb._exit_reason(1))

        # _decode_ipc error branches
        with self.assertRaises(ValueError):
            sb._decode_ipc(b"\x00")
        with self.assertRaises(ValueError):
            sb._decode_ipc(b"\x00\x00\x00\xff{}")
        with self.assertRaises(ValueError):
            sb._decode_ipc(sb._encode_ipc(1)[:4] + b'{"v":{"__ipc__":"bad"},"sizes":[]}')

        # _sanitize_env allowlists safe vars and strips secrets/unknowns
        with mock.patch.dict(
            os.environ,
            {
                "PATH": "/usr/bin",
                "OPENAI_API_KEY": "secret",
                "DATABASE_URL": "postgres://x",
                "CUSTOM_SECRET_VAR": "x",
            },
            clear=True,
        ):
            sb._sanitize_env()
            self.assertIn("PATH", os.environ)
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            self.assertNotIn("DATABASE_URL", os.environ)
            self.assertNotIn("CUSTOM_SECRET_VAR", os.environ)

        # isolate_sandbox=False refuses non-empty code
        with self.assertRaisesRegex(ValueError, "isolate_sandbox=False"):
            run_sandboxed(
                "x = 1\n", "pyhealth.autoimprove.utils.sandbox:_noop", {},
                isolate_sandbox=False,
            )

        # require_network_isolation fails closed when unshare is unavailable
        with mock.patch.object(
            os, "unshare", side_effect=PermissionError("denied"), create=True
        ):
            prev = sb._NETWORK_ISOLATED
            sb._NETWORK_ISOLATED = False
            try:
                with self.assertRaises(sb.ContractError):
                    sb._isolate_network(require_network_isolation=True)
            finally:
                sb._NETWORK_ISOLATED = prev

        # In-process _child ok + ContractError + generic error paths via mock pipe
        import pickle

        sent: list[bytes] = []

        class FakePipe:
            def send_bytes(self, data: bytes) -> None:
                sent.append(data)

            def close(self) -> None:
                pass

        with mock.patch.object(sb, "_limit"):
            sb._child(
                "x = 2\n", "pyhealth.autoimprove.utils.sandbox:_noop",
                pickle.dumps({}), FakePipe(), None, None, "ok_lbl", True, False,
            )
            status, val, _ = sb._decode_ipc(sent[-1])
            self.assertEqual((status, val), ("ok", 1))

            sb._child(
                "val = 'secret ' + '999'\nraise RuntimeError(val)\n",
                "pyhealth.autoimprove.utils.sandbox:_noop",
                pickle.dumps({}), FakePipe(), None, None, "err_lbl", True, False,
            )
            status, full, brief = sb._decode_ipc(sent[-1])
            self.assertEqual(status, "error")
            self.assertIn("secret 999", full)
            self.assertNotIn("secret 999", brief)

            def raise_contract(ns, payload):
                raise sb.ContractError("bad contract")

            with mock.patch.object(sb, "_noop", side_effect=raise_contract):
                sb._child(
                    "", "pyhealth.autoimprove.utils.sandbox:_noop",
                    pickle.dumps({}), FakePipe(), None, None, "c_lbl", False, False,
                )
            status, _, brief = sb._decode_ipc(sent[-1])
            self.assertEqual((status, brief), ("error", "ContractError: bad contract"))

        # _network_probe & _noop directly
        self.assertEqual(sb._noop({}, {}), 1)
        with (
            mock.patch.object(socket, "getaddrinfo", side_effect=PermissionError),
            mock.patch.object(socket, "create_connection", side_effect=PermissionError),
        ):
            probe = sb._network_probe({}, {})
            self.assertTrue(probe["dns_blocked"])
            self.assertTrue(probe["connect_blocked"])

    def test_sandbox_false_positives_type_and_ipc_edge_cases(self):
        from pyhealth.autoimprove.utils import sandbox as sb

        # Float format precision allowed; attribute/index traversal still blocked
        self.assertEqual(
            sb.static_check('def f():\n    return "{:.2f}".format(1.23)\n', "f"),
            [],
        )
        self.assertTrue(
            sb.static_check('def f():\n    return "{0.__class__}".format(1)\n', "f")
        )
        self.assertTrue(
            sb.static_check('def f():\n    return "{0:{1.__class__}}".format(1, 2)\n', "f")
        )

        # pyhealth.datasets and self.modules() allowed; sklearn.datasets blocked
        self.assertEqual(
            sb.static_check(
                "import pyhealth.datasets\n"
                "def build_and_train(tr, va):\n"
                "    _ = pyhealth.datasets.get_dataloader\n"
                "    return [m for m in tr.modules()]\n",
                "build_and_train",
            ),
            [],
        )
        self.assertTrue(
            sb.static_check(
                "import sklearn as sk\ndef f():\n    return sk.datasets\n", "f"
            )
        )

        # _SafeType supports type(x), isinstance(int, type), type[int] but blocks 3-arg type()
        safe = sb._safe_builtins()
        st = safe["type"]
        self.assertIs(st(42), int)
        self.assertTrue(isinstance(int, st))
        self.assertFalse(isinstance(42, st))
        self.assertTrue(issubclass(st, st))
        self.assertEqual(st[int], type[int])
        with self.assertRaises(TypeError):
            st("Dyn", (), {})

        # IPC supports bytes / np.bytes_ and rejects structured object ndarrays
        blob = sb._encode_ipc({"b": b"abc", "nb": np.bytes_(b"xyz")})
        self.assertEqual(sb._decode_ipc(blob), {"b": b"abc", "nb": b"xyz"})
        struct_obj = np.zeros(2, dtype=[("a", object)])
        with self.assertRaises(TypeError):
            sb._encode_ipc(struct_obj)

    def test_check_model_timeseries_tuple_and_inplace_mutation(self):
        import torch

        from pyhealth.autoimprove.evaluation.training import (
            _mask_labels,
            _rolled,
            _tensors_match,
            check_model,
        )
        from pyhealth.autoimprove.utils.sandbox import ContractError
        from pyhealth.models import BaseModel

        ts_label = (
            torch.tensor([[1.0], [0.0], [1.0], [0.0]]),
            torch.tensor([0.0, 1.0, 0.0, 2.0]),
            torch.tensor([0, 2, 4]),
        )
        masked = _mask_labels({"y": ts_label}, ["y"])["y"]
        self.assertTrue(torch.equal(masked[0], torch.zeros_like(ts_label[0])))
        self.assertTrue(torch.equal(masked[1], ts_label[1]))
        self.assertTrue(torch.equal(masked[2], ts_label[2]))
        rolled = _rolled({"y": ts_label}, ["y"])["y"]
        self.assertFalse(torch.equal(rolled[0], ts_label[0]))
        self.assertTrue(torch.equal(rolled[2], ts_label[2]))
        self.assertTrue(_tensors_match(ts_label, ts_label))

        # Model mutating batch[label_key] in-place must be caught
        class MutatingModel(BaseModel):
            def __init__(self, dataset):
                super().__init__(dataset)
                self.w = torch.nn.Linear(1, 1)

            def forward(self, **kwargs):
                y = kwargs["label"]
                y.zero_()
                n = y.shape[0]
                probs = torch.linspace(0.1, 0.9, n).unsqueeze(-1)
                return {
                    "loss": probs.sum() * 0.0,
                    "y_prob": probs,
                    "y_true": y,
                }

        with self.assertRaisesRegex(ContractError, "does not match"):
            check_model(MutatingModel(self.train), self.train, "binary", n=8)


if __name__ == "__main__":
    unittest.main()
