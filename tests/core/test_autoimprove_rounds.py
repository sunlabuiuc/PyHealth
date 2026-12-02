"""Rounds: batched proposals scored together, or one agent after another."""

import random
import unittest
from unittest import mock

from pyhealth.autoimprove import (
    AutoImprover,
    DEFAULT_MODELS,
    Param,
    PipelineConfig,
    Proposer,
    RandomProposer,
    RunConfig,
    SearchSpace,
)
from pyhealth.autoimprove.evaluation import training
from pyhealth.datasets import create_sample_dataset

SPACE = SearchSpace(
    {k: DEFAULT_MODELS[k] for k in ("LogisticRegression", "MLP")},
    {"epochs": Param("int", 1, 1, default=1),
     "lr": Param("float", 1e-3, 1e-1, log=True, default=1e-2),
     "batch_size": Param("choice", choices=(16,), default=16)},
)
BASELINE = PipelineConfig("LogisticRegression", {"embedding_dim": 8})


def _samples(n, seed, offset):
    rng = random.Random(seed)
    out = []
    for i in range(n):
        codes = rng.sample([f"c{j}" for j in range(8)], 3)
        out.append({"patient_id": f"p{offset + i}", "visit_id": f"v{offset + i}",
                    "conditions": codes, "label": int("c1" in codes)})
    return out


class Recording(Proposer):
    """Proposes fixed configs and records what each call could see."""

    def __init__(self, configs):
        self.configs = list(configs)
        self.seen = []  # (agent, trials on the leaderboard, instructions)

    def propose(self, context):
        self.seen.append((context.agent, len(context.leaderboard), context.instructions))
        return self.configs.pop(0)


def _mlp(dim):
    return PipelineConfig("MLP", {"embedding_dim": 8, "hidden_dim": dim})


class TestRounds(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        schema = ({"conditions": "sequence"}, {"label": "binary"})
        cls.train = create_sample_dataset(_samples(80, 0, 0), *schema)
        kw = {"input_processors": cls.train.input_processors,
              "output_processors": cls.train.output_processors}
        cls.val = create_sample_dataset(_samples(40, 1, 1000), *schema, **kw)

    def _run(self, proposer, rounds=1, agents=3, **search):
        config = RunConfig(
            search={"proposals_per_round": agents, **search},
            budget={"rounds": rounds, "patience": 5},
            evaluation={"cv_folds": 2, "check": False}, baseline=BASELINE,
        )
        improver = AutoImprover(self.train, self.val, config, proposer=proposer,
                                space=SPACE)
        return improver, improver.run()

    def test_batched_proposals_all_see_the_results_before_the_round(self):
        proposer = Recording([_mlp(16), _mlp(32), _mlp(64)])
        _, result = self._run(proposer)
        self.assertEqual([seen for _, seen, _ in proposer.seen], [1, 1, 1])
        self.assertEqual([t.trial_id for t in result.trials], [0, 1, 2, 3])
        self.assertEqual([t.agent for t in result.trials[1:]],
                         ["agent0", "agent1", "agent2"])

    def test_sequential_proposals_see_each_trial_as_it_is_scored(self):
        proposer = Recording([_mlp(16), _mlp(32), _mlp(64)])
        self._run(proposer, mode="sequential")
        self.assertEqual([seen for _, seen, _ in proposer.seen], [1, 2, 3])

    def test_a_repeat_inside_a_round_is_retried(self):
        proposer = Recording([_mlp(16), _mlp(16), _mlp(32)])
        _, result = self._run(proposer, agents=2)
        dims = [t.config.model_params.get("hidden_dim") for t in result.trials[1:]]
        self.assertEqual(dims, [16, 32])

    def test_max_trials_caps_the_batch(self):
        proposer = Recording([_mlp(16), _mlp(32), _mlp(64)])
        config = RunConfig(search={"proposals_per_round": 3},
                           budget={"rounds": 1, "max_trials": 2},
                           evaluation={"cv_folds": 2, "check": False}, baseline=BASELINE)
        result = AutoImprover(self.train, self.val, config, proposer=proposer,
                              space=SPACE).run()
        self.assertEqual(len(result.trials), 2)

    def test_instructions_reach_every_prompt(self):
        proposer = Recording([_mlp(16), _mlp(32)])
        self._run(proposer, agents=2, instructions="Prefer small models.")
        self.assertEqual({text for _, _, text in proposer.seen}, {"Prefer small models."})
        from pyhealth.autoimprove.search.prompts import build_prompt
        from pyhealth.autoimprove.search.proposers import ProposalContext

        prompt = build_prompt(ProposalContext("agent0", "explore", SPACE, "a task",
                                              "pr_auc", True,
                                              instructions="Prefer small models."))
        self.assertIn("Instructions from the person running this search", prompt)
        self.assertIn("Prefer small models.", prompt)

    def test_parallel_workers_give_the_same_trials(self):
        _, one = self._run(RandomProposer(seed=3), rounds=2, workers=1)
        with mock.patch.object(training, "run_sandboxed",
                               side_effect=training.run_sandboxed) as spy:
            _, two = self._run(RandomProposer(seed=3), rounds=2, workers=2)
        # every proposed trial trained in its own worker process (all folds in
        # one worker per trial; the baseline runs before the first round)
        self.assertEqual(spy.call_count, len(two.trials) - 1)
        summary = [(t.trial_id, t.agent, t.config.to_dict(), t.error) for t in one.trials]
        self.assertEqual(summary, [(t.trial_id, t.agent, t.config.to_dict(), t.error)
                                   for t in two.trials])
        for a, b in zip(one.trials, two.trials):
            self.assertIsNone(a.error)
            self.assertAlmostEqual(a.score, b.score, places=6)
            self.assertEqual(len(a.fold_scores), len(b.fold_scores))

    def test_llm_proposer_code_eval_analysis_reflect_and_exhausted(self):
        from pyhealth.autoimprove import LLMProposer, ProposerExhausted
        from pyhealth.autoimprove.search.analysis import AnalysisSpec
        from pyhealth.autoimprove.search.prompts import (
            build_code_prompt,
            build_feature_prompt,
            parse_json,
        )
        from pyhealth.autoimprove.search.proposers import (
            ProposalContext,
            RejectedCodeError,
        )

        # Unfenced prose with extra braces before JSON
        self.assertEqual(
            parse_json('Notes about {a, b} here. {"model": "MLP"}'),
            {"model": "MLP"},
        )

        replies = [
            "not json",
            '```json\n{"model": "MLP", "model_params": {"hidden_dim": 16}}\n```',
            '```python\nimport os\ndef evaluate(y, p, i):\n    return {"m": 0.0}\n```\n'
            '```json\n{"name": "bad", "metrics": {"m": "lower"}}\n```',
            '```python\ndef evaluate(y, p, i):\n    return {"m": 0.0}\n```\n'
            '```json\n{"name": "ok_eval", "metrics": {"m": "lower"}}\n```',
            '```python\nimport os\ndef analyze(data, out):\n    pass\n```\n'
            '```json\n{"name": "bad_a"}\n```',
            '```json\n{"findings": ["Finding 1", "Finding 2"]}\n```',
            '```json\n{"lessons": ["Lesson A"]}\n```',
        ]
        calls = []

        def fake_llm(system, prompt):
            calls.append((system, prompt))
            return replies.pop(0)

        prop = LLMProposer(fake_llm, max_attempts=2)
        ctx = ProposalContext(
            "agent0", "contrastive", SPACE, "task", "pr_auc", True,
            instructions="Keep models simple.", findings=["Age matters."],
            evaluations=["cal [active]: shift"],
        )
        cfg = prop.propose(ctx)
        self.assertEqual(cfg.model, "MLP")

        ev = prop.propose_evaluation(ctx)
        self.assertEqual(ev.name, "ok_eval")

        # Repeated static-check failure raises RejectedCodeError carrying code
        prop_one = LLMProposer(lambda s, p: (
            '```python\nimport os\ndef analyze(data, out):\n    pass\n```\n'
            '```json\n{"name": "bad_a"}\n```'
        ), max_attempts=1)
        with self.assertRaises(RejectedCodeError) as err_ctx:
            prop_one.propose_analysis(ctx)
        self.assertIn("import os", err_ctx.exception.code)

        # summarize_analysis & reflect use dedicated system prompts
        replies_sr = [
            '```json\n{"findings": ["Finding 1"]}\n```',
            '```json\n{"lessons": ["Lesson A"]}\n```',
        ]
        sr_calls = []
        prop_sr = LLMProposer(
            lambda s, p: (sr_calls.append((s, p)) or replies_sr.pop(0))
        )
        spec = AnalysisSpec("a", "def analyze(d, o):\n    pass\n", question="q")
        self.assertEqual(prop_sr.summarize_analysis(spec, "- x: 1", ctx), ["Finding 1"])
        self.assertEqual(
            prop_sr.reflect([], [], "pr_auc", space=SPACE, maximize=True),
            ["Lesson A"],
        )
        self.assertIn("higher is better", sr_calls[1][1])
        self.assertNotIn('"model_params"', sr_calls[1][0])

        # build_code_prompt includes worst trials; build_feature_prompt includes shared parts
        self.assertIn("Instructions from the person running this search", build_code_prompt(ctx))
        from types import SimpleNamespace

        fctx = ProposalContext(
            "agent0", "explore", SPACE, "task", "pr_auc", True,
            features=SimpleNamespace(describe=lambda: "ops", max_features=3),
            instructions="Stay clinically grounded.", findings=["Age matters."],
        )
        fp = build_feature_prompt(fctx)
        self.assertIn("Stay clinically grounded.", fp)
        self.assertIn("Age matters.", fp)

        # ProposerExhausted stops model rounds cleanly
        class ExhaustingProposer(Proposer):
            def propose(self, context):
                raise ProposerExhausted("done")

        _, res = self._run(ExhaustingProposer(), rounds=3, agents=2)
        self.assertEqual(len(res.trials), 1)  # only baseline ran

    def test_legacy_report_metrics_none_and_in_memory_prune_report(self):
        import warnings

        from pyhealth.autoimprove.evaluation import selection

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            imp = AutoImprover(
                self.train, self.val, RandomProposer(seed=1), space=SPACE,
                n_cycles=0, cv_folds=2, report_metrics=None,
            )
        self.assertEqual(imp.state.report_metrics, [])

        # In-memory prune.json must be visible to write_report() when run_dir=None
        imp2 = AutoImprover(
            self.train, self.val,
            RunConfig(
                search={"proposals_per_round": 1, "seed": 1},
                budget={"rounds": 0},
                evaluation={"cv_folds": 2, "check": False},
                baseline=BASELINE,
            ),
            proposer=RandomProposer(seed=1), space=SPACE,
        )
        imp2.run()
        base = imp2.trials[0]
        imp2.state.confirmed = {base.trial_id: list(base.fold_scores)}
        imp2.state.pruned_id = base.trial_id
        imp2.state.store.save_result(
            "prune.json",
            {"selected": base.trial_id, "pruned_trial": base.trial_id,
             "ablation": [], "dropped": [["f1"]], "final": []},
            default=float,
        )
        rep = imp2.report()
        self.assertEqual(imp2.result().best.trial_id, base.trial_id)
        self.assertIsNotNone(imp2.state.store.read_json("prune.json"))
        self.assertIn("Summary", [s.title for s in rep.sections])

        # confirm() clears stale confirmed entries and store artifacts if baseline fails
        imp2.state.confirmed = {999: [0.1, 0.2]}
        with mock.patch.object(selection, "confirm_scores", return_value=None):
            out = imp2.confirm()
        self.assertEqual(out, {})
        self.assertEqual(imp2.state.confirmed, {})
        self.assertIsNone(imp2.state.store.read_json("prune.json"))
        self.assertIsNone(imp2.state.store.read_json("confirm.json"))

    def test_rejected_code_error_does_not_multiply_llm_retries(self):
        from pyhealth.autoimprove import LLMProposer

        calls = []

        def always_bad(system, prompt):
            calls.append((system, prompt))
            return (
                "```python\nimport os\ndef build_and_train(tr, va, **kw):\n"
                "    return None\n```\n"
                '```json\n{"rationale": "bad"}\n```'
            )

        prop = LLMProposer(always_bad, max_attempts=2)
        cfg = RunConfig(
            search={"plan": ["code"], "proposals_per_round": 1, "seed": 1},
            budget={"rounds": 1},
            evaluation={"cv_folds": 2, "check": False},
        )
        imp = AutoImprover(self.train, self.val, cfg, proposer=prop, space=SPACE)
        imp.run()
        from pyhealth.autoimprove.search.prompts import CODE_SYSTEM_PROMPT

        code_calls = [s for s, _ in calls if s == CODE_SYSTEM_PROMPT]
        # Only max_attempts (2) code-proposal calls per turn, not 2 * max_attempts (4)
        self.assertEqual(len(code_calls), 2)


if __name__ == "__main__":
    unittest.main()
