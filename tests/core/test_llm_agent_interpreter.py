# Author: Junwei He
# Description: Unit test suite for LLMAgentInterpreter with deterministic stub LLMs.

"""Unit tests for :class:`pyhealth.interpret.methods.LLMAgentInterpreter`."""

from __future__ import annotations

import json
import math
import random
import unittest
from functools import partial
from types import SimpleNamespace
from typing import Any

import torch
from torch import nn

from pyhealth.autoimprove.utils.llm import ClaudeLLM, GeminiLLM, OpenAILLM
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.interpret import methods as interpret_methods
from pyhealth.interpret.methods import (
    GIM,
    BaseInterpreter,
    DeepLift,
    IntegratedGradients,
    LLMAgentInterpreter,
    RandomBaseline,
)
from pyhealth.interpret.methods.llm_agent import DEFAULT_AGENT_TOOLS
from pyhealth.metrics.interpretability import (
    evaluate_attribution,
    threshold_sample_filter,
)
from pyhealth.models import MLP, StageNet
from pyhealth.trainer import Trainer


def _make_mock_openai_client(
    reply_text: str = '{"action": "final", "attributions": {}}',
    base_url: str | None = "https://api.openai.com/v1/",
):
    calls: list[dict[str, Any]] = []

    def create(**kwargs: Any) -> Any:
        calls.append(kwargs)
        msg = SimpleNamespace(content=reply_text, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    client = SimpleNamespace(
        base_url=base_url,
        chat=SimpleNamespace(completions=SimpleNamespace(create=create)),
    )
    return client, calls


def _make_mock_claude_client(
    reply_text: str = '{"action": "final", "attributions": {}}',
):
    def create(**kwargs: Any) -> Any:
        del kwargs
        block = SimpleNamespace(type="text", text=reply_text)
        return SimpleNamespace(stop_reason="end_turn", content=[block])

    return SimpleNamespace(
        beta=SimpleNamespace(messages=SimpleNamespace(create=create)),
        messages=SimpleNamespace(create=create),
    )


def _make_mock_gemini_client(
    reply_text: str = '{"action": "final", "attributions": {}}',
):
    def generate_content(**kwargs: Any) -> Any:
        del kwargs
        part = SimpleNamespace(text=reply_text, thought=False)
        cand = SimpleNamespace(content=SimpleNamespace(parts=[part]))
        return SimpleNamespace(prompt_feedback=None, candidates=[cand])

    return SimpleNamespace(
        models=SimpleNamespace(generate_content=generate_content)
    )


class _CustomConstantInterpreter(BaseInterpreter):
    """Deterministic test expert returning a constant score map."""

    def __init__(self, model: Any, fill_value: float = 0.75) -> None:
        super().__init__(model)
        self.fill_value = fill_value

    def attribute(self, **data: Any) -> dict[str, torch.Tensor]:
        out: dict[str, torch.Tensor] = {}
        for k in self.model.feature_keys:
            feat = data[k]
            val = feat[1] if isinstance(feat, tuple) and len(feat) >= 2 else feat
            if isinstance(val, tuple):
                val = val[0]
            out[k] = torch.full_like(val.float(), self.fill_value)
        return out


class _PlainContinuousModel(nn.Module):
    """Lightweight continuous model that does NOT implement Interpretable."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_keys = ["vitals"]
        self.linear = nn.Linear(4, 1, bias=False)
        with torch.no_grad():
            self.linear.weight.copy_(torch.tensor([[3.0, -2.0, 0.5, 0.0]]))

    def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
        x = kwargs["vitals"].float()
        logit = self.linear(x)
        return {"logit": logit, "y_prob": torch.sigmoid(logit)}


class _TinyImageCNN(nn.Module):
    """Minimal image model compatible with BasicGradientSaliencyMaps."""

    def __init__(self) -> None:
        super().__init__()
        self.feature_keys = ["image"]
        self.fc = nn.Linear(3 * 4 * 4, 2)

    def forward(
        self, image: torch.Tensor, disease: torch.Tensor | None = None, **kwargs: Any
    ) -> dict[str, torch.Tensor]:
        del disease, kwargs
        logits = self.fc(image.flatten(1))
        return {"logit": logits, "y_prob": logits.softmax(dim=1)}


class TestLLMAgentInterpreter(unittest.TestCase):
    """Comprehensive tests for LLMAgentInterpreter with zero live API calls."""

    @classmethod
    def setUpClass(cls) -> None:
        random.seed(123)
        torch.manual_seed(123)

        # 1. Mixed-modality synthetic dataset + trained MLP (planted signal)
        mlp_samples: list[dict[str, Any]] = []
        for i in range(64):
            codes = [f"c_{(i + j) % 10}" for j in range(4)]
            labs = [0.1, -0.1, 0.05, -0.05]
            label = i % 2
            if label == 1:
                codes[0] = "c_planted"
                labs[0] = 3.0
            mlp_samples.append(
                {
                    "patient_id": f"SECRET_PATIENT_{900 + i}",
                    "visit_id": f"SECRET_VISIT_{800 + i}",
                    "conditions": codes,
                    "labs": labs,
                    "label": label,
                }
            )
        cls.mlp_dataset = create_sample_dataset(
            samples=mlp_samples,
            input_schema={"conditions": "sequence", "labs": "tensor"},
            output_schema={"label": "binary"},
            dataset_name="synthetic_unit_ehr",
        )
        cls.mlp_model = MLP(
            dataset=cls.mlp_dataset, embedding_dim=16, hidden_dim=16
        )
        train_loader = get_dataloader(cls.mlp_dataset, batch_size=16, shuffle=True)
        Trainer(model=cls.mlp_model, enable_logging=False).train(
            train_dataloader=train_loader, epochs=8
        )
        cls.mlp_model.eval()
        cls.mlp_batch1 = next(
            iter(get_dataloader(cls.mlp_dataset, batch_size=1, shuffle=False))
        )
        cls.mlp_batch3 = next(
            iter(get_dataloader(cls.mlp_dataset, batch_size=3, shuffle=False))
        )

        # 2. Temporal tuple-input synthetic dataset + StageNet
        sn_samples: list[dict[str, Any]] = []
        for i in range(16):
            label = i % 2
            code_seq = ["sn_risk", "sn_a", "sn_b"] if label else ["sn_c", "sn_d", "sn_b"]
            sn_samples.append(
                {
                    "patient_id": f"sn_p{i}",
                    "visit_id": f"sn_v{i}",
                    "codes": ([0.0, 1.0, 2.0], code_seq),
                    "vitals": (
                        [0.0, 1.0],
                        [[2.5, 0.1], [2.0, -0.1]]
                        if label
                        else [[-0.2, 0.1], [0.0, -0.1]],
                    ),
                    "label": label,
                }
            )
        cls.sn_dataset = create_sample_dataset(
            samples=sn_samples,
            input_schema={"codes": "stagenet", "vitals": "stagenet_tensor"},
            output_schema={"label": "binary"},
            dataset_name="synthetic_stagenet_ehr",
        )
        cls.sn_model = StageNet(
            dataset=cls.sn_dataset,
            embedding_dim=12,
            chunk_size=12,
            levels=2,
            conv_size=3,
            dropout=0.0,
            dropconnect=0.0,
            dropres=0.0,
        )
        sn_train_loader = get_dataloader(cls.sn_dataset, batch_size=8, shuffle=True)
        Trainer(model=cls.sn_model, enable_logging=False).train(
            train_dataloader=sn_train_loader, epochs=4
        )
        cls.sn_model.eval()
        cls.sn_batch2 = next(
            iter(get_dataloader(cls.sn_dataset, batch_size=2, shuffle=False))
        )

        # 3. Multiclass synthetic dataset + MLP
        mc_samples = [
            {
                "patient_id": f"mc_{i}",
                "conditions": [f"mc_c{i % 3}", "mc_common"],
                "labs": [float(i % 3), -float(i % 2), 0.5],
                "label": i % 3,
            }
            for i in range(12)
        ]
        cls.mc_dataset = create_sample_dataset(
            samples=mc_samples,
            input_schema={"conditions": "sequence", "labs": "tensor"},
            output_schema={"label": "multiclass"},
            dataset_name="synthetic_multiclass",
        )
        cls.mc_model = MLP(
            dataset=cls.mc_dataset, embedding_dim=12, hidden_dim=12
        ).eval()
        cls.mc_batch1 = next(
            iter(get_dataloader(cls.mc_dataset, batch_size=1, shuffle=False))
        )

    # ------------------------------------------------------------------
    # 1. Exports, contract, and validation
    # ------------------------------------------------------------------
    def test_exported_in_interpret_methods(self) -> None:
        self.assertIn("LLMAgentInterpreter", interpret_methods.__all__)
        self.assertIs(interpret_methods.LLMAgentInterpreter, LLMAgentInterpreter)
        self.assertEqual(
            DEFAULT_AGENT_TOOLS,
            (
                "perturb_inputs",
                "read_gradients",
                "call_interpreter",
                "run_python",
            ),
        )

    def test_constructor_validation(self) -> None:
        def noop_llm(s: str, p: str) -> str:
            del s, p
            return '{"action": "final", "attributions": {}}'

        with self.assertRaises(TypeError):
            LLMAgentInterpreter(self.mlp_model, "not_callable")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, max_steps=0)
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, max_steps=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, sandbox_timeout=0.0)
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, top_k_summary=0)
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, tools="perturb_inputs")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(self.mlp_model, noop_llm, tools=("unknown_tool",))

        nested_agent = LLMAgentInterpreter(self.mlp_model, noop_llm)
        with self.assertRaises(ValueError):
            LLMAgentInterpreter(
                self.mlp_model,
                noop_llm,
                interpreters={"sub_agent": nested_agent},
            )
        with self.assertRaises(TypeError):
            LLMAgentInterpreter(
                self.mlp_model,
                noop_llm,
                interpreters={"bad": object()},  # type: ignore[dict-item]
            )

    def test_standard_contract_mlp_batch1_and_batch3(self) -> None:
        def grad_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps({"action": "final", "use_cached": "gradients"})

        agent = LLMAgentInterpreter(self.mlp_model, grad_stub, max_steps=3)
        self.assertIsInstance(agent, BaseInterpreter)
        self.assertIn("MLP", repr(agent))

        for batch in (self.mlp_batch1, self.mlp_batch3):
            attrs = agent(**batch)
            self.assertEqual(set(attrs.keys()), set(self.mlp_model.feature_keys))
            for key in self.mlp_model.feature_keys:
                self.assertIsInstance(attrs[key], torch.Tensor)
                self.assertEqual(attrs[key].shape, batch[key].shape)
                self.assertEqual(attrs[key].dtype, torch.float32)
                self.assertEqual(
                    attrs[key].device, next(self.mlp_model.parameters()).device
                )
                self.assertTrue(torch.isfinite(attrs[key]).all())

        with self.assertRaises(ValueError):
            agent.attribute(conditions=self.mlp_batch1["conditions"])

    def test_standard_contract_stagenet_tuple_inputs(self) -> None:
        def stagenet_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {"feature": "codes", "indices": [0], "mode": "zero"},
                    }
                )
            if len(state["history"]) == 1:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            drop = state["history"][0]["observation"]["logit_drop"]
            return json.dumps(
                {
                    "action": "final",
                    "use_cached": "gradients",
                    "adjustments": {"codes": {"0": drop}},
                }
            )

        agent = LLMAgentInterpreter(self.sn_model, stagenet_stub, max_steps=4)
        attrs = agent.attribute(**self.sn_batch2)
        self.assertEqual(set(attrs.keys()), {"codes", "vitals"})
        # StageNet batch entries are (time, value) tuples
        self.assertEqual(attrs["codes"].shape, self.sn_batch2["codes"][1].shape)
        self.assertEqual(attrs["vitals"].shape, self.sn_batch2["vitals"][1].shape)
        self.assertTrue(torch.isfinite(attrs["codes"]).all())
        self.assertTrue(torch.isfinite(attrs["vitals"]).all())

    def test_evaluate_attribution_compatibility_mlp_and_stagenet(self) -> None:
        def fast_agent_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps(
                    {"action": "tool", "tool": "read_gradients", "args": {"steps": 4}}
                )
            return json.dumps({"action": "final", "use_cached": "gradients"})

        mlp_eval_loader = get_dataloader(
            self.mlp_dataset, batch_size=16, shuffle=False
        )
        mlp_agent = LLMAgentInterpreter(self.mlp_model, fast_agent_stub, max_steps=3)
        mlp_scores = evaluate_attribution(
            self.mlp_model,
            mlp_eval_loader,
            mlp_agent,
            metrics=["comprehensiveness", "sufficiency"],
            percentages=[25, 50],
            sample_filter=threshold_sample_filter(0.0),
        )
        self.assertTrue(math.isfinite(mlp_scores["comprehensiveness"]))
        self.assertTrue(math.isfinite(mlp_scores["sufficiency"]))
        self.assertGreater(
            mlp_scores["comprehensiveness"], mlp_scores["sufficiency"]
        )

        sn_eval_loader = get_dataloader(self.sn_dataset, batch_size=8, shuffle=False)
        sn_agent = LLMAgentInterpreter(self.sn_model, fast_agent_stub, max_steps=3)
        sn_scores = evaluate_attribution(
            self.sn_model,
            sn_eval_loader,
            sn_agent,
            metrics=["comprehensiveness", "sufficiency"],
            percentages=[25, 50],
            sample_filter=threshold_sample_filter(0.0),
        )
        self.assertTrue(math.isfinite(sn_scores["comprehensiveness"]))
        self.assertTrue(math.isfinite(sn_scores["sufficiency"]))

    def test_multiclass_and_explicit_target_class_idx(self) -> None:
        seen_targets: list[int] = []

        def mc_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            seen_targets.append(state["target_class_idx"])
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps({"action": "final", "use_cached": "gradients"})

        agent = LLMAgentInterpreter(self.mc_model, mc_stub, max_steps=3)
        attr_c0 = agent.attribute(**self.mc_batch1, target_class_idx=0)
        attr_c2 = agent.attribute(**self.mc_batch1, target_class_idx=2)
        self.assertEqual(seen_targets[0], 0)
        self.assertEqual(seen_targets[2], 2)
        self.assertEqual(attr_c0["labs"].shape, self.mc_batch1["labs"].shape)
        self.assertEqual(attr_c2["labs"].shape, self.mc_batch1["labs"].shape)

    # ------------------------------------------------------------------
    # 2. Individual tool verification via scripted stub LLMs
    # ------------------------------------------------------------------
    def test_tool_perturb_inputs_exact_logit_and_prob_drop(self) -> None:
        plain_model = _PlainContinuousModel()
        batch = {"vitals": torch.tensor([[2.0, 1.0, 4.0, 5.0]])}
        observations: list[dict[str, Any]] = []

        def perturb_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            history = state["history"]
            if len(history) == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {"feature": "vitals", "indices": [0], "mode": "zero"},
                    }
                )
            if len(history) == 1:
                observations.append(history[-1]["observation"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {
                            "feature": "vitals",
                            "indices": [0],
                            "mode": "zero",
                            "keep_only": True,
                        },
                    }
                )
            if len(history) == 2:
                observations.append(history[-1]["observation"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {
                            "feature": "vitals",
                            "indices": [1],
                            "mode": "replace",
                            "value": -3.0,
                        },
                    }
                )
            observations.append(history[-1]["observation"])
            drop0 = history[0]["observation"]["logit_drop"]
            return json.dumps(
                {"action": "final", "attributions": {"vitals": [drop0, 0.0, 0.0, 0.0]}}
            )

        agent = LLMAgentInterpreter(
            plain_model, perturb_stub, max_steps=5, use_embeddings=False
        )
        attrs = agent.attribute(**batch)

        # Manual verification: weight = [3.0, -2.0, 0.5, 0.0], x = [2, 1, 4, 5]
        # base_logit = 3*2 + (-2)*1 + 0.5*4 + 0 = 6.0
        # zeroing idx 0 -> perturbed_logit = 0.0 -> logit_drop = 6.0
        self.assertAlmostEqual(observations[0]["base_logit"], 6.0, places=5)
        self.assertAlmostEqual(observations[0]["perturbed_logit"], 0.0, places=5)
        self.assertAlmostEqual(observations[0]["logit_drop"], 6.0, places=5)
        expected_prob_drop = float(torch.sigmoid(torch.tensor(6.0)).item() - 0.5)
        self.assertAlmostEqual(
            observations[0]["prob_drop"], expected_prob_drop, places=5
        )

        # keep_only idx 0 -> [2, 0, 0, 0] -> perturbed_logit = 6.0 -> logit_drop = 0.0
        self.assertTrue(observations[1]["keep_only"])
        self.assertAlmostEqual(observations[1]["perturbed_logit"], 6.0, places=5)
        self.assertAlmostEqual(observations[1]["logit_drop"], 0.0, places=5)

        # replace idx 1 with -3.0 -> 6 + (-2)*(-3) + 2 = 14.0 -> logit_drop = -8.0
        self.assertAlmostEqual(observations[2]["perturbed_logit"], 14.0, places=5)
        self.assertAlmostEqual(observations[2]["logit_drop"], -8.0, places=5)
        self.assertAlmostEqual(float(attrs["vitals"][0, 0].item()), 6.0, places=5)

    def test_tool_perturb_inputs_batched_multidim_and_error_recovery(self) -> None:
        recorded_obs: list[dict[str, Any]] = []

        def sn_perturb_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            history = state["history"]
            if not history:
                # Deliberately pass invalid mode & out-of-bounds index inside batch
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {
                            "perturbations": [
                                {
                                    "feature": "vitals",
                                    "indices": [[0, 0]],
                                    "mode": "scale",
                                    "scale": 0.5,
                                },
                                {
                                    "features": {"codes": [0], "vitals": [[0, 0]]},
                                    "mode": "baseline",
                                },
                                {
                                    "feature": "vitals",
                                    "indices": [[99, 99]],
                                    "mode": "zero",
                                },
                                {
                                    "feature": "unknown_key",
                                    "indices": [0],
                                },
                                None,
                            ]
                        },
                    }
                )
            recorded_obs.append(history[-1]["observation"])
            d0 = history[-1]["observation"]["results"][0]["logit_drop"]
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {
                        "codes": {"0": d0},
                        "vitals": {"0,0": d0},
                    },
                }
            )

        single_sn = {
            "codes": tuple(t[:1] for t in self.sn_batch2["codes"]),
            "vitals": tuple(t[:1] for t in self.sn_batch2["vitals"]),
        }
        agent = LLMAgentInterpreter(self.sn_model, sn_perturb_stub, max_steps=3)
        attrs = agent.attribute(**single_sn)
        self.assertEqual(attrs["vitals"].shape, (1, 2, 2))
        results = recorded_obs[0]["results"]
        self.assertTrue(results[0]["ok"])
        self.assertTrue(results[1]["ok"])
        self.assertFalse(results[2]["ok"])
        self.assertEqual(results[2]["error"], "InvalidIndicesError")
        self.assertFalse(results[3]["ok"])
        self.assertEqual(results[3]["error"], "InvalidFeatureError")
        self.assertEqual(len(results), 5)
        self.assertFalse(results[4]["ok"])
        self.assertEqual(results[4]["error"], "InvalidArgsError")

    def test_tool_read_gradients_single_multistep_and_subset(self) -> None:
        obs_log: list[dict[str, Any]] = []

        def grad_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            history = state["history"]
            if len(history) == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "read_gradients",
                        "args": {"features": ["labs"], "steps": 1},
                    }
                )
            if len(history) == 1:
                obs_log.append(history[-1]["observation"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "read_gradients",
                        "args": {"steps": 6},
                    }
                )
            obs_log.append(history[-1]["observation"])
            return json.dumps({"action": "final", "use_cached": "gradients"})

        agent = LLMAgentInterpreter(self.mlp_model, grad_stub, max_steps=4)
        attrs = agent.attribute(**self.mlp_batch1)
        self.assertEqual(list(obs_log[0]["features"].keys()), ["labs"])
        self.assertEqual(set(obs_log[1]["features"].keys()), {"conditions", "labs"})
        self.assertGreater(obs_log[1]["features"]["labs"]["l1_norm"], 0.0)
        self.assertGreater(obs_log[1]["features"]["conditions"]["l1_norm"], 0.0)
        self.assertGreater(float(attrs["labs"].abs().sum().item()), 0.0)

    def test_tool_read_gradients_non_interpretable_and_token_guard(self) -> None:
        plain_model = _PlainContinuousModel()
        batch = {"vitals": torch.tensor([[2.0, -1.0, 4.0, 3.0]])}

        def plain_grad_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps({"action": "final", "use_cached": "gradients"})

        agent = LLMAgentInterpreter(
            plain_model, plain_grad_stub, max_steps=3, use_embeddings=False
        )
        attrs = agent.attribute(**batch)
        # x * grad = [2*3, (-1)*(-2), 4*0.5, 3*0] = [6.0, 2.0, 2.0, 0.0]
        torch.testing.assert_close(
            attrs["vitals"], torch.tensor([[6.0, 2.0, 2.0, 0.0]])
        )

        # Discrete token feature with use_embeddings=False returns clean error obs
        errors_seen: list[str] = []

        def no_emb_token_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            errors_seen.append(state["history"][0]["observation"]["error"])
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {"conditions": {"0": 1.0}, "labs": {"0": 1.0}},
                }
            )

        agent_no_emb = LLMAgentInterpreter(
            self.mlp_model, no_emb_token_stub, max_steps=3, use_embeddings=False
        )
        out = agent_no_emb.attribute(**self.mlp_batch1)
        self.assertEqual(errors_seen, ["UnsupportedGradientMode"])
        self.assertEqual(float(out["conditions"][0, 0].item()), 1.0)

    def test_tool_call_interpreter_ig_deeplift_gim_random_and_blend(self) -> None:
        def multi_interp_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            step_n = len(state["history"])
            if step_n == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "ig", "kwargs": {"steps": 10}},
                    }
                )
            if step_n == 1:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "deeplift"},
                    }
                )
            if step_n == 2:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "gim"},
                    }
                )
            if step_n == 3:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "random", "kwargs": {"random_seed": 7}},
                    }
                )
            return json.dumps(
                {
                    "action": "final",
                    "weights": {
                        "interpreter:ig": 0.5,
                        "interpreter:deeplift": 0.5,
                    },
                }
            )

        agent = LLMAgentInterpreter(self.mlp_model, multi_interp_stub, max_steps=6)
        attrs = agent.attribute(**self.mlp_batch1)

        clean_b1 = {
            k: self.mlp_batch1[k] for k in self.mlp_model.feature_keys
        }
        ig_ref = IntegratedGradients(self.mlp_model).attribute(**clean_b1, steps=10)
        dl_ref = DeepLift(self.mlp_model).attribute(**clean_b1)
        gim_ref = GIM(self.mlp_model).attribute(**clean_b1)
        rand_ref = RandomBaseline(self.mlp_model, random_seed=7).attribute(**clean_b1)
        self.assertEqual(gim_ref["labs"].shape, attrs["labs"].shape)
        self.assertEqual(rand_ref["labs"].shape, attrs["labs"].shape)

        for key in self.mlp_model.feature_keys:
            expected = 0.5 * ig_ref[key].float() + 0.5 * dl_ref[key].float()
            torch.testing.assert_close(attrs[key], expected, atol=1e-5, rtol=1e-4)

    def test_tool_call_interpreter_basic_gradient_and_custom_injected(self) -> None:
        cnn = _TinyImageCNN().eval()
        img_batch = {"image": torch.randn(1, 3, 4, 4)}
        seen_obs: list[dict[str, Any]] = []

        def img_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if len(state["history"]) == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "basic_gradient"},
                    }
                )
            if len(state["history"]) == 1:
                seen_obs.append(state["history"][-1]["observation"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "custom_const"},
                    }
                )
            seen_obs.append(state["history"][-1]["observation"])
            return json.dumps({"action": "final", "use_cached": "custom_const"})

        custom_interp = _CustomConstantInterpreter(cnn, fill_value=0.75)
        agent = LLMAgentInterpreter(
            cnn,
            img_stub,
            interpreters={"custom_const": custom_interp},
            use_embeddings=False,
            max_steps=4,
        )
        out = agent.attribute(**img_batch)
        self.assertTrue(seen_obs[0]["ok"])
        self.assertEqual(seen_obs[0]["method"], "basic_gradient")
        self.assertTrue(seen_obs[1]["ok"])
        self.assertEqual(out["image"].shape, (1, 3, 4, 4))
        torch.testing.assert_close(
            out["image"], torch.full((1, 3, 4, 4), 0.75)
        )

    def test_tool_call_interpreter_blocks_recursive_and_unknown(self) -> None:
        obs_errors: list[str] = []

        def rec_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if len(state["history"]) == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "llm_agent"},
                    }
                )
            if len(state["history"]) == 1:
                obs_errors.append(state["history"][-1]["observation"]["error"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "does_not_exist"},
                    }
                )
            obs_errors.append(state["history"][-1]["observation"]["error"])
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {"conditions": {"0": 0.5}, "labs": {"0": 0.5}},
                }
            )

        agent = LLMAgentInterpreter(self.mlp_model, rec_stub, max_steps=4)
        out = agent.attribute(**self.mlp_batch1)
        self.assertEqual(
            obs_errors, ["RecursiveInterpreterError", "InterpreterResolutionError"]
        )
        self.assertAlmostEqual(float(out["labs"][0, 0].item()), 0.5)

    def test_tool_run_python_executes_numpy_scipy_in_sandbox(self) -> None:
        py_code = """
import numpy as np
from scipy.special import softmax

def analyze(context):
    grads = context["cached_attributions"]["gradients"]
    ig = context["cached_attributions"]["interpreter:integrated_gradients"]
    out = {}
    for k, g in grads.items():
        blended = 0.5 * g + 0.5 * ig[k]
        weights = softmax(np.abs(blended).reshape(-1))
        out[k] = (np.sign(blended).reshape(-1) * weights).reshape(context["shapes"][k])
    return {"attributions": out, "note": "scipy_rank_blend"}
"""
        py_obs: list[dict[str, Any]] = []

        def py_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            n = len(state["history"])
            if n == 0:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            if n == 1:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "ig", "kwargs": {"steps": 6}},
                    }
                )
            if n == 2:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "run_python",
                        "args": {"code": py_code},
                    }
                )
            py_obs.append(state["history"][-1]["observation"])
            return json.dumps({"action": "final", "use_cached": "python"})

        agent = LLMAgentInterpreter(self.mlp_model, py_stub, max_steps=5)
        attrs = agent.attribute(**self.mlp_batch1)
        self.assertTrue(py_obs[0]["ok"])
        self.assertEqual(py_obs[0]["cached_as"], "python")
        self.assertEqual(py_obs[0]["result"]["note"], "scipy_rank_blend")
        for key in self.mlp_model.feature_keys:
            # Softmax weights sum to 1.0 in absolute value (where sign != 0)
            self.assertLessEqual(float(attrs[key].abs().sum().item()), 1.0001)
            self.assertGreater(float(attrs[key].abs().sum().item()), 0.0)

    def test_tool_run_python_static_check_blocks_os_open_and_recovers(self) -> None:
        bad_code = """
import os

def analyze(context):
    with open("/etc/passwd") as f:
        return {"leak": f.read()}
"""
        good_code = """
import numpy as np

def analyze(context):
    return {
        "attributions": {
            k: np.ones(shape, dtype=np.float32) * 0.25
            for k, shape in context["shapes"].items()
        }
    }
"""
        static_obs: list[dict[str, Any]] = []

        def recovery_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if len(state["history"]) == 0:
                return json.dumps(
                    {"action": "tool", "tool": "run_python", "args": {"code": bad_code}}
                )
            if len(state["history"]) == 1:
                static_obs.append(state["history"][-1]["observation"])
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "run_python",
                        "args": {"code": good_code},
                    }
                )
            return json.dumps({"action": "final", "use_cached": "python"})

        agent = LLMAgentInterpreter(self.mlp_model, recovery_stub, max_steps=4)
        attrs = agent.attribute(**self.mlp_batch1)
        self.assertFalse(static_obs[0]["ok"])
        self.assertEqual(static_obs[0]["error"], "StaticCheckError")
        joined_problems = " ".join(static_obs[0]["problems"])
        self.assertIn("import of os is not allowed", joined_problems)
        self.assertIn("open is not allowed", joined_problems)
        torch.testing.assert_close(
            attrs["labs"], torch.full_like(self.mlp_batch1["labs"].float(), 0.25)
        )

    def test_tool_run_python_runtime_error_redacts_message_in_prompt(self) -> None:
        crashing_code = """
def analyze(context):
    runtime_val = "_".join(["RAW", "SECRET", str(7000 + 777)])
    raise ValueError(runtime_val)
"""
        good_code = """
import numpy as np

def analyze(context):
    return {k: np.zeros(s, dtype=np.float32) for k, s in context["shapes"].items()}
"""
        prompts_seen: list[str] = []

        def crash_recovery_stub(system: str, prompt: str) -> str:
            del system
            prompts_seen.append(prompt)
            state = json.loads(prompt)
            if len(state["history"]) == 0:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "run_python",
                        "args": {"code": crashing_code},
                    }
                )
            if len(state["history"]) == 1:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "run_python",
                        "args": {"code": good_code},
                    }
                )
            return json.dumps({"action": "final", "use_cached": "python"})

        agent = LLMAgentInterpreter(self.mlp_model, crash_recovery_stub, max_steps=4)
        attrs = agent.attribute(**self.mlp_batch1)
        for p in prompts_seen:
            self.assertNotIn("RAW_SECRET_7777", p)
        second_state = json.loads(prompts_seen[1])
        self.assertEqual(
            second_state["history"][0]["observation"]["error"], "SandboxError"
        )
        self.assertIn(
            "ValueError", second_state["history"][0]["observation"]["detail"]
        )
        self.assertEqual(float(attrs["labs"].abs().sum().item()), 0.0)

    # ------------------------------------------------------------------
    # 3. Tool ablations (BTY-86 readiness)
    # ------------------------------------------------------------------
    def test_tool_ablation_subset_and_zero_tools(self) -> None:
        disabled_obs: list[dict[str, Any]] = []

        def disabled_tool_stub(system: str, prompt: str) -> str:
            self.assertIn("perturb_inputs", system)
            self.assertNotIn("read_gradients:", system)
            state = json.loads(prompt)
            if not state["history"]:
                # Try calling a disabled tool
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            disabled_obs.append(state["history"][0]["observation"])
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {"conditions": {"0": 0.4}, "labs": {"1": -0.2}},
                }
            )

        ablation_agent = LLMAgentInterpreter(
            self.mlp_model,
            disabled_tool_stub,
            tools=("perturb_inputs",),
            max_steps=3,
        )
        out = ablation_agent.attribute(**self.mlp_batch1)
        self.assertFalse(disabled_obs[0]["ok"])
        self.assertEqual(disabled_obs[0]["error"], "ToolDisabledError")
        self.assertEqual(ablation_agent.last_usage["tool_calls"], {"perturb_inputs": 0})
        self.assertAlmostEqual(float(out["labs"][0, 1].item()), -0.2, places=5)

        # Zero-tool ablation: tools=()
        def zero_tool_stub(system: str, prompt: str) -> str:
            self.assertIn("No tools are enabled", system)
            state = json.loads(prompt)
            self.assertEqual(state["enabled_tools"], [])
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {"conditions": {"0": 0.9}, "labs": {"0": 0.8}},
                }
            )

        zero_agent = LLMAgentInterpreter(
            self.mlp_model, zero_tool_stub, tools=(), max_steps=1
        )
        out_zero = zero_agent.attribute(**self.mlp_batch1)
        self.assertAlmostEqual(float(out_zero["conditions"][0, 0].item()), 0.9, places=5)
        self.assertAlmostEqual(float(out_zero["labs"][0, 0].item()), 0.8, places=5)

    # ------------------------------------------------------------------
    # 4. Credentialed-data privacy guard & identifier stripping
    # ------------------------------------------------------------------
    def test_provider_subclasses_and_unresolved_openai_fail_closed(self) -> None:
        class ExternalClaude(ClaudeLLM):
            pass

        class ExternalGemini(GeminiLLM):
            pass

        class ExternalOpenAI(OpenAILLM):
            is_third_party = False

        client, _ = _make_mock_openai_client(
            reply_text="", base_url="https://proxy.example.org/v1"
        )
        # The injected client exposes no URL. The wrapper only uses the
        # constructor URL to choose a token parameter, not to route this client.
        unresolved = OpenAILLM(
            model="test", client=SimpleNamespace(), base_url="http://localhost:8000/v1"
        )
        for backend in (
            ExternalClaude(client=_make_mock_claude_client(reply_text="")),
            ExternalGemini(client=_make_mock_gemini_client(reply_text="")),
            ExternalOpenAI(model="test", client=client),
            unresolved,
        ):
            with self.subTest(provider=type(backend).__name__), self.assertRaises(
                PermissionError
            ):
                LLMAgentInterpreter(self.mlp_model, backend)

    def test_privacy_guard_unwraps_partial_and_bound_providers(self) -> None:
        claude = ClaudeLLM(client=_make_mock_claude_client(reply_text=""))
        gemini = GeminiLLM(client=_make_mock_gemini_client(reply_text=""))
        client, calls = _make_mock_openai_client(
            reply_text="", base_url="https://proxy.example.org/v1"
        )
        remote = OpenAILLM(model="test", client=client)
        for backend in (
            partial(claude),
            claude.__call__,
            partial(gemini.__call__),
            partial(remote).__call__,
        ):
            with self.subTest(backend=backend), self.assertRaises(PermissionError):
                LLMAgentInterpreter(self.mlp_model, backend)
        self.assertEqual(calls, [])

        local, _ = _make_mock_openai_client(
            reply_text="", base_url="http://localhost:8000/v1"
        )
        wrapped = partial(OpenAILLM(model="test", client=local).__call__)
        LLMAgentInterpreter(self.mlp_model, wrapped, credentialed_data=True)

    def test_pic_names_and_invalid_local_urls(self) -> None:
        from pyhealth.interpret.methods import llm_agent as llm_agent_mod

        for name in ("PICDataset", "/data/PIC/v1", "pic_2019"):
            self.assertTrue(llm_agent_mod._matches_credentialed_name(name))
        self.assertFalse(llm_agent_mod._matches_credentialed_name("Epic"))
        for url in ("http://[::1", "http://localhost:bad", "file://localhost"):
            self.assertFalse(llm_agent_mod._is_loopback_url(url))

    def test_privacy_guard_blocks_third_party_llms_on_credentialed_data(self) -> None:
        from pyhealth.interpret.methods import llm_agent as llm_agent_mod

        # Direct loopback URL parser verification (including lookalike hostnames)
        self.assertTrue(llm_agent_mod._is_loopback_url("http://localhost:8000/v1"))
        self.assertTrue(llm_agent_mod._is_loopback_url("http://127.0.0.1:11434/v1"))
        self.assertTrue(llm_agent_mod._is_loopback_url("http://127.0.0.2:8000/v1"))
        self.assertTrue(llm_agent_mod._is_loopback_url("http://[::1]:8000/v1"))
        self.assertFalse(
            llm_agent_mod._is_loopback_url("http://127.0.0.1.example.com/v1")
        )
        self.assertFalse(
            llm_agent_mod._is_loopback_url("https://localhost.attacker.org/v1")
        )
        self.assertFalse(llm_agent_mod._is_loopback_url(""))

        final_reply = json.dumps(
            {
                "action": "final",
                "attributions": {"conditions": {"0": 0.5}, "labs": {"0": 0.9}},
            }
        )
        claude_llm = ClaudeLLM(client=_make_mock_claude_client(reply_text=final_reply))
        gemini_llm = GeminiLLM(client=_make_mock_gemini_client(reply_text=final_reply))
        cloud_oai_client, _ = _make_mock_openai_client(
            reply_text=final_reply, base_url="https://api.openai.com/v1/"
        )
        openai_cloud_llm = OpenAILLM(
            model="gpt-6.3-astra", client=cloud_oai_client
        )
        lookalike_oai_client, _ = _make_mock_openai_client(
            reply_text=final_reply, base_url="http://127.0.0.1.example.com/v1/"
        )
        openai_lookalike_llm = OpenAILLM(
            model="gpt-6.3-astra",
            client=lookalike_oai_client,
            base_url="http://127.0.0.1.example.com/v1",
        )
        proxy_oai_client, _ = _make_mock_openai_client(
            reply_text=final_reply, base_url="https://llm-gateway.external.org/v1/"
        )
        openai_proxy_llm = OpenAILLM(
            model="gpt-6.3-astra", client=proxy_oai_client
        )

        def custom_cloud_wrapper(s: str, p: str) -> str:
            del s, p
            return final_reply

        custom_cloud_wrapper.is_third_party = True  # type: ignore[attr-defined]

        all_cloud_llms = (
            claude_llm,
            gemini_llm,
            openai_cloud_llm,
            openai_lookalike_llm,
            openai_proxy_llm,
            custom_cloud_wrapper,
        )

        # 1. Explicit credentialed_data=True blocks every cloud & lookalike LLM
        for cloud_llm in all_cloud_llms:
            with self.assertRaises(PermissionError):
                LLMAgentInterpreter(
                    self.mlp_model, cloud_llm, credentialed_data=True
                )

        # 2. Fail-closed default (credentialed_data=None) ALSO blocks neutral
        # SampleDataset names unless caller explicitly sets credentialed_data=False
        neutral_model = SimpleNamespace(
            feature_keys=["labs"],
            dataset=SimpleNamespace(dataset_name="neutral_clinical_cohort"),
            eval=lambda: None,
        )
        for cloud_llm in all_cloud_llms:
            with self.assertRaises(PermissionError):
                LLMAgentInterpreter(self.mlp_model, cloud_llm)
            with self.assertRaises(PermissionError):
                LLMAgentInterpreter(neutral_model, cloud_llm)  # type: ignore[arg-type]

        # 3. Explicit credentialed_data=False permits synthetic/open data on cloud LLMs,
        # while known credentialed names/roots STILL raise PermissionError!
        agent_open = LLMAgentInterpreter(
            self.mlp_model, claude_llm, credentialed_data=False, max_steps=2
        )
        open_out = agent_open.attribute(**self.mlp_batch1)
        self.assertAlmostEqual(float(open_out["labs"][0, 0].item()), 0.9, places=5)
        with self.assertRaises(PermissionError):
            agent_open.attribute(**self.mlp_batch1, dataset_name="mimic4_hosp")

        mimic_model = SimpleNamespace(
            feature_keys=["labs"],
            dataset=SimpleNamespace(dataset_name="mimic4_mortality"),
            eval=lambda: None,
        )
        eicu_model = SimpleNamespace(
            feature_keys=["labs"],
            dataset=SimpleNamespace(
                dataset_name="cohort_a",
                root="/secure/physionet/eicu-crd/2.0",
                tables=["icustays"],
            ),
            eval=lambda: None,
        )
        for cred_model in (mimic_model, eicu_model):
            for cloud_llm in (claude_llm, gemini_llm, openai_cloud_llm, openai_lookalike_llm):
                with self.assertRaises(PermissionError):
                    LLMAgentInterpreter(
                        cred_model, cloud_llm, credentialed_data=False  # type: ignore[arg-type]
                    )

    def test_privacy_guard_allows_localhost_openai_and_local_stubs(self) -> None:
        final_reply = json.dumps(
            {
                "action": "final",
                "attributions": {"conditions": {"0": 0.7}, "labs": {"0": 1.1}},
            }
        )
        # Localhost client with base_url on client
        local_client_1, calls_1 = _make_mock_openai_client(
            reply_text=final_reply, base_url="http://localhost:8000/v1/"
        )
        local_oai_1 = OpenAILLM(
            model="local-model",
            client=local_client_1,
            base_url="http://localhost:8000/v1",
        )

        # A second client exposes a loopback IP directly.
        local_client_2, calls_2 = _make_mock_openai_client(
            reply_text=final_reply, base_url="http://127.0.0.1:11434/v1"
        )
        local_oai_2 = OpenAILLM(
            model="local-model",
            client=local_client_2,
            base_url="http://127.0.0.1:11434/v1",
        )

        for local_llm in (local_oai_1, local_oai_2):
            agent = LLMAgentInterpreter(
                self.mlp_model, local_llm, credentialed_data=True, max_steps=2
            )
            out = agent.attribute(**self.mlp_batch1)
            self.assertAlmostEqual(float(out["labs"][0, 0].item()), 1.1, places=5)

        self.assertEqual(len(calls_1), 1)
        self.assertEqual(len(calls_2), 1)

    def test_privacy_guard_strips_identifiers_and_labels_from_prompts(self) -> None:
        captured_messages: list[tuple[str, str]] = []

        def auditing_stub(system: str, prompt: str) -> str:
            captured_messages.append((system, prompt))
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps({"action": "final", "use_cached": "gradients"})

        batch_with_secrets = {
            **self.mlp_batch1,
            "patient_id": ["SECRET_PATIENT_999"],
            "visit_id": ["SECRET_VISIT_888"],
            "clinical_note": ["PATIENT_JOHN_DOE_SSN_000"],
        }
        agent = LLMAgentInterpreter(
            self.mlp_model, auditing_stub, credentialed_data=True, max_steps=3
        )
        agent.attribute(**batch_with_secrets)

        self.assertEqual(len(captured_messages), 2)
        for sys_text, usr_text in captured_messages:
            combined = sys_text + "\n" + usr_text
            self.assertNotIn("SECRET_PATIENT", combined)
            self.assertNotIn("SECRET_VISIT", combined)
            self.assertNotIn("PATIENT_JOHN_DOE", combined)
            self.assertNotIn("patient_id", combined)
            self.assertNotIn("visit_id", combined)

    # ------------------------------------------------------------------
    # 5. JSON formats, telemetry, and graceful max_steps fallback
    # ------------------------------------------------------------------
    def test_flexible_json_parsing_fenced_sparse_and_malformed_recovery(self) -> None:
        turn = {"n": 0}

        def messy_llm(system: str, prompt: str) -> str:
            del system, prompt
            turn["n"] += 1
            if turn["n"] == 1:
                return "Thinking aloud without valid JSON..."
            return (
                "Here is my final explanation:\n"
                "```json\n"
                '{"attributions": {"conditions": {"0": 1.25, "2": -0.5}, '
                '"labs": [0.5, -0.25, 0.0, 0.1]}}\n'
                "```\n"
            )

        agent = LLMAgentInterpreter(self.mlp_model, messy_llm, max_steps=3)
        out = agent.attribute(**self.mlp_batch1)
        self.assertAlmostEqual(float(out["conditions"][0, 0].item()), 1.25, places=5)
        self.assertAlmostEqual(float(out["conditions"][0, 2].item()), -0.5, places=5)
        self.assertAlmostEqual(float(out["labs"][0, 0].item()), 0.5, places=5)
        self.assertAlmostEqual(float(out["labs"][0, 1].item()), -0.25, places=5)

    def test_usage_telemetry_and_history(self) -> None:
        def two_step_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps({"action": "final", "use_cached": "gradients"})

        agent = LLMAgentInterpreter(self.mlp_model, two_step_stub, max_steps=3)
        agent.attribute(**self.mlp_batch1)
        u1 = agent.last_usage
        self.assertEqual(u1["llm_calls"], 2)
        self.assertEqual(u1["batch_size"], 1)
        self.assertEqual(u1["fallback_samples"], 0)
        self.assertEqual(u1["tool_calls"]["read_gradients"], 1)
        self.assertGreater(u1["prompt_tokens_est"], 0)
        self.assertGreater(u1["completion_tokens_est"], 0)
        self.assertEqual(
            u1["total_tokens_est"],
            u1["prompt_tokens_est"] + u1["completion_tokens_est"],
        )
        self.assertGreater(u1["wall_time_seconds"], 0.0)

        agent.attribute(**self.mlp_batch3)
        u2 = agent.last_usage
        self.assertEqual(u2["llm_calls"], 6)
        self.assertEqual(u2["batch_size"], 3)
        self.assertEqual(u2["tool_calls"]["read_gradients"], 3)
        self.assertEqual(len(agent.usage_history), 2)

    def test_fallback_priority_python_then_cached_mean_then_zeros(self) -> None:
        # Case A: "python" takes priority over "gradients" when max_steps expires
        py_code = """
import numpy as np

def analyze(context):
    return {
        "attributions": {
            k: np.full(s, 0.33, dtype=np.float32)
            for k, s in context["shapes"].items()
        }
    }
"""

        def never_final_py_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps({"action": "tool", "tool": "read_gradients"})
            return json.dumps(
                {"action": "tool", "tool": "run_python", "args": {"code": py_code}}
            )

        agent_py = LLMAgentInterpreter(
            self.mlp_model, never_final_py_stub, max_steps=2
        )
        with self.assertLogs("pyhealth.interpret.methods.llm_agent", level="WARNING"):
            out_py = agent_py.attribute(**self.mlp_batch1)
        self.assertEqual(agent_py.last_usage["fallback_samples"], 1)
        torch.testing.assert_close(
            out_py["labs"], torch.full_like(self.mlp_batch1["labs"].float(), 0.33)
        )

        # Case B: mean of cached "gradients" and "interpreter:*" when no "python"
        const_expert = _CustomConstantInterpreter(self.mlp_model, fill_value=1.0)

        def never_final_mean_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "call_interpreter",
                        "args": {"method": "const_one"},
                    }
                )
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "call_interpreter",
                    "args": {"method": "const_three"},
                }
            )

        const_three = _CustomConstantInterpreter(self.mlp_model, fill_value=3.0)
        agent_mean = LLMAgentInterpreter(
            self.mlp_model,
            never_final_mean_stub,
            interpreters={"const_one": const_expert, "const_three": const_three},
            max_steps=2,
        )
        out_mean = agent_mean.attribute(**self.mlp_batch1)
        torch.testing.assert_close(
            out_mean["labs"], torch.full_like(self.mlp_batch1["labs"].float(), 2.0)
        )

        # Case C: empty cache -> zeros matching input shapes
        agent_zero = LLMAgentInterpreter(
            self.mlp_model,
            lambda s, p: "not valid json",
            max_steps=1,
        )
        out_zero = agent_zero.attribute(**self.mlp_batch3)
        for key in self.mlp_model.feature_keys:
            self.assertEqual(out_zero[key].shape, self.mlp_batch3[key].shape)
            self.assertEqual(float(out_zero[key].abs().sum().item()), 0.0)

    def test_malformed_tool_arguments_and_final_payloads_do_not_abort_attribute(
        self,
    ) -> None:
        observed_errors: list[dict[str, Any]] = []
        bad_actions = [
            {
                "action": "tool",
                "tool": "perturb_inputs",
                "args": {
                    "feature": "labs",
                    "indices": [0],
                    "mode": "replace",
                    "value": "abc",
                },
            },
            {
                "action": "tool",
                "tool": "perturb_inputs",
                "args": {
                    "feature": "labs",
                    "indices": [0],
                    "mode": "scale",
                    "scale": "not_a_float",
                },
            },
            {
                "action": "tool",
                "tool": "perturb_inputs",
                "args": {
                    "feature": "conditions",
                    "indices": [0],
                    "mode": "baseline",
                    "value": True,
                },
            },
            {
                "action": "tool",
                "tool": "perturb_inputs",
                "args": {"perturbations": []},
            },
            {
                "action": "tool",
                "tool": "read_gradients",
                "args": {"features": "not_a_list"},
            },
            {
                "action": "tool",
                "tool": "read_gradients",
                "args": {"features": ["unknown_feat"]},
            },
            {
                "action": "tool",
                "tool": "read_gradients",
                "args": {"steps": 0},
            },
            {
                "action": "tool",
                "tool": "call_interpreter",
                "args": {"method": ""},
            },
            {
                "action": "tool",
                "tool": "run_python",
                "args": {"code": "   "},
            },
            {"action": "final", "attributions": {"labs": 0.5}},
            {
                "action": "final",
                "weights": {"gradients": "not_a_float"},
            },
        ]
        idx = {"i": 0}

        def adversarial_stub(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if state["history"]:
                observed_errors.append(state["history"][-1])
            step_i = idx["i"]
            idx["i"] += 1
            if step_i < len(bad_actions):
                return json.dumps(bad_actions[step_i])
            return json.dumps(
                {
                    "action": "final",
                    "attributions": {"conditions": {"0": 0.4}, "labs": {"0": 0.8}},
                }
            )

        agent = LLMAgentInterpreter(
            self.mlp_model, adversarial_stub, max_steps=len(bad_actions) + 2
        )
        out = agent.attribute(**self.mlp_batch1)
        self.assertAlmostEqual(float(out["conditions"][0, 0].item()), 0.4, places=5)
        self.assertAlmostEqual(float(out["labs"][0, 0].item()), 0.8, places=5)
        self.assertEqual(len(observed_errors), len(bad_actions))
        for entry in observed_errors[:-2]:
            self.assertFalse(entry["observation"]["ok"])
        self.assertIn("FinalAttributionError", observed_errors[-2]["error"])
        self.assertIn("shape", observed_errors[-2]["error"])
        self.assertIn("FinalAttributionError", observed_errors[-1]["error"])

        # Double RuntimeError during perturbation forward returns ModelForwardError
        class _BrokenPerturbModel(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.feature_keys = ["codes"]
                self.w = nn.Parameter(torch.ones(1))
                self.calls = 0

            def forward(self, **kwargs: Any) -> dict[str, torch.Tensor]:
                self.calls += 1
                if self.calls > 1:
                    raise RuntimeError("pack_padded_sequence empty sequence")
                codes = kwargs["codes"]
                return {"logit": torch.ones((codes.shape[0], 1)) * self.w}

        broken_model = _BrokenPerturbModel()
        seen_obs: list[dict[str, Any]] = []

        def perturb_then_final(system: str, prompt: str) -> str:
            del system
            state = json.loads(prompt)
            if not state["history"]:
                return json.dumps(
                    {
                        "action": "tool",
                        "tool": "perturb_inputs",
                        "args": {"feature": "codes", "indices": "all", "mode": "zero"},
                    }
                )
            seen_obs.append(state["history"][-1]["observation"])
            return json.dumps({"action": "final", "attributions": {"codes": [0.2, 0.1]}})

        agent_broken = LLMAgentInterpreter(
            broken_model,  # type: ignore[arg-type]
            perturb_then_final,
            use_embeddings=False,
            max_steps=3,
        )
        out_broken = agent_broken.attribute(codes=torch.tensor([[2, 3]]))
        self.assertEqual(seen_obs[0]["error"], "ModelForwardError")
        self.assertAlmostEqual(float(out_broken["codes"][0, 0].item()), 0.2, places=5)

    def test_lazy_imports_do_not_load_autoimprove_eagerly(self) -> None:
        import os
        import subprocess
        import sys
        from pathlib import Path

        repo_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        env["PYTHONPATH"] = (
            f"{repo_root}{os.pathsep}{env['PYTHONPATH']}"
            if env.get("PYTHONPATH")
            else repo_root
        )
        check_script = (
            "import sys\n"
            "import pyhealth.models\n"
            "assert 'pyhealth.autoimprove' not in sys.modules, "
            "'pyhealth.models eagerly loaded pyhealth.autoimprove'\n"
            "import pyhealth.interpret\n"
            "assert 'pyhealth.autoimprove' not in sys.modules, "
            "'pyhealth.interpret eagerly loaded pyhealth.autoimprove'\n"
            "import pyhealth.autoimprove\n"
            "assert 'pyhealth.autoimprove' in sys.modules\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", check_script],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr or proc.stdout)

    def test_inprocess_sandbox_harness_and_helper_branches(self) -> None:
        import numpy as np

        from pyhealth.autoimprove.utils.sandbox import ContractError
        from pyhealth.interpret.methods import llm_agent as mod

        # 1. _to_ipc_safe & _scalar_to_json
        self.assertEqual(mod._scalar_to_json(True), 1)
        self.assertEqual(mod._scalar_to_json(float("nan")), 0.0)
        self.assertEqual(mod._to_ipc_safe(np.float32(1.5)), 1.5)
        self.assertTrue(
            np.allclose(
                mod._to_ipc_safe(torch.tensor([1.0, 2.0])),
                np.array([1.0, 2.0]),
            )
        )
        obj_arr = np.empty(2, dtype=object)
        obj_arr[0], obj_arr[1] = "a", 3
        self.assertEqual(mod._to_ipc_safe(obj_arr), ["a", 3])
        self.assertEqual(mod._to_ipc_safe((1, {2, 3}))[0], 1)
        with self.assertRaises(ContractError):
            mod._to_ipc_safe({(1, 2): "bad_key"})
        with self.assertRaises(ContractError):
            mod._to_ipc_safe(object())

        # 2. _parse_index_spec & _coerce_numpy_shape
        self.assertEqual(mod._parse_index_spec([2], (5,)), 2)
        self.assertEqual(mod._parse_index_spec("(1, 2)", (3, 4)), (1, 2))
        with self.assertRaises(ValueError):
            mod._parse_index_spec([1, 2], (4,))
        with self.assertRaises(ValueError):
            mod._parse_index_spec([0, 9], (3, 4))
        with self.assertRaises(TypeError):
            mod._parse_index_spec({"bad": 1}, (4,))

        arr_sparse = mod._coerce_numpy_shape({"0,1": 2.5}, (2, 3), "x")
        self.assertAlmostEqual(float(arr_sparse[0, 1]), 2.5, places=5)
        arr_flat = mod._coerce_numpy_shape({"2": -1.0}, (4,), "x")
        self.assertAlmostEqual(float(arr_flat[2]), -1.0, places=5)
        arr_t = mod._coerce_numpy_shape(torch.ones((1, 3)), (3,), "x")
        self.assertEqual(arr_t.shape, (3,))
        with self.assertRaises(ContractError):
            mod._coerce_numpy_shape({"9": 1.0}, (3,), "x")
        with self.assertRaises(ContractError):
            mod._coerce_numpy_shape(["bad_float"], (1,), "x")
        with self.assertRaises(ContractError):
            mod._coerce_numpy_shape([1.0, 2.0], (3,), "x")

        # 3. _run_agent_python branches
        payload = {"context": {"shapes": {"labs": (3,), "grid": (2, 2)}}}
        self.assertEqual(
            mod._run_agent_python({"analyze": lambda ctx: None}, payload),
            {"attributions": None, "result": None},
        )
        direct_out = mod._run_agent_python(
            {"analyze": lambda ctx: {"labs": [0.1, 0.2, 0.3]}}, payload
        )
        self.assertEqual(direct_out["attributions"]["labs"].shape, (3,))
        meta_only = mod._run_agent_python(
            {"analyze": lambda ctx: {"note": "summary_only"}}, payload
        )
        self.assertIsNone(meta_only["attributions"])
        self.assertEqual(meta_only["result"], {"note": "summary_only"})
        mixed_out = mod._run_agent_python(
            {
                "analyze": lambda ctx: {
                    "attributions": {"grid": {"1,1": 0.75}},
                    "score": 1.0,
                }
            },
            payload,
        )
        self.assertAlmostEqual(float(mixed_out["attributions"]["grid"][1, 1]), 0.75)
        self.assertEqual(mixed_out["result"], {"score": 1.0})
        for bad_ns in (
            {},
            {"analyze": lambda ctx: [1, 2]},
            {"analyze": lambda ctx: {"attributions": "bad"}},
            {"analyze": lambda ctx: {"attributions": {"unknown": [1.0]}}},
        ):
            with self.assertRaises(ContractError):
                mod._run_agent_python(bad_ns, payload)

        # 4. _extract_json_object & _reshape_to_sample edge branches
        self.assertEqual(mod._estimate_tokens(""), 0)
        with self.assertRaises(ValueError):
            mod._extract_json_object("   ")
        self.assertEqual(
            mod._extract_json_object("prefix text {\"a\": 1} trailing"),
            {"a": 1},
        )
        squeezed = LLMAgentInterpreter._reshape_to_sample(torch.ones((1, 4)), (4,))
        self.assertEqual(squeezed.shape, (4,))
        flat = LLMAgentInterpreter._reshape_to_sample(torch.arange(6), (3, 2))
        self.assertEqual(flat.tolist(), [[0, 1], [2, 3], [4, 5]])
        for malformed in (torch.tensor(1.0), torch.ones(3), torch.ones(3, 1)):
            with self.assertRaisesRegex(ValueError, "shape"):
                LLMAgentInterpreter._reshape_to_sample(malformed, (3, 2))
        with self.assertRaises(ValueError):
            LLMAgentInterpreter._reshape_to_sample(torch.ones((2, 3)), (4, 5))


if __name__ == "__main__":
    unittest.main()
