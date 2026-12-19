# Author: Junwei He
# Description: Runnable synthetic EHR example comparing LLMAgentInterpreter with IG and RandomBaseline.

"""Synthetic planted-feature EHR benchmark for LLMAgentInterpreter.

Trains a compact PyHealth ``MLP`` on a synthetic mixed-modality EHR dataset
with a known planted signal (code ``"cond_risk"`` in ``conditions`` and lab
channel ``0`` in ``labs``), runs :class:`LLMAgentInterpreter` with a
deterministic scripted probing policy (``make_probing_stub_llm``) alongside
:class:`IntegratedGradients` and :class:`RandomBaseline`, and reports
``comprehensiveness``, ``sufficiency``, tool-call counts, estimated tokens,
and wall-clock time.

Note:
    ``make_probing_stub_llm`` is a scripted offline policy (not a real LLM)
    that reads the model's own leave-one-out ``logit_drop`` tool observations
    and returns them as attributions. This example demonstrates the multi-turn
    tool-calling mechanics of :class:`LLMAgentInterpreter` without requiring
    API keys, rather than evaluating real LLM reasoning quality.

Usage:
    python examples/interpretability/llm_agent_interpret_synthetic.py
"""

from __future__ import annotations

import json
import random
import time
from typing import Any

import torch

from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.interpret.methods import (
    IntegratedGradients,
    LLMAgentInterpreter,
    RandomBaseline,
)
from pyhealth.metrics.interpretability import (
    evaluate_attribution,
    threshold_sample_filter,
)
from pyhealth.models import MLP
from pyhealth.trainer import Trainer


def build_synthetic_ehr_datasets(
    n_train: int = 240, n_eval: int = 24, seed: int = 42
):
    """Create synthetic mixed-modality EHR train/eval datasets with planted signals."""
    rng = random.Random(seed)
    all_samples: list[dict[str, Any]] = []
    total = n_train + n_eval

    for i in range(total):
        codes = rng.sample([f"cond_{k}" for k in range(24)], 5)
        labs = [round(rng.uniform(-0.4, 0.4), 3) for _ in range(4)]
        label = i % 2
        if label == 1:
            codes[rng.randrange(5)] = "cond_risk"
            labs[0] = round(rng.uniform(2.5, 3.5), 3)
        all_samples.append(
            {
                "patient_id": f"patient_{i}",
                "visit_id": f"visit_{i}",
                "conditions": codes,
                "labs": labs,
                "label": label,
            }
        )

    schema = ({"conditions": "sequence", "labs": "tensor"}, {"label": "binary"})
    train_ds = create_sample_dataset(
        samples=all_samples[:n_train],
        input_schema=schema[0],
        output_schema=schema[1],
        dataset_name="synthetic_planted_ehr",
    )
    eval_ds = create_sample_dataset(
        samples=all_samples[n_train:],
        input_schema=schema[0],
        output_schema=schema[1],
        dataset_name="synthetic_planted_ehr",
        input_processors=train_ds.input_processors,
        output_processors=train_ds.output_processors,
    )
    return train_ds, eval_ds


def make_probing_stub_llm():
    """Return a deterministic 3-turn LLM stub using gradients + input perturbations."""

    def stub_llm(system: str, prompt: str) -> str:
        del system
        state = json.loads(prompt)
        history = state["history"]

        # Step 1: read embedding & continuous input gradients.
        if not history:
            return json.dumps(
                {"action": "tool", "tool": "read_gradients", "args": {"steps": 4}}
            )

        # Step 2: probe every active coordinate via batched perturbations.
        if len(history) == 1:
            perturbations: list[dict[str, Any]] = []
            for feat_key, meta in state["features"].items():
                for entry in meta["entries"]:
                    perturbations.append(
                        {
                            "feature": feat_key,
                            "indices": [entry["index"]],
                            "mode": "zero",
                        }
                    )
            return json.dumps(
                {
                    "action": "tool",
                    "tool": "perturb_inputs",
                    "args": {"perturbations": perturbations},
                }
            )

        # Step 3: assign exact measured counterfactual logit drops on top of gradients.
        pert_obs = history[1]["observation"]
        adjustments: dict[str, dict[str, float]] = {"conditions": {}, "labs": {}}
        for item in pert_obs.get("results", []):
            feat = item["feature"]
            idx = item["indices"][0]
            adjustments[feat][str(idx)] = float(item["logit_drop"])

        return json.dumps(
            {
                "action": "final",
                "use_cached": "gradients",
                "adjustments": adjustments,
            }
        )

    return stub_llm


def main() -> None:
    random.seed(42)
    torch.manual_seed(42)

    train_ds, eval_ds = build_synthetic_ehr_datasets()
    train_loader = get_dataloader(train_ds, batch_size=32, shuffle=True)
    eval_loader = get_dataloader(eval_ds, batch_size=8, shuffle=False)

    model = MLP(dataset=train_ds, embedding_dim=32, hidden_dim=32)
    Trainer(model=model, enable_logging=False).train(
        train_dataloader=train_loader,
        epochs=6,
    )
    model.eval()

    agent = LLMAgentInterpreter(model, make_probing_stub_llm(), max_steps=4)
    methods = {
        "random_baseline": RandomBaseline(model, random_seed=42),
        "integrated_gradients": IntegratedGradients(model, steps=16),
        "leave-one-out oracle": agent,
    }

    rows: list[tuple[str, float, float, float]] = []
    for name, method in methods.items():
        t0 = time.perf_counter()
        scores = evaluate_attribution(
            model,
            eval_loader,
            method,
            metrics=["comprehensiveness", "sufficiency"],
            percentages=[10, 20, 50],
            sample_filter=threshold_sample_filter(0.5),
        )
        elapsed = time.perf_counter() - t0
        rows.append(
            (
                name,
                scores["comprehensiveness"],
                scores["sufficiency"],
                elapsed,
            )
        )

    print("\nSynthetic Planted-Signal Faithfulness Summary")
    print("-" * 72)
    print(
        f"{'Method':<24} {'Comp (higher)':>14} {'Suff (lower)':>14} {'Wall (s)':>12}"
    )
    print("-" * 72)
    for name, comp, suff, elapsed in rows:
        print(f"{name:<24} {comp:>14.4f} {suff:>14.4f} {elapsed:>12.3f}")
    print("-" * 72)

    print("The scripted oracle reuses the model's logit drops to demonstrate tool use.")

    total_llm_calls = sum(u["llm_calls"] for u in agent.usage_history)
    total_tokens = sum(u["total_tokens_est"] for u in agent.usage_history)
    agg_tools: dict[str, int] = {}
    for u in agent.usage_history:
        for t_name, cnt in u["tool_calls"].items():
            agg_tools[t_name] = agg_tools.get(t_name, 0) + cnt
    print(
        f"Scripted oracle telemetry across {len(agent.usage_history)} batches: "
        f"llm_calls={total_llm_calls}, tool_calls={agg_tools}, "
        f"total_tokens_est={total_tokens}"
    )


if __name__ == "__main__":
    main()
