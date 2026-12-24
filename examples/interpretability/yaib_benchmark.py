# Author: Vlad Voropaev
"""Synthetic-only YAIB evaluation harness for RQ2 (BTY-89).

Run from the repository root with python -m examples.interpretability.yaib_benchmark
See YAIB.md for the experimental protocol and the limits of these checks.
"""

import argparse
import hashlib
import json
import platform
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from pyhealth.benchmarks.planted_signal import (
    PLANTED_SIGNAL_PERCENTAGES,
    PLANTED_SIGNAL_SEEDS,
    build_interpreter,
)
from pyhealth.interpret.methods.llm_agent import LLMAgentInterpreter
from pyhealth.metrics.interpretability.feature_recovery import _unwrap_value_tensor
from pyhealth.models import StageNet

from .yaib_evaluation import budget_counts, eligible, kidney_scores, mortality_scores
from .yaib_synthetic import DEFAULT_SPLIT, TASKS, prepare, synthetic_patient

METHODS = (
    "random",
    "input_x_gradient",
    "ig",
    "deeplift",
    "gim",
    "ig_gim",
    "avg_ensemble",
    "shap",
    "lime",
    "scripted_agent",
)


COMPARISON_METHODS = (*METHODS, "crh_ensemble", "var_ensemble")
SPLITS = {"synthetic-v1": DEFAULT_SPLIT, "comparison-1908": (0.7, 0.15, 0.15)}


def comparison_spec(method, seed):
    """Apply #1908 baseline settings, retaining the two offline controls."""
    params = {
        "random": {"random_seed": seed},
        "ig": {"steps": 32},
        "ig_gim": {"steps": 32},
        "shap": {
            "random_seed": seed,
            "n_background_samples": 32,
            "max_coalitions": 256,
        },
        "lime": {"random_seed": seed, "n_samples": 200},
    }
    ensembles = {
        "avg_ensemble": "AvgEnsemble",
        "crh_ensemble": "CrhEnsemble",
        "var_ensemble": "VarEnsemble",
    }
    if method in ensembles:
        experts = [comparison_spec(k, seed) for k in ("ig", "deeplift", "gim")]
        return {
            "id": method,
            "target": "pyhealth.interpret.methods." + ensembles[method],
            "params": {
                "experts": experts,
                **({"n_iter": 20} if method == "crh_ensemble" else {}),
            },
        }
    if method in params:
        return {"id": method, "params": params[method]}
    return method


def gradient_script(system: str, prompt: str) -> str:
    """Exercise the real agent loop without credentials, inference or generated code."""
    state = json.loads(prompt)
    if not state["history"]:
        return json.dumps(
            {"action": "tool", "tool": "read_gradients", "args": {"steps": 1}}
        )
    step = state["history"][-1]
    if (
        step["tool"] != "read_gradients"
        or not step["observation"]["ok"]
        or "gradients" not in state["cached_attributions"]
    ):
        raise RuntimeError("No successful gradient observation")
    return json.dumps({"action": "final", "use_cached": "gradients"})


def attribute(model, inputs, method, seed):
    """Collect attribution-only costs; fail rather than score an agent fallback."""
    if method == "scripted_agent":
        interpreter = LLMAgentInterpreter(
            model, gradient_script, tools=("read_gradients",), max_steps=2
        )
    else:
        interpreter = build_interpreter(method, model)
    torch.manual_seed(seed)
    features = {
        k: tuple(t.clone() for t in v) if isinstance(v, tuple) else v.clone()
        for k, v in inputs.items()
    }
    start = time.perf_counter()
    attrs = interpreter.attribute(**features)
    cost = {"seconds": time.perf_counter() - start}
    if isinstance(interpreter, LLMAgentInterpreter):
        usage = interpreter.last_usage
        key = next(iter(inputs))
        n = len(_unwrap_value_tensor(inputs[key], model.dataset.input_processors[key]))
        if (
            usage["fallback_samples"]
            or usage["llm_calls"] != 2 * n
            or usage["tool_calls"]["read_gradients"] != n
        ):
            raise RuntimeError("Incomplete scripted agent trace")
        cost.update(
            scripted_calls=usage["llm_calls"],
            gradient_calls=usage["tool_calls"]["read_gradients"],
            prompt_tokens_est=usage["prompt_tokens_est"],
            completion_tokens_est=usage["completion_tokens_est"],
            fallback_samples=usage["fallback_samples"],
        )
    return attrs, cost


def checkpoint(model):
    """Fingerprint weights and buffers, not the dataset or patient identifiers."""
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


@torch.random.fork_rng(devices=[])
def run_seed(
    samples,
    label,
    seed,
    methods=None,
    percentages=PLANTED_SIGNAL_PERCENTAGES,
    *,
    view="bridge",
    protocol="synthetic-v1",
):
    """Run every interpreter on one held-out batch and a shared CPU checkpoint."""
    comparison = protocol == "comparison-1908"
    if methods is None:
        methods = COMPARISON_METHODS if comparison else METHODS
    dataset, train, x, y, parts = prepare(
        samples, label, seed, view=view, ratios=SPLITS[protocol]
    )
    torch.manual_seed(seed)
    model = StageNet(dataset, embedding_dim=8, chunk_size=4, levels=2, conv_size=3)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3):
        optimizer.zero_grad()
        model(**train)["loss"].backward()
        optimizer.step()
    return {
        "seed": seed,
        "split_sizes": dict(
            zip(("train", "validation", "test"), map(len, parts), strict=True)
        ),
        **evaluate_checkpoint(
            model, x, y, seed, methods, percentages, comparison=comparison
        ),
    }


def evaluate_checkpoint(
    model,
    x,
    y,
    seed,
    methods=METHODS,
    percentages=PLANTED_SIGNAL_PERCENTAGES,
    *,
    comparison=False,
):
    """Score a fitted model on aligned dense inputs; only features go to interpreters."""
    label = model.label_key
    if label not in TASKS:
        raise ValueError("Expected a YAIB mortality or creatinine checkpoint")
    if set(x) != set(model.feature_keys):
        raise ValueError(
            "Expected only model features; never pass labels to interpreters"
        )
    model.eval()
    frozen = checkpoint(model)
    with torch.no_grad():
        pred = model(**x)["y_prob"]
        if (
            pred.shape != y.shape
            or pred.numel() != len(y)
            or not torch.isfinite(pred).all()
            or not torch.isfinite(y).all()
        ):
            raise ValueError("Expected one finite prediction and target per stay")
        (actual,), (estimate,) = model.label_processor.to_numpy(y, pred)
    if label == "mortality":
        predictive = {"accuracy": float(np.mean((estimate >= 0.5) == actual))}
    else:
        predictive = {"mae_mg_dl": float(np.mean(np.abs(estimate - actual)))}

    results = {}
    for method in methods:
        spec = comparison_spec(method, seed) if comparison else method
        attrs, cost = attribute(model, x, spec, seed)
        if model.training or checkpoint(model) != frozen:
            raise RuntimeError("Interpreter changed the shared checkpoint")
        if not results:
            counts = budget_counts(
                eligible(x, attrs, model.dataset.input_processors), percentages
            )
        if label == "mortality":
            scores = mortality_scores(model, x, attrs, percentages)
        else:
            scores = kidney_scores(model, x, y, attrs, percentages)
        results[method] = {"cost": cost, "by_percentage": scores}
    if not results:
        raise ValueError("Expected at least one interpreter")
    return {
        "budget_counts": counts,
        "checkpoint_sha256": frozen,
        "predictive": predictive,
        "methods": results,
    }


def main():
    """Emit only per-seed aggregates, never inputs, predictions or agent traces."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("leaderboard/research/rq2"))
    parser.add_argument("--view", choices=("bridge", "dense"), default="bridge")
    parser.add_argument("--protocol", choices=tuple(SPLITS), default="synthetic-v1")
    args = parser.parse_args()
    command = "python -m examples.interpretability.yaib_benchmark"
    folder = "synthetic_yaib"
    if args.view != "bridge":
        folder += "_" + args.view
        command += " --view " + args.view
    if args.protocol != "synthetic-v1":
        folder += "_" + args.protocol
        command += " --protocol " + args.protocol
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "pyhealth", "examples/interpretability"],
        text=True,
    )
    if dirty:
        revision += "-dirty"
    torch.set_num_threads(1)
    cohort = [synthetic_patient(i) for i in range(16)]
    for label, cls in TASKS.items():
        task = cls()
        samples = []
        for patient in cohort:
            (sample,) = task(patient)
            samples.append(sample)
        result = {
            "synthetic_only": True,
            "task": task.task_name,
            "model": "StageNet",
            "protocol": args.protocol,
            "view": args.view,
            "split_ratios": SPLITS[args.protocol],
            "regression_status": "provisional" if label == "creatinine" else None,
            "external_llm_calls": 0,
            "agent_policy": "scripted_read_gradients_steps_1_use_cached",
            "percentages": PLANTED_SIGNAL_PERCENTAGES,
            "budget": "observed_cells_per_input_key",
            "ablation": "zero_standardized_value",
            "command": command,
            "commit": revision,
            "torch": str(torch.__version__),
            "python": platform.python_version(),
            "device": "cpu",
            "numpy": np.__version__,
            "dynamic_grouped_by_hour": ["shap", "lime"],
            "runs": [
                run_seed(samples, label, seed, view=args.view, protocol=args.protocol)
                for seed in PLANTED_SIGNAL_SEEDS
            ],
        }
        output = args.output / folder / label / "stagenet" / "result.json"
        payload = json.dumps(result, indent=2, allow_nan=False) + "\n"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(payload, encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
