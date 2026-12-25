# Author: Zhaojie Chai
# Description: Model-level neuron simulation and planted-rule recovery for RQ2.

"""Offline RQ2 example for interpreting weights and neurons on synthetic data.

Run from the repository root with Python 3.12 or 3.13.

    python examples/interpretability/weights_and_neurons.py
    python -m pytest -q tests/core/test_rq2_weights_and_neurons.py

One deterministic ReLU network supplies weights, unlabeled calibration
statistics and held-out activations. Calibration uses magnitudes strictly
between 1 and 1.25. All 16 sign patterns are evaluated at unseen boundary
magnitudes (1 or 1.25). The feature and neuron indices are permuted.
Only two strings reach the trusted backend. No tools are exposed.

The analytic baseline decodes sparse weights. It should give zero simulation
error and recover both planted rules. In the mismatch control it follows the
classifier even though the classifier misses part of the planted rule.
These are wiring checks, with no clinical data, training or LLM results.
A separate diagnostic compares temporal hypotheses on supported layouts.
It makes no claims about the network's ability to process sequences.

Pass a trusted backend with the same (system, user) calling convention as
LLMAgentInterpreter to evaluate(). It receives no sample-level tools. This
limits the message contents, but does not sandbox a Python callable.
The planted indices are private to the evaluator. The wired indices define
the classifier independently so we can deliberately mis-specify it.
"""

from __future__ import annotations

import json
import math
import random
import statistics
from collections.abc import Callable
from itertools import product
from typing import NamedTuple

_WIDTH = 4
_SYSTEM = (
    "Each of the four anonymous input features has magnitude in [1, 1.25]. "
    "Presence means positive. "
    "Rows are ReLU neuron weights with no bias. The linear readout "
    "includes its bias last. The prediction is positive "
    "above zero. Mean and std summarize hidden units in row order. "
    "Reply with one JSON object with exactly descriptions and rule. "
    'Give four descriptions in order, each either {"feature": j, "gain": g} for '
    'g * max(0, input[j]) or {"constant": c} for a fixed prediction. '
    'Rule has kind and features (a list). Use "single" with one index or '
    '"both" with two distinct indices requiring joint presence. '
    "Indices are integers 0 to 3. "
    "Use finite parameters of magnitude at most 16. No extra keys or code. "
    "Limit replies to 2048 UTF-8 bytes."
)
_Row = tuple[float, ...]


class _Model(NamedTuple):
    hidden: tuple[_Row, ...]
    output: _Row

    def activations(self, x: _Row) -> _Row:
        """Apply the actual dense forward pass to one anonymous input."""
        return tuple(max(0.0, _dot(row, x)) for row in self.hidden)

    def predict(self, activation: _Row) -> bool:
        """Apply the same readout that is shown to the backend."""
        return _dot(self.output, activation + (1.0,)) > 0


class _Proposal(NamedTuple):
    descriptions: tuple[tuple[int | None, float], ...]
    features: tuple[int, ...]


def _dot(weights: _Row, x: _Row) -> float:
    return math.fsum(w * v for w, v in zip(weights, x, strict=True))


def _features(indices: tuple[int, ...]) -> tuple[int, ...]:
    if (
        not 1 <= len(indices) <= 2
        or any(type(i) is not int or not 0 <= i < _WIDTH for i in indices)
        or len(set(indices)) != len(indices)
    ):
        raise ValueError("Invalid feature indices")
    return tuple(sorted(indices))


def _build(wired: tuple[int, ...], seed: int) -> tuple[_Model, tuple[int, ...]]:
    """Randomize both axes independently of the private signal selection."""
    rng = random.Random(f"layout:{seed}")
    order = tuple(rng.sample(range(_WIDTH), _WIDTH))
    units = rng.sample(range(_WIDTH), _WIDTH)
    hidden, output = [], []
    for gain, source in enumerate(units, 1):
        hidden.append(tuple(float(gain) if j == source else 0.0 for j in order))
        output.append(1.0 / gain if source in wired else 0.0)
    # Magnitudes in [1, 1.25] separate one active signal from two.
    output.append(0.5 - len(wired))
    return _Model(tuple(hidden), tuple(output)), order


def _calibration(seed: int) -> tuple[_Row, ...]:
    """Draw unlabeled inputs independently in anonymous coordinates."""
    rng = random.Random(f"calibration:{seed}")
    return tuple(
        tuple(rng.choice((-1, 1)) * rng.uniform(1.01, 1.24) for _ in range(_WIDTH))
        for _ in range(32)
    )


def _holdout(seed: int) -> tuple[_Row, ...]:
    """Cover every sign configuration once in private coordinates."""
    rng = random.Random(f"evaluation:{seed}")
    return tuple(
        tuple(s * rng.choice((1.0, 1.25)) for s in signs)
        for signs in product((-1, 1), repeat=_WIDTH)
    )


def _message(model: _Model, calibration: tuple[_Row, ...]) -> str:
    # Evaluation uses only the two endpoints. Reject overlap before any call.
    if len(calibration) != 32 or any(
        len(row) != _WIDTH or not all(1 < abs(v) < 1.25 for v in row)
        for row in calibration
    ):
        raise ValueError("Overlapping or invalid calibration data")
    columns = tuple(zip(*(model.activations(x) for x in calibration), strict=True))
    data = {
        "weights": {"hidden": model.hidden, "output": model.output},
        "mean": [statistics.fmean(col) for col in columns],
        "std": [statistics.pstdev(col) for col in columns],
    }
    return json.dumps(data, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _unique(pairs: list) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("Duplicate key")
    return obj


def _number(x: object) -> float:
    if type(x) not in (int, float) or not -16 <= x <= 16:
        raise ValueError("Invalid parameter")
    return float(x)


def _freeze(reply: str) -> _Proposal:
    """Validate bounded JSON and copy every accepted value into immutable tuples."""
    if type(reply) is not str or len(reply) > 2048 or len(reply.encode()) > 2048:
        raise ValueError("Invalid reply")
    try:
        doc = json.loads(reply, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        raise ValueError("Invalid JSON") from None
    if type(doc) is not dict or set(doc) != {"descriptions", "rule"}:
        raise ValueError("Unexpected response fields")
    units, rule = doc["descriptions"], doc["rule"]
    if type(units) is not list or len(units) != _WIDTH:
        raise ValueError("Expected four descriptions")
    frozen = []
    for item in units:
        if type(item) is dict and set(item) == {"constant"}:
            frozen.append((None, _number(item["constant"])))
        elif type(item) is dict and set(item) == {"feature", "gain"}:
            (j,) = _features((item["feature"],))
            frozen.append((j, _number(item["gain"])))
        else:
            raise ValueError("Invalid description")
    if type(rule) is not dict or set(rule) != {"kind", "features"}:
        raise ValueError("Invalid rule")
    if type(rule["features"]) is not list:
        raise ValueError("Expected feature list")
    indices = _features(tuple(rule["features"]))
    if rule["kind"] != ("single" if len(indices) == 1 else "both"):
        raise ValueError("Invalid rule kind or arity")
    return _Proposal(tuple(frozen), indices)


def decode_weights(system: str, user: str) -> str:
    """Decode the example by counting positive readout connections.

    This baseline assumes the standard threshold. Changing just the bias can
    leave its rule unchanged even when the network starts behaving differently.

    Args:
        system: Static output contract.
        user: Serialized weights and unlabeled activation statistics.

    Returns:
        A JSON hypothesis for one presence or conjunction detector.
    """
    weights = json.loads(user)["weights"]
    descriptions, active = [], []
    for row, w in zip(weights["hidden"], weights["output"][:-1], strict=True):
        j = row.index(max(row))
        descriptions.append({"feature": j, "gain": row[j]})
        if w > 0:
            active.append(j)
    kind = "single" if len(active) == 1 else "both"
    return json.dumps(
        {"descriptions": descriptions, "rule": {"kind": kind, "features": active}}
    )


def _score(
    model: _Model,
    order: tuple[int, ...],
    proposal: _Proposal,
    planted: tuple[int, ...],
    rows: tuple[_Row, ...],
) -> dict:
    """Keep description fidelity, rule recovery and task performance separate."""
    errors = [[] for _ in proposal.descriptions]
    truth, behavior, guesses = [], [], []
    for row in rows:
        x = tuple(row[j] for j in order)
        activations = model.activations(x)
        for k, (column, value) in enumerate(proposal.descriptions):
            estimate = value if column is None else value * max(0.0, x[column])
            errors[k].append(abs(estimate - activations[k]))
        truth.append(all(row[i] > 0 for i in planted))
        behavior.append(model.predict(activations))
        guesses.append(all(x[i] > 0 for i in proposal.features))

    def agreement(a: list[bool], b: list[bool]) -> float:
        return statistics.fmean(i == j for i, j in zip(a, b, strict=True))

    selected = tuple(sorted(order[i] for i in proposal.features))
    return {
        "n": len(rows),
        "simulation_mae": [statistics.fmean(unit) for unit in errors],
        "rule_recovered": selected == planted and guesses == truth,
        "rule_accuracy": agreement(guesses, truth),
        "model_accuracy": agreement(behavior, truth),
        "rule_model_agreement": agreement(guesses, behavior),
    }


def evaluate(
    backend: Callable[[str, str], str],
    *,
    wired: tuple[int, ...],
    planted: tuple[int, ...],
    seed: int = 42,
    holdout_seed: int = 7,
) -> dict:
    """Evaluate one trusted backend once with no feedback or sample access.

    Args:
        backend: Callable receiving the static grammar and public JSON only.
        wired: Private indices controlling the synthetic classifier.
        planted: Private signal indices for task labels.
        seed: Controls coordinate permutations and independent calibration draws.
        holdout_seed: Controls held-out magnitudes only.

    Returns:
        Aggregate simulation, rule and classifier metrics on all 16 sign patterns.
    """
    model, order = _build(_features(wired), seed)
    target = _features(planted)
    calibration = _calibration(seed)
    proposal = _freeze(backend(_SYSTEM, _message(model, calibration)))
    rows = _holdout(holdout_seed)
    if len(rows) != 16 or any(
        len(row) != _WIDTH or not all(abs(v) in (1.0, 1.25) for v in row)
        for row in rows
    ):
        raise ValueError("Invalid evaluation panel")
    if len({tuple(v > 0 for v in row) for row in rows}) != 16:
        raise ValueError("Incomplete sign coverage")
    return _score(model, order, proposal, target, rows)


def temporal_diagnostic() -> dict:
    """Compare three reference hypotheses on the proposed BTY-87 support.

    In the temporal branch of PyHealth PR #1903 (ea66d313560d), every
    positive begins with A. Collapse noise tokens to dots and count each
    possible layout once, independent of its sampling probability.

    Returns:
        Errors on supported layouts and *predictions* on unlabeled shifts.
        These are protocol controls, separate from the network experiment.
    """
    supported = []
    shifted = []
    for n in range(8, 15):
        supported.extend([("." * n, False), ("A" + "." * (n - 1), False)])
        for j in range(1, n):
            middle, tail = "." * (j - 1), "." * (n - j - 1)
            supported.extend(
                [
                    ("A" + middle + "B" + tail, True),
                    ("B" + middle + "A" + tail, False),
                    ("." + middle + "B" + tail, False),
                ]
            )
            for i in range(1, j):
                shifted.append("." * i + "A" + "." * (j - i - 1) + "B" + tail)

    hypotheses = {
        "before": lambda s: 0 <= s.find("A") < s.find("B"),
        "first_then": lambda s: s.startswith("A") and "B" in s[1:],
        "both": lambda s: "A" in s and "B" in s,
    }
    return {
        "supported": {
            "n": len(supported),
            "errors": {
                name: sum(predict(s) != label for s, label in supported)
                for name, predict in hypotheses.items()
            },
        },
        "shifted_unlabeled": {
            "n": len(shifted),
            "positive_predictions": {
                name: sum(predict(s) for s in shifted)
                for name, predict in hypotheses.items()
            },
        },
    }


if __name__ == "__main__":
    cases = {
        "single": ((2,), (2,)),
        "both": ((0, 3), (0, 3)),
        "mismatch": ((0,), (0, 3)),
    }
    results = {
        name: evaluate(decode_weights, wired=wired, planted=target)
        for name, (wired, target) in cases.items()
    }
    results["temporal_diagnostic"] = temporal_diagnostic()
    print(json.dumps(results, indent=2))
