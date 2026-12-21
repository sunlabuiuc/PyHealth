# Author: Zhaojie Chai
# Description: Fit matched RQ2 networks and score frozen neuron descriptions.

"""Model-level RQ2 controls on fixed synthetic cohorts with three training seeds.

Use python -m examples.interpretability.planted_neurons export --root RUN
then score REPLIES --root RUN. Only the contents of public_inputs/*.json and SYSTEM
belong on the interpreter side. Keep the private manifest on the host.
The middle split is calibration only. No sample attribution or clinical data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import NamedTuple

import torch
from pyhealth.datasets.splitter import PatientSplit
from pyhealth.tasks.planted_signal import (
    _build_records,
    _opaque_vocab,
    _validate_generator_args,
)
from torch import nn

from examples.interpretability.weights_and_neurons import _number, _unique

DATA_SEED, SIZE, VOCAB, HIDDEN, WIDTH = 42, 200, 32, 8, 34
RUN_SEEDS = (42, 1337, 2024)
TASKS = ("single", "conjunctive")
SYSTEM = (
    "Inputs are 34 anonymous binary features indexed 0 to 33. Each hidden "
    "row is an affine ReLU unit and output is the linear readout. Last "
    "entry of each row is its bias. Mean and std summarize unlabeled units. "
    "Return only JSON with keys descriptions and rule. Give eight descriptions "
    "in hidden row order. Each has feature (integer), absent and present "
    "(predicted activation when the feature is 0 and 1, finite in [-16,16]). "
    "Rule has kind and features. Guess single with one index or both with "
    "two distinct indices requiring joint presence. No other keys or code."
)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class Cohort:
    """Own the raw source. Return projections with no shared dataset handles."""

    def __init__(self, task, seed):
        if task not in TASKS or seed not in RUN_SEEDS:
            raise ValueError("Unknown run")
        ids = {f"patient_{i:04d}": [i] for i in range(SIZE)}
        parts = PatientSplit((0.7, 0.15, 0.15), seed=seed).split_indices(ids)
        parts = [tuple(map(int, part)) for part in parts]
        if [len(p) for p in parts] != [140, 30, 30] or sorted(
            i for p in parts for i in p
        ) != list(range(SIZE)):
            raise ValueError("Invalid or overlapping ID split")
        self.__parts = dict(zip(("train", "calibration", "test"), parts, strict=True))
        args = _validate_generator_args(task, SIZE, (8, 14), VOCAB, DATA_SEED)
        self.split_hash = digest(json.dumps(parts))
        self.__records = _build_records(*args)
        self.__steps = iter(("train", "calibration", "freeze", "test"))
        self.__failed = False
        self.events = []

    def _enter(self, step):
        if self.__failed or next(self.__steps, None) != step:
            self.__failed = True
            self.events.append("blocked:" + step)
            raise RuntimeError("Forbidden partition access or reuse")

    def read(self, part):
        """Reject early reads before touching the backing list, even on retry."""
        if part not in self.__parts:
            raise ValueError("Unknown partition")
        self._enter(part)
        result = []
        for i in self.__parts[part]:
            row = self.__records[i]
            if row["patient_id"] != f"patient_{i:04d}":
                self.__failed = True
                raise ValueError("Inconsistent patient index")
            y = None if part == "calibration" else row["label"]
            result.append((i, tuple(row["codes"]), y))
        self.events.append(part)
        return tuple(result)


def _vocabulary(train, seed):
    vocab = sorted({c for _, codes, _ in train for c in codes})
    if len(vocab) not in (WIDTH - 1, WIDTH):
        raise ValueError("Unexpected training vocabulary")
    # A constant zero column would reveal the smaller vocabulary. Fill any
    # missing slot with a varying, label-independent sample-level distractor.
    if len(vocab) < WIDTH:
        vocab.append(None)
    random.Random(seed).shuffle(vocab)
    return vocab


def _inputs(rows, vocab):
    def vector(i, codes):
        noise = random.Random(f"noise:{DATA_SEED}:{i}").random() < 0.28
        return [float(noise if c is None else c in codes) for c in vocab]

    return torch.tensor(
        [vector(i, codes) for i, codes, _ in rows], dtype=torch.float64, device="cpu"
    )


def _fit(train, vocab, seed):
    """Fit a single CPU network without calibration or test handles."""
    x = _inputs(train, vocab)
    y = x.new_tensor([y for _, _, y in train])
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        net = nn.Sequential(
            nn.Linear(len(vocab), HIDDEN, device="cpu"),
            nn.ReLU(),
            nn.Linear(HIDDEN, 1, device="cpu"),
        ).to(dtype=x.dtype)
    loss_fn = nn.BCEWithLogitsLoss()
    initial = loss_fn(net(x).flatten(), y).item()
    for _ in range(160):
        net.zero_grad(set_to_none=True)
        loss_fn(net(x).flatten(), y).backward()
        with torch.no_grad():
            for p in net.parameters():
                p.add_(p.grad, alpha=-0.25)
    net.eval().requires_grad_(False)
    return net, (initial, loss_fn(net(x).flatten(), y).item())


def _wire(obj):
    """Round-trip binary64 numbers with uniform field widths and key order."""
    if isinstance(obj, dict):
        pairs = (json.dumps(k) + ":" + _wire(obj[k]) for k in sorted(obj))
        return "{" + ",".join(pairs) + "}"
    if isinstance(obj, list):
        return "[" + ",".join(map(_wire, obj)) + "]"
    if type(obj) is not float or not math.isfinite(obj):
        raise ValueError("Expected finite weights and summaries")
    return format(obj, " .16e")


def _message(net, x):
    def rows(layer):
        return torch.cat((layer.weight, layer.bias[:, None]), dim=1).tolist()

    h = net[:2](x)
    data = {
        "weights": {"hidden": rows(net[0]), "output": rows(net[2])[0]},
        "mean": h.mean(0).tolist(),
        "std": h.std(0, unbiased=False).tolist(),
    }
    return _wire(data)


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def export(root):
    """Produce one blinded input per model without reading any test record."""
    public = root / "public_inputs"
    if public.exists() or (root / "private_map.json").exists():
        raise FileExistsError("Use a fresh output directory")
    table, payloads = {}, {}
    for task in TASKS:
        for seed in RUN_SEEDS:
            start = time.perf_counter()
            cohort = Cohort(task, seed)
            train = cohort.read("train")
            vocab = _vocabulary(train, seed)
            net, loss = _fit(train, vocab, seed)
            cal = cohort.read("calibration")
            text = _message(net, _inputs(cal, vocab))
            key = digest(text)[:16]
            if key in table:
                raise ValueError("Repeated payload")
            payloads[key] = text
            table[key] = {
                "task": task,
                "seed": seed,
                "dataset_seed": DATA_SEED,
                "vocab": vocab,
                "split": cohort.split_hash,
                "training_bce": loss,
                "public_sha": digest(text),
                "fit_and_export_seconds": time.perf_counter() - start,
                "observed": cohort.events,
            }
    if len({len(text) for text in payloads.values()}) != 1:
        raise ValueError("Inconsistent payload size")
    root.mkdir(parents=True, exist_ok=True)
    dump(root / "private_map.json", table)
    (root / "system.txt").write_text(SYSTEM)
    public.mkdir()
    for key in sorted(payloads):
        (public / (key + ".json")).write_text(payloads[key])


class Proposal(NamedTuple):
    units: tuple[tuple[int, float, float], ...]
    features: tuple[int, ...]


class Attempt(NamedTuple):
    proposal: Proposal | None
    error: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    wall_seconds: float | None


def _freeze(raw):
    """Strict JSON only. Copy each hypothesis to immutable numeric tuples."""
    if type(raw) is not str or len(raw) > 4096 or len(raw.encode()) > 4096:
        raise ValueError("Response size or type")
    doc = json.loads(raw, object_pairs_hook=_unique)
    if type(doc) is not dict or set(doc) != {"descriptions", "rule"}:
        raise ValueError("Response fields")

    def feature(i):
        if type(i) is not int or not 0 <= i < WIDTH:
            raise ValueError("Feature index")
        return i

    rows, rule = doc["descriptions"], doc["rule"]
    if type(rows) is not list or len(rows) != HIDDEN:
        raise ValueError("Unit count")
    units = []
    for row in rows:
        if type(row) is not dict or set(row) != {"feature", "absent", "present"}:
            raise ValueError("Unit fields")
        units.append(
            (feature(row["feature"]), _number(row["absent"]), _number(row["present"]))
        )
    if type(rule) is not dict or set(rule) != {"kind", "features"}:
        raise ValueError("Rule fields")
    ids = rule["features"]
    if type(ids) is not list or len(ids) not in (1, 2):
        raise ValueError("Arity")
    allowed = ("single",) if len(ids) == 1 else ("both", "conjunctive")
    indices = tuple(sorted(feature(i) for i in ids))
    if rule["kind"] not in allowed or len(set(indices)) != len(ids):
        raise ValueError("Rule mismatch")
    return Proposal(tuple(units), indices)


def decode(system, user):
    """Rank anonymous features by single-column logit increase.

    A positive runner-up at least half as strong as the leader suggests a
    conjunction. Both conditions use this same predeclared heuristic. Without
    summaries, evaluate each unit on zero and its strongest column alone.
    """
    view = json.loads(user)
    weights = view["weights"]
    effects, units = [0.0] * WIDTH, []
    for k, row in enumerate(weights["hidden"]):
        for j in range(WIDTH):
            delta = max(0, row[-1] + row[j]) - max(0, row[-1])
            effects[j] += weights["output"][k] * delta
        j = max(range(WIDTH), key=lambda i: abs(row[i]))
        off, on = max(0, row[-1]), max(0, row[-1] + row[j])
        if "mean" in view:
            mu, sd = view["mean"][k], view["std"][k]
            low, high = max(0, mu - sd), mu + sd
            off, on = (low, high) if row[j] >= 0 else (high, low)
        units.append({"feature": j, "absent": off, "present": on})
    i, j = sorted(range(WIDTH), key=effects.__getitem__, reverse=True)[:2]
    pair = effects[j] > 0 and effects[j] >= effects[i] / 2
    rule = {"kind": "both" if pair else "single", "features": [i, j] if pair else [i]}
    return json.dumps({"descriptions": units, "rule": rule}, allow_nan=False)


def _baselines(user):
    view = json.loads(user)
    for method, message in (
        ("analytic", user),
        ("weights_only", _wire({"weights": view["weights"]})),
        ("mean", _wire({"mean": view["mean"]})),
    ):
        start = time.perf_counter()
        try:
            if method == "mean":
                means = json.loads(message)["mean"]
                # No claim about a rule from a constant simulation baseline.
                prop = Proposal(tuple((0, m, m) for m in means), ())
            else:
                prop = _freeze(decode(SYSTEM, message))
            error = None
        except (ValueError, OverflowError, RecursionError):
            prop, error = None, "invalid"
        yield method, Attempt(prop, error, 0, 0, time.perf_counter() - start)


def _external(entry):
    """Treat missing, malformed and timed-out attempts as failures, never retries."""
    if entry is None:
        return Attempt(None, "missing", None, None, None)
    if type(entry) is not dict:
        entry = {"reply": entry}
    cost = [
        entry.get(k) for k in ("prompt_tokens", "completion_tokens", "wall_seconds")
    ]
    for i, v in enumerate(cost):
        if type(v) not in ((int,) if i < 2 else (int, float)) or not 0 <= v < 1e12:
            cost[i] = None
    try:
        prop = _freeze(entry.get("reply"))
        return Attempt(prop, None, *cost)
    except (ValueError, OverflowError, RecursionError):
        return Attempt(None, "invalid", *cost)


def _restore(view):
    """Recover the exact trained network from the exported binary64 literals."""
    weights = view["weights"]
    with torch.random.fork_rng(devices=[]):
        net = (
            nn.Sequential(
                nn.Linear(WIDTH, HIDDEN, device="cpu"),
                nn.ReLU(),
                nn.Linear(HIDDEN, 1, device="cpu"),
            )
            .double()
            .eval()
            .requires_grad_(False)
        )
    for layer, rows in ((net[0], weights["hidden"]), (net[2], [weights["output"]])):
        matrix = layer.weight.new_tensor(rows)
        layer.weight.copy_(matrix[:, :-1])
        layer.bias.copy_(matrix[:, -1])
    return net


def _metrics(prop, x, h, y, behavior, vocab, signal):
    estimate = torch.stack(
        [
            torch.where(x[:, j].bool(), x.new_tensor(on), x.new_tensor(off))
            for j, off, on in prop.units
        ],
        dim=1,
    )
    scores = {
        "simulation_mae": (estimate - h).abs().mean().item(),
        "permuted_target_mae": (estimate - h.roll(1, 0)).abs().mean().item(),
    }
    if prop.features:
        prediction = x[:, list(prop.features)].bool().all(dim=1)
        exact = {vocab[j] for j in prop.features} == signal
        scores.update(
            guessed_arity=len(prop.features),
            recovered=int(exact and torch.equal(prediction, y)),
            rule_accuracy=(prediction == y).double().mean().item(),
            rule_model_agreement=(prediction == behavior).double().mean().item(),
        )
    return scores


def _evaluate(cohort, net, vocab, task, attempts):
    """Use one and the same test projection for all frozen methods."""
    if not attempts or not all(type(a) is Attempt for _, a in attempts):
        raise ValueError("Expected frozen methods")
    cohort._enter("freeze")
    cohort.events.append("freeze")
    rows = cohort.read("test")
    signal = set(_opaque_vocab(task, VOCAB, DATA_SEED)[0])
    if any(signal.issubset(codes) != bool(y) for _, codes, y in rows):
        raise ValueError("Label disagrees with planted rule")
    x = _inputs(rows, vocab)
    y = x.new_tensor([y for _, _, y in rows]).bool()
    h = net[:2](x)
    behavior = net(x).flatten() > 0
    results = {}
    for method, attempt in attempts:
        out = {
            "error": attempt.error,
            "failed": int(attempt.error is not None),
            "prompt_tokens": attempt.prompt_tokens,
            "completion_tokens": attempt.completion_tokens,
            "wall_seconds": attempt.wall_seconds,
        }
        if attempt.prompt_tokens is not None and attempt.completion_tokens is not None:
            out["total_tokens"] = attempt.prompt_tokens + attempt.completion_tokens
        if attempt.proposal is not None:
            out.update(_metrics(attempt.proposal, x, h, y, behavior, vocab, signal))
        if method != "mean":
            out["recovered_per_attempt"] = out.get("recovered", 0)
        results[method] = out
    return {
        "model_accuracy": (behavior == y).double().mean().item(),
        "model_errors": int((behavior != y).sum()),
        "positives": int(y.sum()),
        "test_size": len(rows),
        "events": cohort.events.copy(),
        "methods": results,
    }


def _summary(rows):
    """Match PyHealth's population std and report each nonmissing denominator."""
    out = {}
    for key in sorted({k for row in rows for k in row}):
        vals = [r[key] for r in rows if type(r.get(key)) in (int, float)]
        if vals:
            mean = sum(vals) / len(vals)
            sd = math.sqrt(sum((v - mean) ** 2 for v in vals) / len(vals))
            out[key] = {"n": len(vals), "mean": round(mean, 10), "std": round(sd, 10)}
    return out


def _aggregate(runs):
    summary = {}
    for task in TASKS:
        group = [run for run in runs if run["task"] == task]
        methods = {
            name: _summary([r["methods"][name] for r in group])
            for name in group[0]["methods"]
        }
        summary[task] = {
            "model": _summary(
                [
                    {
                        "model_accuracy": r["model_accuracy"],
                        "model_errors": r["model_errors"],
                        "fit_and_export_seconds": r["fit_and_export_seconds"],
                    }
                    for r in group
                ]
            ),
            "methods": methods,
        }
    return summary


def score(root, replies=None):
    """Freeze all six attempts before any held-out row is read. Never refit."""

    def parse(text):
        return json.loads(text, object_pairs_hook=_unique)

    table = parse((root / "private_map.json").read_text())
    expected = {(t, s) for t in TASKS for s in RUN_SEEDS}
    if len(table) != 6 or {(v["task"], v["seed"]) for v in table.values()} != expected:
        raise ValueError("Incomplete or repeated grid")
    if (root / "system.txt").read_text() != SYSTEM:
        raise ValueError("Unexpected system prompt")
    envelope = None if replies is None else replies.read_bytes()
    if envelope is not None:
        batch = parse(envelope)["responses"]
        if type(batch) is not dict or set(batch) - set(table):
            raise ValueError("Unexpected response ID")
    cases = []
    for key in sorted(table):
        record = table[key]
        if (
            key != record["public_sha"][:16]
            or len(key) != 16
            or any(c not in "0123456789abcdef" for c in key)
            or record["dataset_seed"] != DATA_SEED
        ):
            raise ValueError("Invalid mapping")
        user = (root / "public_inputs" / (key + ".json")).read_text()
        if digest(user) != record["public_sha"]:
            raise ValueError("Changed public input")
        task, seed = record["task"], record["seed"]
        cohort = Cohort(task, seed)
        vocab = _vocabulary(cohort.read("train"), seed)
        if cohort.split_hash != record["split"] or vocab != record["vocab"]:
            raise ValueError("Wrong split or encoding")
        net = _restore(parse(user))
        if _message(net, _inputs(cohort.read("calibration"), vocab)) != user:
            raise ValueError("Changed calibration or weights")
        attempts = tuple(_baselines(user))
        if envelope is not None:
            attempts += (("external", _external(batch.get(key))),)
        cases.append((key, task, seed, cohort, net, vocab, attempts))
    runs = []
    for key, task, seed, cohort, net, vocab, attempts in cases:
        run = _evaluate(cohort, net, vocab, task, attempts)
        run.update(
            id=key,
            task=task,
            seed=seed,
            fit_and_export_seconds=table[key]["fit_and_export_seconds"],
        )
        runs.append(run)
    return {
        "dataset_seed": DATA_SEED,
        "runs": runs,
        "summary": _aggregate(runs),
        "system_sha256": digest(SYSTEM),
        "batch_sha256": hashlib.sha256(envelope).hexdigest() if envelope else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["export", "score"])
    parser.add_argument("replies", nargs="?", type=Path)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "export":
        export(args.root)
    else:
        print(json.dumps(score(args.root, args.replies), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
