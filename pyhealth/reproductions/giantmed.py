"""Paired GiantMed, SafeDrug and GRU evaluation on held-out patients.

This independent runner is a first BTY-107 implementation; it does not depend
on the pending shared RQ5 runner. Patient-level predictions stay in a private
cache and the public result contains aggregates only.
"""

import copy
import random
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import torch

from pyhealth.datasets import get_dataloader
from pyhealth.models import RNN, GiantMed, SafeDrug
from pyhealth.trainer import Trainer

from .medication_metrics import paired_patient_bootstrap, score_medication_predictions
from .predictions import MedicationPredictions


def _sample_key(sample: Mapping[str, Any]) -> tuple[str, str]:
    if "patient_id" not in sample or "visit_id" not in sample:
        raise ValueError("each sample needs patient_id and visit_id")
    patient, visit = str(sample["patient_id"]), str(sample["visit_id"])
    if not patient or not visit:
        raise ValueError("patient and visit IDs must be nonempty")
    return patient, visit


def _index_samples(
    samples: Sequence[Mapping[str, Any]],
) -> dict[tuple[str, str], Mapping[str, Any]]:
    result = {}
    for sample in samples:
        key = _sample_key(sample)
        if key in result:
            raise ValueError("duplicate patient/visit identity in raw task samples")
        result[key] = sample
    return result


def _part_keys(part) -> set[tuple[str, str]]:
    keys = [_sample_key(part[i]) for i in range(len(part))]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate patient/visit identity in processed samples")
    return set(keys)


def _vocabulary(dataset) -> list[str]:
    vocab = dataset.output_processors["drugs"].label_vocab
    ordered = sorted(vocab.items(), key=lambda item: item[1])
    if [index for _, index in ordered] != list(range(len(ordered))):
        raise ValueError("medication vocabulary indices must be consecutive")
    return [str(code) for code, _ in ordered]


def _check_split(train, validation, test, raw_train, raw_test):
    parts = [_part_keys(part) for part in (train, validation, test)]
    if any(not part for part in parts):
        raise ValueError("train, validation and test must all contain samples")
    patient_sets = [{patient for patient, _ in part} for part in parts]
    if any(patient_sets[i] & patient_sets[j] for i in range(3) for j in range(i)):
        raise ValueError("patient splits must be disjoint")
    indexed_train, indexed_test = _index_samples(raw_train), _index_samples(raw_test)
    if set(indexed_train) != parts[0] or set(indexed_test) != parts[2]:
        raise ValueError(
            "raw and processed patient/visit identities must match exactly"
        )
    labels = _vocabulary(train)
    if any(_vocabulary(part) != labels for part in (validation, test)):
        raise ValueError("medication label order differs between splits")
    for field in ("conditions", "procedures", "drugs_hist"):
        reference = train.input_processors.get(field)
        if reference is None or not hasattr(reference, "code_vocab"):
            raise ValueError(f"missing fitted code processor for {field}")
        identity = (type(reference), reference.code_vocab, reference._max_inner_len)
        for part in (validation, test):
            processor = part.input_processors.get(field)
            if (
                processor is None
                or not hasattr(processor, "code_vocab")
                or not hasattr(processor, "_max_inner_len")
                or (type(processor), processor.code_vocab, processor._max_inner_len)
                != identity
            ):
                raise ValueError(f"feature processor differs between splits: {field}")
    return indexed_train, indexed_test, labels


def _train_model(
    model, train, validation, *, epochs, batch_size, learning_rate, device
):
    trainer = Trainer(
        model=model, metrics=["jaccard_samples"], device=device, enable_logging=False
    )
    trainer.train(
        get_dataloader(train, batch_size=batch_size, shuffle=True),
        val_dataloader=get_dataloader(validation, batch_size=batch_size, shuffle=False),
        epochs=epochs,
        optimizer_params={"lr": learning_rate},
        monitor="loss",
        monitor_criterion="min",
        load_best_model_at_last=True,
    )
    model.eval()
    return model


def _default_backbone(dataset):
    return SafeDrug(dataset, embedding_dim=64, hidden_dim=64)


def _default_baseline(dataset):
    return RNN(dataset, embedding_dim=64, hidden_dim=64, rnn_type="GRU")


def _is_truncated(budget):
    if not isinstance(budget, Mapping):
        return False
    pairs = [
        budget.get(key)
        for key in ("candidate_names", "history_visits", "similar_visits", "ddi_pairs")
    ]
    for batch in budget.get("support_per_batch", []):
        pairs.extend(batch.get(key) for key in ("history_visits", "similar_visits"))
    return any(
        isinstance(pair, (list, tuple)) and len(pair) == 2 and pair[0] < pair[1]
        for pair in pairs
    )


def run_giantmed_split(
    train,
    validation,
    test,
    *,
    raw_train: Sequence[Mapping[str, Any]],
    raw_test: Sequence[Mapping[str, Any]],
    generate: Callable[[str], str],
    run_kind: str,
    seed: int,
    epochs: int = 10,
    batch_size: int = 8,
    learning_rate: float = 1e-3,
    device: str = "cpu",
    code_names: Mapping | None = None,
    evidence_filter: Callable | None = None,
    token_counter: Callable | None = None,
    max_prompt_tokens: int | None = None,
    candidate_batch_size: int | None = None,
    backbone_factory: Callable = _default_backbone,
    baseline_factory: Callable = _default_baseline,
    train_fn: Callable = _train_model,
    bootstrap_replicates: int = 1000,
) -> tuple[MedicationPredictions, dict[str, Any]]:
    """Train paired models, refine held-out predictions, and score all arms.

    ``raw_train`` and ``raw_test`` must match the processed splits exactly.
    Only training samples are used for retrieval. Query target medications
    are removed before refinement and current-visit medication history must be
    empty. Models use identical patient splits and label-column order. The
    baseline is an RNN with GRU cells. The returned predictions are private;
    the report is aggregate-only. ``train_fn`` and model factories allow
    deterministic offline integration tests.

    Examples:
        >>> callable(run_giantmed_split)
        True
    """
    if run_kind not in ("synthetic", "demo", "full"):
        raise ValueError("run_kind must be synthetic, demo or full")
    if not callable(generate):
        raise TypeError("an explicit generator is required")
    if run_kind == "full" and (
        evidence_filter is None or token_counter is None or max_prompt_tokens is None
    ):
        raise ValueError(
            "full mode requires MEDI evidence and a token-counted prompt budget"
        )
    if (
        run_kind == "full"
        and getattr(train.output_processors["drugs"], "labels", None) is None
    ):
        raise ValueError("full mode requires an externally fixed medication vocabulary")
    if any(
        isinstance(x, bool) or not isinstance(x, int) or x < 1
        for x in (epochs, batch_size)
    ):
        raise ValueError("epochs and batch_size must be positive integers")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be positive and finite")
    if isinstance(seed, bool) or not isinstance(seed, int) or not 0 <= seed < 2**32:
        raise ValueError("seed must be an integer in [0, 2**32)")
    train_raw, test_raw, codes = _check_split(
        train, validation, test, raw_train, raw_test
    )
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    backbone = train_fn(
        backbone_factory(train),
        train,
        validation,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )
    baseline = train_fn(
        baseline_factory(train),
        train,
        validation,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        device=device,
    )
    if _vocabulary(backbone.dataset) != codes or _vocabulary(baseline.dataset) != codes:
        raise ValueError("model label order differs from the training split")
    ddi = np.asarray(backbone.ddi_adj_matrix)
    refiner = GiantMed(
        codes,
        ddi,
        generate,
        list(train_raw.values()),
        code_names=code_names,
        evidence_filter=evidence_filter,
        boundary_low=0.3,
        boundary_high=0.7,
        top_k=3,
        upper_inclusive=True,
        prompt_token_counter=token_counter,
        max_prompt_tokens=max_prompt_tokens,
        candidate_batch_size=candidate_batch_size,
    )
    identities, targets, safe_scores, refined_scores, baseline_scores = (
        [],
        [],
        [],
        [],
        [],
    )
    seen_keys = set()
    statuses = Counter()
    totals = Counter()
    backbone.eval()
    baseline.eval()
    for batch in get_dataloader(test, batch_size=1, shuffle=False):
        key = (str(batch["patient_id"][0]), str(batch["visit_id"][0]))
        if key not in test_raw or key in seen_keys:
            raise ValueError("test batch identity is missing or duplicated")
        with torch.no_grad():
            out = backbone(**batch)
            simple = baseline(**batch)
        truth = out["y_true"][0].detach().cpu().numpy()
        if not np.array_equal(truth, simple["y_true"][0].detach().cpu().numpy()):
            raise ValueError("model targets are not aligned")
        safe = out["y_prob"][0].detach().cpu().numpy()
        simple_prob = simple["y_prob"][0].detach().cpu().numpy()
        query = copy.deepcopy(dict(test_raw[key]))
        query.pop("drugs", None)
        history = query.get("drugs_hist", [])
        if not history or history[-1]:
            raise ValueError("query must exclude current-visit medication targets")
        try:
            details = refiner.refine_with_details(query, safe)
        except Exception:  # noqa: BLE001 - count provider/refiner failures without exposing prompts
            statuses["error"] += 1
            totals["failed_visits"] += 1
            refined = np.array(safe, copy=True)
        else:
            statuses[details["status"]] += 1
            totals["candidate_scores"] += len(details["candidates"])
            totals["updated_scores"] += len(details["updated"])
            totals["changed_scores"] += len(details["changed"])
            totals["truncated_visits"] += int(
                _is_truncated(details.get("prompt_budget"))
            )
            refined = details["probabilities"]
        identities.append(key)
        seen_keys.add(key)
        targets.append(truth)
        safe_scores.append(safe)
        refined_scores.append(refined)
        baseline_scores.append(simple_prob)
    if seen_keys != set(test_raw):
        raise ValueError("not all held-out visits were evaluated")
    predictions = MedicationPredictions(
        medication_codes=codes,
        ddi_medication_codes=codes,
        patient_ids=[key[0] for key in identities],
        visit_ids=[key[1] for key in identities],
        y_true=targets,
        probabilities={
            "giantmed": refined_scores,
            "safedrug": safe_scores,
            "gru": baseline_scores,
        },
        ddi_adj=ddi,
        threshold=0.5,
        seed=seed,
        provenance={"run_kind": run_kind, "seed": seed},
    )
    scores = score_medication_predictions(predictions)
    intervals = paired_patient_bootstrap(
        predictions, replicates=bootstrap_replicates, seed=seed, include_arms=True
    )
    safe_intervals = paired_patient_bootstrap(
        predictions,
        arm="safedrug",
        baseline="gru",
        replicates=bootstrap_replicates,
        seed=seed,
        include_arms=True,
    )
    refine_intervals = paired_patient_bootstrap(
        predictions,
        arm="giantmed",
        baseline="safedrug",
        replicates=bootstrap_replicates,
        seed=seed,
    )
    deltas = {
        key: scores["giantmed"][key] - scores["gru"][key] for key in scores["gru"]
    }
    report = {
        "run_kind": run_kind,
        "paper_comparable": False,
        "seed": seed,
        "split_patient_counts": [
            len({key[0] for key in part})
            for part in map(_part_keys, (train, validation, test))
        ],
        "split_visit_counts": [len(part) for part in (train, validation, test)],
        "training": {
            "epochs": epochs,
            "batch_size": batch_size,
            "optimizer": "Adam",
            "learning_rate": learning_rate,
            "selection": "lowest validation loss",
            "device": device,
        },
        "model_features": {
            "safedrug": ["conditions", "procedures"],
            "gru": ["conditions", "procedures", "drugs_hist"],
            "giantmed": [
                "safedrug scores",
                "current conditions",
                "current procedures",
                "previous medications",
                "training-visit evidence",
                "candidate interactions",
            ],
        },
        "configuration": {
            "threshold": 0.5,
            "boundary": [0.3, 0.7],
            "upper_inclusive": True,
            "retrieval_top_k": 3,
            "medi_enabled": evidence_filter is not None,
            "prompt_budget": max_prompt_tokens,
            "candidate_batch_size": candidate_batch_size,
        },
        "prompt": {
            key: value
            for key, value in refiner.prompt_metadata().items()
            if key != "template"
        },
        "scores": scores,
        "giantmed_minus_gru": deltas,
        "paired_patient_bootstrap_95pct": intervals["gap"],
        "arm_patient_bootstrap_95pct": {
            **intervals["arms"],
            "safedrug": safe_intervals["arms"]["safedrug"],
        },
        "safedrug_minus_gru": {
            key: scores["safedrug"][key] - scores["gru"][key] for key in scores["gru"]
        },
        "safedrug_minus_gru_bootstrap_95pct": safe_intervals["gap"],
        "giantmed_minus_safedrug": {
            key: scores["giantmed"][key] - scores["safedrug"][key]
            for key in scores["gru"]
        },
        "giantmed_minus_safedrug_bootstrap_95pct": refine_intervals,
        "bootstrap_replicates": bootstrap_replicates,
        "refinement": {"statuses": dict(statuses), **dict(totals)},
        "limitations": [
            "not established comparable to the paper cohort, folds, resources, or training protocol",
            "confidence intervals resample patients conditional on a fitted model",
        ],
    }
    return predictions, report
