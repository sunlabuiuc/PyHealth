"""LabTOP evaluation: generated text -> numeric value -> NMAE and SMAPE.

Covers the evaluation step of the port: parsing generated values, the
item-wise trimmed metrics of LabTOP's ``PerformanceEvaluator``, the
entropy-based uncertainty score, and the example's ``evaluate`` loop over
held-out prompts with a scripted model.
"""

import math

import numpy as np
import pytest
from torch import nn

from examples.hirid_lab_value_prediction_labtop import evaluate
from pyhealth.metrics.labtop import (
    labtop_metrics,
    labtop_uncertainty,
    mean_value_token_entropy,
    parse_lab_value,
)
from pyhealth.tasks.labtop import LabTOPHiRIDProcessor
from tests.core.labtop_test_utils import (
    build_tokenizer,
    make_patient,
    write_variable_reference,
)

# ------------------------------------------------------------------ parsing


@pytest.mark.parametrize(
    ("text", "unit", "expected"),
    [
        ("7. 2 mmol / l", "mmol/l", 7.2),  # decoded WordPiece output and unit
        ("139. 0", "", 139.0),
        ("0. 1 mmhg", "mmhg", 0.1),
        ("-4", "", -4.0),  # e.g. a negative base excess
        ("1.0 - 3.0 mg", "mg", 2.0),  # a range becomes its midpoint
        ("1 e - 3", "", 0.001),
    ],
)
def test_parse_generated_values(text, unit, expected):
    assert parse_lab_value(text, unit) == pytest.approx(expected)


@pytest.mark.parametrize("text", ["", "unknown", "< 5", "7.2 mg", "[DAY_1] 7"])
def test_unparseable_values_are_none(text):
    assert parse_lab_value(text, "mmol/l") is None


# ------------------------------------------------------------------ metrics


def reference_item_metrics(truth, pred):
    """LabTOP's PerformanceEvaluator.calculate_metrics for one item."""
    truth, pred = np.asarray(truth, float), np.asarray(pred, float)
    low, high = np.percentile(truth, [1, 99])
    keep = (truth >= low) & (truth <= high)
    truth, pred = truth[keep], pred[keep]
    nmae = np.mean(np.abs(truth - pred)) / (high - low)
    denominator = (np.abs(truth) + np.abs(pred)) / 2
    smape = np.mean(
        np.where(denominator != 0, 100 * np.abs(truth - pred) / denominator, 0)
    )
    return len(truth), nmae, smape


def test_metrics_match_labtop_reference_formula():
    rng = np.random.default_rng(0)
    groups = {
        "glucose": (rng.normal(7, 2, 40), rng.normal(7, 2, 40)),
        "sodium": (rng.normal(140, 4, 25), rng.normal(140, 4, 25)),
    }
    records = [
        (item, float(t), float(p))
        for item, (truth, pred) in groups.items()
        for t, p in zip(truth, pred)
    ]
    result = labtop_metrics(records)

    # Item results are weighted by their retained counts, as in LabTOP.
    stats = [reference_item_metrics(*pair) for pair in groups.values()]
    counts = np.array([s[0] for s in stats])
    assert result["retained"] == counts.sum() < len(records)  # tails trimmed
    assert [row["count"] for row in result["per_item"]] == counts.tolist()
    assert result["weighted_nmae"] == pytest.approx(
        np.average([s[1] for s in stats], weights=counts)
    )
    assert result["weighted_smape"] == pytest.approx(
        np.average([s[2] for s in stats], weights=counts)
    )


def test_metrics_by_hand_with_failed_and_constant_items():
    records = [("a", float(x), x + 1.0) for x in range(5)]
    records += [("b", 0.0, 0.0), ("a", 4.0, None)]
    result = labtop_metrics(records)

    # Item a keeps truths 1..3 inside its 1st..99th percentiles [0.04, 3.96]:
    # each error is 1, so NMAE = 1 / 3.92. The constant item b has no range
    # and counts for SMAPE only (0/0 is zero error).
    assert result["weighted_nmae"] == pytest.approx(1 / 3.92)
    assert result["weighted_smape"] == pytest.approx(
        sum(200 / (2 * x + 1) for x in (1, 2, 3)) / 4
    )
    assert (result["prompts"], result["numeric_predictions"]) == (7, 6)
    a, b = result["per_item"]
    assert (a["item"], a["count"], a["mae"]) == ("a", 3, 1)
    assert math.isnan(b["nmae"]) and b["smape"] == 0


def test_metrics_of_empty_input_are_undefined():
    result = labtop_metrics([])
    assert (result["prompts"], result["per_item"]) == (0, [])
    assert math.isnan(result["weighted_nmae"])
    assert math.isnan(result["weighted_smape"])


NAN = math.nan


@pytest.mark.parametrize(
    ("truths", "texts", "numeric", "retained", "bounds", "mae", "smape"),
    [
        ([10], ["10 mmhg"], 1, 1, (10, 10), 0, 0),
        ([10, 10], ["10 mmhg", "0 mmhg"], 2, 2, (10, 10), 5, 100),
        # With two distinct truths, the 1st/99th percentile bounds trim both,
        # even when the predictions are perfect (LabTOP's retention rule).
        ([10, 20], ["10 mmhg", "20 mmhg"], 2, 0, (10.1, 19.9), NAN, NAN),
        ([10], ["0 bpm"], 0, 0, (NAN, NAN), NAN, NAN),  # wrong unit
        ([10, 20], ["10 mmhg", "0 bpm"], 1, 1, (10, 10), 0, 0),
    ],
)
def test_sparse_items_are_reported(
    truths, texts, numeric, retained, bounds, mae, smape
):
    records = [
        ("pressure", truth, parse_lab_value(text, "mmhg"))
        for truth, text in zip(truths, texts)
    ]
    result = labtop_metrics(records)
    (row,) = result["per_item"]
    assert (result["numeric_predictions"], result["retained"]) == (numeric, retained)
    assert row["count"] == retained
    actual = (row["min_v"], row["max_v"], row["mae"], row["smape"])
    assert actual == pytest.approx((*bounds, mae, smape), nan_ok=True)
    assert math.isnan(row["nmae"])  # no percentile span


# -------------------------------------------------------------- uncertainty


def test_uncertainty_ranks_against_span_normalized_error():
    records = [
        ("a", 0, 2),
        ("a", 10, 14),
        ("b", 0, 10),
        ("b", 100, 100),  # perfect: excluded
        ("a", 5, None),  # unparsed: excluded
        ("constant", 3, 1),  # zero span: excluded
    ]
    report = labtop_metrics(records)
    # Errors / span: a -> 0.2, 0.4; b -> 0.1. Scores 2, 3, 1 rank the same way.
    result = labtop_uncertainty(records, [2, 3, 1, 9, None, 7], report["per_item"])
    assert result == {"spearman_rho": pytest.approx(1.0), "sample_count": 3}

    tied = labtop_uncertainty(records, [1] * len(records), report["per_item"])
    assert math.isnan(tied["spearman_rho"])


def test_value_entropy_averages_tokens_covering_the_value(labtop_tmp_path):
    tokenizer = build_tokenizer(labtop_tmp_path)
    ids = tokenizer.encode("1 2 mmol / l", add_special_tokens=False)
    # Only the two value tokens ("1", "2") count; unit tokens are ignored.
    score = mean_value_token_entropy(
        tokenizer, ids, [2, 4, 100, 100, 100], "1 2 mmol / l", "mmol/l"
    )
    assert score == 3


# ----------------------------------------------------------------- evaluate


class ScriptedModel(nn.Module):
    """Returns a fixed generated text, with entropies, for each prompt."""

    def __init__(self, tokenizer, texts):
        super().__init__()
        self.outputs = [tokenizer.encode(t, add_special_tokens=False) for t in texts]
        self.prompts = []

    def predict_value_tokens(self, prompt_ids, end_token_id, max_new_tokens, **_):
        self.prompts.append(prompt_ids.tolist())
        ids = self.outputs[len(self.prompts) - 1]
        return ids, [float(len(self.prompts))] * len(ids)


def test_evaluate_scores_held_out_prompts(labtop_tmp_path):
    tokenizer = build_tokenizer(labtop_tmp_path)
    reference = write_variable_reference(labtop_tmp_path / "reference.csv")
    processor = LabTOPHiRIDProcessor(tokenizer, reference, max_seq_len=512)
    processor.fit([make_patient("1")])
    prompts = list(processor.make_inference_dataset(make_patient("1")))
    # Truths: glucose 6.8, glucose 8.1, sodium 139.0, potassium 3.9.
    model = ScriptedModel(tokenizer, ["7.0 mmol/l", "8.1", "not a number", "3.5"])

    result = evaluate(model, prompts, tokenizer, max_new_tokens=8)

    # The model only ever sees the prompt prefix, never the target value.
    assert len(model.prompts) == len(prompts) == 4
    for seen, row in zip(model.prompts, prompts):
        assert seen == row["prompt_tokens"] + row["lab_tokens"][: row["value_start"]]

    assert (result["prompts"], result["numeric_predictions"]) == (4, 3)
    assert {row["item"] for row in result["per_item"]} == {
        row["item"] for row in prompts
    }
    # Uncertainty pairs each scored, non-perfect prediction with its entropy.
    assert result["uncertainty"]["sample_count"] >= 1
