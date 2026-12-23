# Zhaojie Chai (ZhaojieC)
"""Bind one scalar binary evaluation to its held-out subgroup attributes."""

from numbers import Real

from .subgroups import _key


def keyed_run(
    samples, output_keys, labels, probabilities, *, expected_keys, seed, threshold
):
    """Build one ephemeral run for with_sex_auroc_gap without another forward.

    Supply the full side table (optional Boolean 'included' defaults to True).
    Both key streams contain mappings with patient_id, stay_id and as_of.
    Independently verify the output order at the prediction gather and supply
    that trace as expected_keys. Never derive it from the model's returned
    keys, input rank or labels. Without such a trace use global scores only.
    This checks agreement, not the provenance of either stream.

    Examples:
        >>> k = dict(patient_id="p", stay_id="s", as_of="t")
        >>> trace = [dict(patient_id="p", stay_id="s", as_of="t")]
        >>> run = keyed_run([dict(k, label=1)], [k], [1], [0.8],
        ...                 expected_keys=trace, seed=7, threshold=0.5)
        >>> run[2][0]["prob"]
        0.8
    """
    by_key = {}
    for row in samples:
        key = _key(row)
        if key in by_key or type(row.get("included", True)) is not bool:
            raise ValueError("Duplicate sample or invalid inclusion flag")
        by_key[key] = row

    seen = set()
    selected, predictions = [], []
    for output, expected, label, prob in zip(
        output_keys, expected_keys, labels, probabilities, strict=True
    ):
        key = _key(output)
        if key != _key(expected):
            raise ValueError("Output order disagrees with independent trace")
        if key not in by_key or key in seen:
            raise ValueError("Unknown or duplicate output key")
        seen.add(key)
        row = by_key[key]
        if not isinstance(label, Real) or label not in (0, 1) or label != row["label"]:
            raise ValueError("Binary label mismatch")
        if isinstance(prob, bool) or not isinstance(prob, Real) or not 0 <= prob <= 1:
            raise ValueError("Invalid scalar probability")
        if row.get("included", True):
            selected.append(row)
            predictions.append(
                {
                    "patient_id": key[0],
                    "stay_id": key[1],
                    "as_of": key[2],
                    "prob": float(prob),
                }
            )
    if seen != by_key.keys() or not selected:
        raise ValueError("Incomplete evaluation or empty subgroup cohort")
    return seed, selected, predictions, threshold
