"""Synthetic medication-scoring and private replay regression tests."""

import json
import os
import stat
import warnings
from unittest.mock import patch

import numpy as np
import pytest

from pyhealth.reproductions.medication_metrics import score_medication_predictions
from pyhealth.reproductions.predictions import (
    MedicationPredictions,
    load_prediction_cache,
    save_prediction_cache,
)


@pytest.fixture
def inputs():
    # Unequal visit counts distinguish patient-weighted from sample-weighted
    # scoring. The last backbone prediction has AP 1/3 and one interacting pair.
    return {
        "medication_codes": ["A", "B", "C"],
        "ddi_medication_codes": ["A", "B", "C"],
        "patient_ids": ["private-p1", "private-p1", "private-p1", "private-p2"],
        "visit_ids": ["v1", "v2", "v3", "v1"],
        "y_true": np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 0, 1]]),
        "probabilities": {
            "backbone": np.array(
                [[0.8, 0.2, 0.1], [0.2, 0.8, 0.1], [0.8, 0.2, 0.1], [0.8, 0.7, 0.1]]
            ),
            "refined": np.array(
                [[0.8, 0.2, 0.1], [0.2, 0.8, 0.1], [0.8, 0.2, 0.1], [0.1, 0.2, 0.9]]
            ),
        },
        "ddi_adj": np.array([[0, 1, 0], [0, 0, 0], [0, 0, 0]]),
        "seed": 42,
        "provenance": {"revision": "synthetic", "resources": {"mapping": ["v1"]}},
    }


def test_patient_averaging_and_multiple_arms(inputs):
    scores = score_medication_predictions(MedicationPredictions(**inputs))
    assert scores["backbone"] == pytest.approx(
        {
            "jaccard": 0.5,
            "f1": 0.5,
            "pr_auc": 2 / 3,
            "ddi_rate": 1,
            "mean_medications": 1.5,
        }
    )
    assert scores["refined"] == pytest.approx(
        {"jaccard": 1, "f1": 1, "pr_auc": 1, "ddi_rate": 0, "mean_medications": 1}
    )
    serialized = json.dumps(scores, allow_nan=False)
    assert "private-p" not in serialized
    assert "synthetic" not in serialized
    assert "v1" not in serialized


def test_medication_count_convention_changes_only_count(inputs):
    batch = MedicationPredictions(**inputs)
    patient_scores = score_medication_predictions(batch)
    visit_scores = score_medication_predictions(
        batch, medication_count_aggregation="visit"
    )
    assert visit_scores["backbone"]["mean_medications"] == 1.25
    for arm in patient_scores:
        for key in ["jaccard", "f1", "pr_auc", "ddi_rate"]:
            assert visit_scores[arm][key] == patient_scores[arm][key]
    with pytest.raises(ValueError, match="medication_count_aggregation"):
        score_medication_predictions(batch, medication_count_aggregation="other")


def test_ddi_pools_pairs_instead_of_averaging_visit_rates():
    batch = MedicationPredictions(
        medication_codes=["A", "B", "C"],
        ddi_medication_codes=["A", "B", "C"],
        patient_ids=["p1", "p2", "p3"],
        visit_ids=["v1", "v2", "v3"],
        y_true=[[1, 0, 0], [0, 0, 1], [1, 0, 0]],
        probabilities={"refined": [[0.9, 0.8, 0.1], [0.9, 0.8, 0.7], [0.1, 0.2, 0.3]]},
        # Both directions and diagonal entries must not double-count pairs.
        ddi_adj=[[1, 1, 0], [1, 1, 0], [0, 0, 1]],
        seed=7,
    )
    score = score_medication_predictions(batch)["refined"]
    assert score["ddi_rate"] == 0.5  # two interacting pairs / four total pairs


@pytest.mark.parametrize(
    "threshold,expected_count", [(0.5, 2), (0.6, 0), (0.0, 3), (1.0, 0)]
)
def test_inclusive_saved_threshold(threshold, expected_count):
    batch = MedicationPredictions(
        medication_codes=["A", "B", "C"],
        ddi_medication_codes=["A", "B", "C"],
        patient_ids=["p"],
        visit_ids=["v"],
        y_true=[[1, 1, 0]],
        probabilities={"arm": [[0.5, 0.5, 0.0]]},
        ddi_adj=np.zeros((3, 3)),
        seed=0,
        threshold=threshold,
    )
    assert (
        score_medication_predictions(batch)["arm"]["mean_medications"] == expected_count
    )


def test_tied_average_precision_is_not_trapezoidal_pr_auc():
    batch = MedicationPredictions(
        medication_codes=["A", "B", "C"],
        ddi_medication_codes=["A", "B", "C"],
        patient_ids=["p"],
        visit_ids=["v"],
        y_true=[[1, 0, 1]],
        probabilities={"arm": [[0.5, 0.5, 0.5]]},
        ddi_adj=np.zeros((3, 3)),
        seed=0,
    )
    score = score_medication_predictions(batch)["arm"]
    assert score["pr_auc"] == pytest.approx(2 / 3)
    assert score["jaccard"] == pytest.approx(2 / 3)
    assert score["f1"] == pytest.approx(0.8)


def test_empty_targets_and_predictions_are_finite_without_warnings():
    batch = MedicationPredictions(
        medication_codes=["A"],
        ddi_medication_codes=["A"],
        patient_ids=["p1", "p2"],
        visit_ids=["v1", "v2"],
        y_true=[[0], [1]],
        probabilities={"empty": [[0.0], [0.0]], "full": [[1.0], [1.0]]},
        ddi_adj=[[0]],
        seed=0,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        scores = score_medication_predictions(batch)
    assert scores["empty"] == pytest.approx(
        {"jaccard": 0, "f1": 0, "pr_auc": 0.5, "ddi_rate": 0, "mean_medications": 0}
    )
    assert scores["full"]["jaccard"] == 0.5


def test_row_and_consistent_column_permutations_preserve_scores(inputs):
    expected = score_medication_predictions(MedicationPredictions(**inputs))
    rows = [3, 1, 0, 2]
    columns = [2, 0, 1]
    for key in ["patient_ids", "visit_ids"]:
        inputs[key] = [inputs[key][i] for i in rows]
    for key in ["medication_codes", "ddi_medication_codes"]:
        inputs[key] = [inputs[key][i] for i in columns]
    inputs["y_true"] = inputs["y_true"][np.ix_(rows, columns)]
    inputs["probabilities"] = {
        arm: values[np.ix_(rows, columns)]
        for arm, values in inputs["probabilities"].items()
    }
    inputs["ddi_adj"] = inputs["ddi_adj"][np.ix_(columns, columns)]
    assert score_medication_predictions(MedicationPredictions(**inputs)) == expected


def test_copies_are_read_only_and_repr_omits_private_rows(inputs):
    batch = MedicationPredictions(**inputs)
    inputs["y_true"][:] = 0
    inputs["probabilities"]["refined"][:] = 0
    inputs["ddi_adj"][:] = 0
    inputs["patient_ids"][0] = "changed"
    inputs["provenance"]["resources"]["mapping"].append("changed")
    assert batch.y_true[0, 0] == 1
    assert batch.probabilities["refined"][0, 0] == 0.8
    assert batch.ddi_adj[0, 1] == 1
    assert batch.patient_ids[0] == "private-p1"
    assert batch.provenance["resources"]["mapping"] == ("v1",)
    with pytest.raises(ValueError):
        batch.y_true[0, 0] = 0
    with pytest.raises(TypeError):
        batch.probabilities["new"] = np.ones((4, 3))
    with pytest.raises(TypeError):
        batch.provenance["resources"]["mapping"] = []
    assert "private-p1" not in repr(batch)
    assert "synthetic" not in repr(batch)


@pytest.mark.parametrize(
    "field,value",
    [
        ("medication_codes", ["A", "A", "C"]),
        ("ddi_medication_codes", ["B", "A", "C"]),
        ("ddi_medication_codes", ["A", "B"]),
        ("patient_ids", ["p", "p", "p", "p"]),  # duplicate patient/visit pair
        ("patient_ids", ["p"]),
        ("patient_ids", [1, 2, 3, 4]),
        ("patient_ids", "pppp"),
        ("patient_ids", None),
        ("patient_ids", ["p\0", "p", "p", "other"]),
        ("visit_ids", ["v1", "", "v3", "v4"]),
        ("y_true", [[0.5, 0, 0]] * 4),
        ("y_true", [[1, 0]] * 4),
        ("y_true", [[float("nan"), 0, 0]] * 4),
        ("y_true", [["1", "0", "0"]] * 4),
        ("ddi_adj", [[0, 2, 0]] * 3),
        ("ddi_adj", [[0, 0]] * 2),
        ("probabilities", {}),
        ("probabilities", {"": [[0.1, 0.2, 0.3]] * 4}),
        ("probabilities", {"arm": [[0.1, 0.2]] * 4}),
        ("probabilities", {"arm": [[-0.1, 0.2, 0.3]] * 4}),
        ("probabilities", {"arm": [[1.1, 0.2, 0.3]] * 4}),
        ("probabilities", {"arm": [[float("inf"), 0.2, 0.3]] * 4}),
        ("probabilities", {"arm": [[0.1j, 0.2, 0.3]] * 4}),
        ("seed", True),
        ("seed", -1),
        ("seed", 2**32),
        ("seed", 1.5),
        ("threshold", True),
        ("threshold", -0.1),
        ("threshold", 1.1),
        ("threshold", float("nan")),
        ("threshold", float("inf")),
        ("provenance", []),
        ("provenance", {"value": float("nan")}),
        ("provenance", {"value": object()}),
    ],
)
def test_invalid_predictions_are_rejected(inputs, field, value):
    inputs[field] = value
    with pytest.raises((ValueError, TypeError)):
        MedicationPredictions(**inputs)


def test_empty_cohort_or_vocabulary_is_rejected(inputs):
    for field in [
        "patient_ids",
        "visit_ids",
        "medication_codes",
        "ddi_medication_codes",
    ]:
        with pytest.raises(ValueError):
            MedicationPredictions(**{**inputs, field: []})


def test_wrong_batch_type_is_rejected(tmp_path):
    with pytest.raises(TypeError):
        score_medication_predictions({})
    with pytest.raises(TypeError):
        save_prediction_cache(tmp_path / "run.npz", {})


def test_private_cache_round_trip_preserves_exact_scoring_and_provenance(
    inputs, tmp_path
):
    batch = MedicationPredictions(**inputs)
    path = save_prediction_cache(tmp_path / "private" / "nested" / "run.npz", batch)
    assert path.is_absolute()
    with np.load(path, allow_pickle=False) as archive:
        assert all(archive[key].dtype.kind != "O" for key in archive.files)
    # Replay depends only on the saved arrays, not a model or the original input.
    restored = load_prediction_cache(path)
    for arm in batch.probabilities:
        np.testing.assert_array_equal(
            restored.probabilities[arm], batch.probabilities[arm]
        )
    np.testing.assert_array_equal(restored.y_true, batch.y_true)
    np.testing.assert_array_equal(restored.ddi_adj, batch.ddi_adj)
    assert restored.medication_codes == batch.medication_codes
    assert restored.ddi_medication_codes == batch.ddi_medication_codes
    assert restored.patient_ids == batch.patient_ids
    assert restored.visit_ids == batch.visit_ids
    assert restored.seed == batch.seed
    assert restored.threshold == batch.threshold
    assert restored.provenance == batch.provenance
    assert score_medication_predictions(restored) == score_medication_predictions(batch)
    if os.name == "posix":
        assert stat.S_IMODE(path.stat().st_mode) == 0o600
        assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
        assert stat.S_IMODE(path.parent.parent.stat().st_mode) == 0o700


def test_cache_does_not_replace_an_existing_run(inputs, tmp_path):
    batch = MedicationPredictions(**inputs)
    path = save_prediction_cache(tmp_path / "run.npz", batch)
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        save_prediction_cache(path, batch)
    assert path.read_bytes() == original
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run.npz"]


def test_interrupted_cache_write_leaves_no_partial_file(inputs, tmp_path):
    path = tmp_path / "run.npz"
    with (
        patch("numpy.savez_compressed", side_effect=OSError("synthetic failure")),
        pytest.raises(OSError, match="synthetic failure"),
    ):
        save_prediction_cache(path, MedicationPredictions(**inputs))
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("git_entry", ["file", "directory"])
def test_cache_rejects_git_checkouts_and_worktrees(inputs, tmp_path, git_entry):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    if git_entry == "file":
        (checkout / ".git").write_text("gitdir: elsewhere")
    else:
        (checkout / ".git").mkdir()
    with pytest.raises(ValueError, match="outside Git"):
        save_prediction_cache(
            checkout / "private" / "run.npz", MedicationPredictions(**inputs)
        )
    assert not (checkout / "private").exists()
    with pytest.raises(ValueError, match="outside Git"):
        load_prediction_cache(checkout / "run.npz")


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and symlinks")
def test_resolved_parent_symlink_cannot_bypass_git_boundary(inputs, tmp_path):
    checkout = tmp_path / "checkout"
    checkout.mkdir()
    (checkout / ".git").mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(checkout, target_is_directory=True)
    with pytest.raises(ValueError, match="outside Git"):
        save_prediction_cache(alias / "run.npz", MedicationPredictions(**inputs))


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions and symlinks")
def test_final_symlink_is_not_followed(inputs, tmp_path):
    original = save_prediction_cache(
        tmp_path / "original.npz", MedicationPredictions(**inputs)
    )
    alias = tmp_path / "alias.npz"
    alias.symlink_to(original)
    before = original.read_bytes()
    with pytest.raises(FileExistsError):
        save_prediction_cache(alias, MedicationPredictions(**inputs))
    with pytest.raises((OSError, ValueError)):
        load_prediction_cache(alias)
    assert original.read_bytes() == before


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_cache_rejects_public_directory_or_file_permissions(inputs, tmp_path):
    batch = MedicationPredictions(**inputs)
    path = save_prediction_cache(tmp_path / "run.npz", batch)
    path.chmod(0o644)
    with pytest.raises(ValueError, match="file.*owner-only"):
        load_prediction_cache(path)
    path.chmod(0o600)
    tmp_path.chmod(0o755)
    try:
        with pytest.raises(ValueError, match="directory.*owner-only"):
            save_prediction_cache(tmp_path / "other.npz", batch)
        with pytest.raises(ValueError, match="directory.*owner-only"):
            load_prediction_cache(path)
    finally:
        tmp_path.chmod(0o700)


@pytest.mark.parametrize("name", ["run.npy", "run.json", "run"])
def test_cache_requires_npz_extension(inputs, tmp_path, name):
    with pytest.raises(ValueError, match=".npz"):
        save_prediction_cache(tmp_path / name, MedicationPredictions(**inputs))
    with pytest.raises(ValueError, match=".npz"):
        load_prediction_cache(tmp_path / name)


@pytest.mark.parametrize(
    "change",
    [
        "version",
        "format",
        "missing_field",
        "extra_field",
        "duplicate_arm",
        "arm_count",
        "nonfinite",
        "object_array",
        "ddi_order",
        "duplicate_visit",
        "metadata_shape",
    ],
)
def test_malformed_cache_is_rejected(inputs, tmp_path, change):
    path = save_prediction_cache(tmp_path / "run.npz", MedicationPredictions(**inputs))
    with np.load(path, allow_pickle=False) as archive:
        payload = {key: archive[key] for key in archive.files}
    metadata = json.loads(payload["metadata"].item())
    if change == "version":
        metadata["version"] = 2
    elif change == "format":
        metadata["format"] = "other"
    elif change == "missing_field":
        del payload["y_true"]
    elif change == "extra_field":
        payload["unknown"] = np.array([1])
    elif change == "duplicate_arm":
        metadata["arm_names"] = ["arm", "arm"]
    elif change == "arm_count":
        payload["probabilities"] = payload["probabilities"][:1]
    elif change == "nonfinite":
        payload["probabilities"][0, 0, 0] = np.nan
    elif change == "object_array":
        payload["patient_ids"] = np.array([object()] * 4, dtype=object)
    elif change == "ddi_order":
        payload["ddi_medication_codes"] = np.array(["B", "A", "C"])
    elif change == "duplicate_visit":
        payload["visit_ids"] = np.array(["v1"] * 4)
    elif change == "metadata_shape":
        metadata = None
        payload["metadata"] = np.array(["not scalar"])
    if metadata is not None:
        payload["metadata"] = np.asarray(json.dumps(metadata))
    np.savez_compressed(path, **payload)
    with pytest.raises(ValueError, match="Invalid prediction cache"):
        load_prediction_cache(path)


def test_non_archive_cache_and_missing_parent_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="existing directory"):
        load_prediction_cache(tmp_path / "missing" / "run.npz")
    path = tmp_path / "run.npz"
    with path.open("wb") as stream:
        np.save(stream, np.ones(3), allow_pickle=False)
    path.chmod(0o600)
    with pytest.raises(ValueError, match="Invalid prediction cache"):
        load_prediction_cache(path)


@pytest.mark.skipif(os.name != "posix", reason="POSIX named pipe")
def test_cache_rejects_non_regular_file_without_waiting_for_a_writer(tmp_path):
    path = tmp_path / "pipe.npz"
    os.mkfifo(path, mode=0o600)
    with pytest.raises(ValueError, match="regular file"):
        load_prediction_cache(path)


def test_truncated_cache_is_rejected(inputs, tmp_path):
    path = save_prediction_cache(tmp_path / "run.npz", MedicationPredictions(**inputs))
    path.write_bytes(path.read_bytes()[:64])
    with pytest.raises(ValueError, match="Invalid prediction cache"):
        load_prediction_cache(path)
