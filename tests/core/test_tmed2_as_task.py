import polars as pl
import pytest

from pyhealth.data import Patient
from pyhealth.tasks import TMED2AorticStenosis
from pyhealth.tasks.tmed2_as import TMED2ImageBagProcessor


def make_patient(labels: list[int]) -> Patient:
    return Patient(
        "42",
        pl.DataFrame(
            {
                "timestamp": [None, None, None],
                "event_type": ["tmed2_images", "tmed2_images", "other"],
                "tmed2_images/study": ["42s1", "42s1", None],
                "tmed2_images/diagnosis": [*labels, None],
                "tmed2_images/image_path": ["b.png", "a.png", None],
                "tmed2_images/relevance": [-1.0, 0.75, None],
            }
        ),
    )


def test_tmed2_task_groups_frames_and_aligns_scores() -> None:
    samples = TMED2AorticStenosis()(make_patient([2, 2]))
    assert samples == [
        {
            "patient_id": "42",
            "record_id": "42s1",
            "image_bag": [("a.png", 0.75), ("b.png", -1.0)],
            "severity": 2,
        }
    ]


@pytest.mark.parametrize("labels", ([0, 1], [3, 3]))
def test_tmed2_task_rejects_invalid_study_labels(labels: list[int]) -> None:
    with pytest.raises(ValueError, match="42s1.*valid severity label"):
        TMED2AorticStenosis()(make_patient(labels))


def test_tmed2_processor_rejects_empty_bag() -> None:
    with pytest.raises(ValueError, match="at least one frame"):
        TMED2ImageBagProcessor().collate([[]])
