"""CrossSiteChestXrayBinary: labels, views, uncertain handling and site routing."""

import polars as pl
import pytest

from pyhealth.tasks import CrossSiteChestXrayBinary


class _Patient:
    def __init__(self, patient_id, tables):
        self.patient_id = patient_id
        self._tables = tables

    def get_events(self, event_type, return_df=False):
        assert return_df
        return self._tables.get(event_type, pl.DataFrame())


def _nih(rows):
    return _Patient("chestxray14:1", {"chestxray14": pl.DataFrame(
        {"chestxray14/path": [r[0] for r in rows], "chestxray14/effusion": [r[1] for r in rows],
         "chestxray14/pneumonia": [0] * len(rows)})})


def _mimic(images, studies):
    return _Patient("mimic_cxr:10", {
        "metadata": pl.DataFrame({
            "metadata/dicom_id": [i[0] for i in images], "metadata/study_id": [i[1] for i in images],
            "metadata/viewposition": [i[2] for i in images], "metadata/image_path": [f"/o/{i[0]}.jpg" for i in images]}),
        "chexpert": pl.DataFrame({
            "chexpert/study_id": [s[0] for s in studies], "chexpert/pleural effusion": [s[1] for s in studies]}),
    })


def test_chestxray14_samples_use_the_label_column():
    out = CrossSiteChestXrayBinary("effusion")(_nih([("a.png", "1"), ("b.png", "0")]))
    assert [(s["image"], s["label"]) for s in out] == [("a.png", 1), ("b.png", 0)]
    assert all(s["patient_id"] == "chestxray14:1" for s in out)


def test_mimic_keeps_frontal_images_only_by_default():
    p = _mimic([("d1", "s1", "PA"), ("d2", "s1", "LATERAL"), ("d3", "s2", "AP")], [("s1", 1.0), ("s2", 0.0)])
    out = CrossSiteChestXrayBinary("effusion", images_dir="/flat")(p)
    assert [(s["image"], s["label"]) for s in out] == [("/flat/d1.jpg", 1), ("/flat/d3.jpg", 0)]


def test_mimic_lateral_kept_when_asked():
    p = _mimic([("d1", "s1", "PA"), ("d2", "s1", "LATERAL")], [("s1", 1.0)])
    assert len(CrossSiteChestXrayBinary("effusion", frontal_only=False)(p)) == 2


@pytest.mark.parametrize("policy,expected", [("drop", []), ("positive", [1]), ("negative", [0])])
def test_uncertain_policy(policy, expected):
    p = _mimic([("d1", "s1", "PA")], [("s1", -1.0)])
    out = CrossSiteChestXrayBinary("effusion", uncertain=policy)(p)
    assert [s["label"] for s in out] == expected


def test_blank_label_counts_as_negative():
    p = _mimic([("d1", "s1", "PA")], [("s1", None)])
    assert [s["label"] for s in CrossSiteChestXrayBinary("effusion")(p)] == [0]


def test_image_without_a_chexpert_row_is_skipped():
    p = _mimic([("d1", "s1", "PA"), ("d2", "s9", "PA")], [("s1", 1.0)])
    assert len(CrossSiteChestXrayBinary("effusion")(p)) == 1


def test_default_path_comes_from_the_metadata_table():
    p = _mimic([("d1", "s1", "PA")], [("s1", 1.0)])
    assert CrossSiteChestXrayBinary("effusion")(p)[0]["image"] == "/o/d1.jpg"


def test_unknown_site_raises():
    with pytest.raises(ValueError):
        CrossSiteChestXrayBinary("effusion")(_Patient("eicu:5", {}))


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        CrossSiteChestXrayBinary("emphysema")
    with pytest.raises(ValueError):
        CrossSiteChestXrayBinary("effusion", uncertain="maybe")


def test_mimic_fraction_keeps_a_stable_share_of_patients():
    task = CrossSiteChestXrayBinary("effusion", mimic_fraction=0.25)
    kept = [
        bool(task(_mimic_with_id(f"mimic_cxr:{i}")))
        for i in range(4000)
    ]
    assert abs(sum(kept) / 4000 - 0.25) < 0.03
    again = [bool(CrossSiteChestXrayBinary("effusion", mimic_fraction=0.25)(_mimic_with_id(f"mimic_cxr:{i}"))) for i in range(4000)]
    assert kept == again


def test_mimic_fraction_leaves_chestxray14_alone():
    out = CrossSiteChestXrayBinary("effusion", mimic_fraction=0.01)(_nih([("a.png", "1")]))
    assert len(out) == 1


def test_bad_mimic_fraction_raises():
    for bad in (0.0, 1.5, -0.1):
        with pytest.raises(ValueError):
            CrossSiteChestXrayBinary("effusion", mimic_fraction=bad)


def _mimic_with_id(pid):
    p = _mimic([("d1", "s1", "PA")], [("s1", 1.0)])
    p.patient_id = pid
    return p
