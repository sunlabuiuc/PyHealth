"""Tests for PhysioNet2019Sepsis task, statistics, and hospital splitting."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from pyhealth.datasets import PhysioNet2019Dataset, get_dataloader
from pyhealth.datasets.physionet2019 import (
    DYNAMIC_VARIABLES,
    LAB_VARIABLES,
    STATIC_VARIABLES,
    VITAL_VARIABLES,
)
from pyhealth.models import JointSeqImage
from pyhealth.tasks import (
    PhysioNet2019Sepsis,
    physionet2019_sepsis_statistics,
    split_by_hospital,
    summarize_physionet2019_cohort,
)

HEADER = (
    list(DYNAMIC_VARIABLES)
    + list(STATIC_VARIABLES)
    + ["ICULOS", "SepsisLabel"]
)


def _write_psv(
    path: Path,
    rows: list[dict[str, float | int | str]],
    static: dict[str, float | int | str] | None = None,
) -> None:
    """Write one synthetic PhysioNet 2019 pipe-separated file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    defaults = {
        "Age": 62.0,
        "Gender": 1,
        "Unit1": 1,
        "Unit2": 0,
        "HospAdmTime": -2.5,
    }
    if static:
        defaults.update(static)
    lines = ["|".join(HEADER)]
    for row in rows:
        merged = {**defaults, **row}
        vals = [
            "NaN" if col not in merged or merged[col] is None else str(merged[col])
            for col in HEADER
        ]
        lines.append("|".join(vals))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.fixture()
def synthetic_dataset(tmp_path: Path) -> PhysioNet2019Dataset:
    """Offline synthetic PhysioNet2019Dataset exercising real clinical edge cases."""
    root = tmp_path / "physionet2019"
    set_a = root / "training_setA"
    set_b = root / "training_setB"

    # p000001 (Hospital A, non-septic, 6h):
    # - Hour 1: all 34 dynamic vars NaN (matches real p000001.psv)
    # - Hour 2: HR=80, Temp=98.6 (F -> 37.0 C), FiO2=50 (% -> 0.5),
    #           Lactate=15.0 & pH=6.95 (true critical values, must be kept)
    # - Hour 4: FiO2=4000 (impossible entry, dropped when clean_clinical_units=True)
    # - Hours 3..6: HR & Lactate missing (tests vital_ffill window vs lab no-ffill)
    _write_psv(
        set_a / "p000001.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0},
            {
                "ICULOS": 2,
                "SepsisLabel": 0,
                "HR": 80.0,
                "Temp": 98.6,
                "FiO2": 50.0,
                "Lactate": 15.0,
                "pH": 6.95,
            },
            {"ICULOS": 3, "SepsisLabel": 0},
            {"ICULOS": 4, "SepsisLabel": 0, "FiO2": 4000.0},
            {"ICULOS": 5, "SepsisLabel": 0},
            {"ICULOS": 6, "SepsisLabel": 0, "O2Sat": 98.0},
        ],
    )

    # p000002 (Hospital A, septic starting at hour 5):
    # Pre-onset hours = 1..4. Post-onset hour 5 has extreme HR=190 & Lactate=22
    # that MUST NOT leak into x or into physionet2019_sepsis_statistics.
    _write_psv(
        set_a / "p000002.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": 90.0, "O2Sat": 96.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": 95.0},
            {"ICULOS": 3, "SepsisLabel": 0, "HR": 100.0, "Lactate": 3.5},
            {"ICULOS": 4, "SepsisLabel": 0, "HR": 105.0},
            {"ICULOS": 5, "SepsisLabel": 1, "HR": 190.0, "Lactate": 22.0},
            {"ICULOS": 6, "SepsisLabel": 1, "HR": 200.0},
        ],
    )

    # p000003 (Hospital A, already septic at hour 1 -> onset_idx == 0 -> excluded)
    _write_psv(
        set_a / "p000003.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 1, "HR": 120.0},
            {"ICULOS": 2, "SepsisLabel": 1, "HR": 125.0},
        ],
    )

    # p000004 (Hospital A, non-septic, zero dynamic observations -> excluded)
    _write_psv(
        set_a / "p000004.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0},
            {"ICULOS": 2, "SepsisLabel": 0},
            {"ICULOS": 3, "SepsisLabel": 0},
        ],
    )

    # p000005 (Hospital A, non-septic, 65h -> excluded if max_stay_hours=60,
    # kept with last max_length hours if max_stay_hours=None)
    _write_psv(
        set_a / "p000005.psv",
        [
            {"ICULOS": h, "SepsisLabel": 0, "HR": float(60 + h)}
            for h in range(1, 66)
        ],
    )

    # p000006, p000007 (extra Hospital A stays so train/val split is non-empty)
    for pid, hr, septic in [("p000006", 74.0, False), ("p000007", 88.0, True)]:
        rows = [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": hr, "O2Sat": 97.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": hr + 2.0},
            {"ICULOS": 3, "SepsisLabel": 1 if septic else 0, "HR": hr + 4.0},
        ]
        _write_psv(set_a / f"{pid}.psv", rows)

    # Hospital B stays (note: EtCO2 is observed here while 100% missing in A!)
    _write_psv(
        set_b / "p100001.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": 78.0, "EtCO2": 36.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": 82.0, "EtCO2": 37.0},
            {"ICULOS": 3, "SepsisLabel": 0, "HR": 80.0},
        ],
    )
    _write_psv(
        set_b / "p100002.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": 110.0, "EtCO2": 32.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": 115.0, "Lactate": 4.2},
            {"ICULOS": 3, "SepsisLabel": 1, "HR": 140.0},
        ],
    )
    _write_psv(
        set_b / "p100003.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": 70.0, "O2Sat": 99.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": 72.0},
        ],
    )

    return PhysioNet2019Dataset(
        root=str(root),
        cache_dir=str(tmp_path / "cache"),
        download=False,
    )


def _by_patient(samples) -> dict[str, dict]:
    return {samples[i]["patient_id"]: samples[i] for i in range(len(samples))}


def test_cohort_filtering_and_pre_onset_truncation(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """Sepsis truncation, exclusions, all-NaN hour preservation, and <60h toggle."""
    samples = synthetic_dataset.set_task(PhysioNet2019Sepsis())
    by_pid = _by_patient(samples)

    # Excluded: p000003 (onset at hour 1), p000004 (no dynamic obs), p000005 (>60h)
    assert set(by_pid) == {
        "p000001",
        "p000002",
        "p000006",
        "p000007",
        "p100001",
        "p100002",
        "p100003",
    }

    # p000001: 6h stay with all-NaN hour 1 preserved on x_time
    s1 = by_pid["p000001"]
    assert s1["x"].shape == (60, len(DYNAMIC_VARIABLES))
    assert s1["x_time"].shape == (60,)
    assert int(s1["sepsis"].item()) == 0
    assert s1["hospital"] == "A"
    assert s1["seq_length"] == 6
    assert torch.isnan(s1["x"][0]).all()
    assert float(s1["x_time"][0].item()) == 1.0
    assert float(s1["x_time"][5].item()) == 6.0
    assert torch.isnan(s1["x_time"][6:]).all()
    assert torch.isnan(s1["x"][6:]).all()

    # p000002: septic at hour 5 -> only hours 1..4 kept, post-onset HR=190 excluded
    s2 = by_pid["p000002"]
    assert int(s2["sepsis"].item()) == 1
    assert s2["seq_length"] == 4
    hr_idx = DYNAMIC_VARIABLES.index("HR")
    assert np.allclose(s2["x"][:4, hr_idx].numpy(), [90.0, 95.0, 100.0, 105.0])
    assert torch.isnan(s2["x"][4:, hr_idx]).all()
    assert np.allclose(s2["x_time"][:4].numpy(), [1.0, 2.0, 3.0, 4.0])

    # Disable max_stay_hours filter: p000005 (65h) is kept with last 60h (hours 6..65)
    samples_all = synthetic_dataset.set_task(
        PhysioNet2019Sepsis(max_stay_hours=None, max_length=60)
    )
    by_pid_all = _by_patient(samples_all)
    assert "p000005" in by_pid_all
    s5 = by_pid_all["p000005"]
    assert s5["seq_length"] == 60
    assert float(s5["x_time"][0].item()) == 6.0
    assert float(s5["x_time"][59].item()) == 65.0
    assert float(s5["x"][0, hr_idx].item()) == 66.0
    assert float(s5["x"][59, hr_idx].item()) == 125.0


def test_two_layer_missingness_raw_vs_vital_ffill_and_mask_delta(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """Layer 2: raw NaN vs vital-only short-window ffill + pre-ffill x_mask/x_delta."""
    hr_idx = DYNAMIC_VARIABLES.index("HR")
    lac_idx = DYNAMIC_VARIABLES.index("Lactate")
    assert "HR" in VITAL_VARIABLES
    assert "Lactate" in LAB_VARIABLES

    # Mode A: raw NaN + explicit x_mask / x_delta
    raw_samples = synthetic_dataset.set_task(
        PhysioNet2019Sepsis(missing_mode="raw", include_missing_features=True)
    )
    s1_raw = _by_patient(raw_samples)["p000001"]
    assert set(raw_samples.input_schema) == {"x", "x_time", "x_mask", "x_delta"}
    # HR observed only at hour 2 (index 1); hours 1, 3, 4, 5, 6 remain NaN
    assert np.isnan(s1_raw["x"][0, hr_idx].item())
    assert s1_raw["x"][1, hr_idx].item() == pytest.approx(80.0)
    assert torch.isnan(s1_raw["x"][2:6, hr_idx]).all()
    assert np.allclose(
        s1_raw["x_mask"][:7, hr_idx].numpy(),
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    )
    # GRU-D delta for HR across hours [1,2,3,4,5,6] (obs at idx 1):
    # idx 0: 0, idx 1: 1 (mask[0]=0), idx 2: 1 (mask[1]=1), idx 3: 2, idx 4: 3, idx 5: 4, pad idx 6: 0
    assert np.allclose(
        s1_raw["x_delta"][:7, hr_idx].numpy(),
        [0.0, 1.0, 1.0, 2.0, 3.0, 4.0, 0.0],
    )

    # Mode B: vital_ffill with window=2 hours
    ffill_samples = synthetic_dataset.set_task(
        PhysioNet2019Sepsis(
            missing_mode="vital_ffill",
            vital_ffill_window=2,
            include_missing_features=True,
        )
    )
    s1_ff = _by_patient(ffill_samples)["p000001"]
    # HR (vital) observed at hour 2 -> filled at hours 3 & 4, NaN again at hours 5 & 6
    assert np.isnan(s1_ff["x"][0, hr_idx].item())
    assert np.allclose(s1_ff["x"][1:4, hr_idx].numpy(), [80.0, 80.0, 80.0])
    assert torch.isnan(s1_ff["x"][4:6, hr_idx]).all()
    # Lactate (lab) MUST NOT be forward-filled even 1 hour later
    assert s1_ff["x"][1, lac_idx].item() == pytest.approx(15.0)
    assert torch.isnan(s1_ff["x"][2:6, lac_idx]).all()
    # x_mask and x_delta still reflect true pre-imputation observations!
    assert np.allclose(
        s1_ff["x_mask"][:6, hr_idx].numpy(),
        [0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    )
    assert np.allclose(
        s1_ff["x_delta"][:6, hr_idx].numpy(),
        [0.0, 1.0, 1.0, 2.0, 3.0, 4.0],
    )


def test_clinical_unit_cleaning_preserves_critical_values(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """clean_clinical_units fixes Temp F->C, FiO2 %->frac, impossible values; keeps critical labs."""
    temp_idx = DYNAMIC_VARIABLES.index("Temp")
    fio2_idx = DYNAMIC_VARIABLES.index("FiO2")
    lac_idx = DYNAMIC_VARIABLES.index("Lactate")
    ph_idx = DYNAMIC_VARIABLES.index("pH")

    raw_s1 = _by_patient(
        synthetic_dataset.set_task(PhysioNet2019Sepsis(clean_clinical_units=False))
    )["p000001"]
    assert raw_s1["x"][1, temp_idx].item() == pytest.approx(98.6)
    assert raw_s1["x"][1, fio2_idx].item() == pytest.approx(50.0)
    assert raw_s1["x"][3, fio2_idx].item() == pytest.approx(4000.0)

    clean_s1 = _by_patient(
        synthetic_dataset.set_task(PhysioNet2019Sepsis(clean_clinical_units=True))
    )["p000001"]
    assert clean_s1["x"][1, temp_idx].item() == pytest.approx(37.0, abs=1e-4)
    assert clean_s1["x"][1, fio2_idx].item() == pytest.approx(0.5, abs=1e-4)
    assert np.isnan(clean_s1["x"][3, fio2_idx].item())
    # Critical clinical signals must NOT be dropped
    assert clean_s1["x"][1, lac_idx].item() == pytest.approx(15.0)
    assert clean_s1["x"][1, ph_idx].item() == pytest.approx(6.95)


def test_statistics_are_strictly_pre_onset_and_handle_unobserved_vars(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """Stats exclude post-onset values, honor unit cleaning, and handle 100%-missing vars."""
    # p000002 pre-onset HR is [90, 95, 100, 105] (mean 97.5); post-onset 190/200 excluded.
    # Lactate pre-onset is [3.5]; post-onset 22.0 excluded.
    # EtCO2 is completely unobserved in Hospital A -> falls back to (0.0, 1.0).
    mean, std = physionet2019_sepsis_statistics(
        synthetic_dataset, patient_ids=["p000002"]
    )
    assert mean["HR"] == pytest.approx(97.5)
    assert std["HR"] == pytest.approx(np.std([90.0, 95.0, 100.0, 105.0]), abs=1e-5)
    assert mean["Lactate"] == pytest.approx(3.5)
    assert std["Lactate"] == pytest.approx(1.0)  # single obs -> std=0 -> 1.0
    assert mean["EtCO2"] == 0.0
    assert std["EtCO2"] == 1.0

    # Unit cleaning parity on p000001
    mean_c, std_c = physionet2019_sepsis_statistics(
        synthetic_dataset,
        patient_ids=["p000001"],
        clean_clinical_units=True,
    )
    assert mean_c["Temp"] == pytest.approx(37.0, abs=1e-4)
    assert mean_c["FiO2"] == pytest.approx(0.5, abs=1e-4)
    assert std_c["FiO2"] == pytest.approx(1.0)

    # Z-scoring + outlier_sd filtering: verify exact z-score & drop on p000002
    hr_idx = DYNAMIC_VARIABLES.index("HR")
    strict_task = PhysioNet2019Sepsis(mean=mean, std=std, outlier_sd=1.0)
    s2 = strict_task(synthetic_dataset.get_patient("p000002"))[0]
    # z-scores of [90, 95, 100, 105] with mean 97.5, std ~5.59017:
    # [-1.34, -0.447, +0.447, +1.34] -> only middle two satisfy |z| < 1.0
    assert np.isnan(s2["x"][0, hr_idx])
    assert s2["x"][1, hr_idx] == pytest.approx(-2.5 / std["HR"], abs=1e-4)
    assert s2["x"][2, hr_idx] == pytest.approx(2.5 / std["HR"], abs=1e-4)
    assert np.isnan(s2["x"][3, hr_idx])

    # Cohort-level normalization via set_task with realistic outlier_sd=5.0
    mean_all, std_all = physionet2019_sepsis_statistics(
        synthetic_dataset, clean_clinical_units=True
    )
    z_samples = synthetic_dataset.set_task(
        PhysioNet2019Sepsis(
            mean=mean_all,
            std=std_all,
            outlier_sd=5.0,
            clean_clinical_units=True,
        )
    )
    assert len(z_samples) == 7

    # Empty observation set raises ValueError
    with pytest.raises(ValueError, match="No eligible pre-onset"):
        physionet2019_sepsis_statistics(
            synthetic_dataset, patient_ids=["p000003", "p000004"]
        )

    # max_stay_hours=None aligns with task's most recent max_length hours:
    # p000005 has 65h (HR = 60 + h), so last 60h are hours 6..65 -> HR 66..125
    # with exact mean 95.5 (not all 65h mean 93.0).
    mean_long, _ = physionet2019_sepsis_statistics(
        synthetic_dataset,
        patient_ids=["p000005"],
        max_length=60,
        max_stay_hours=None,
    )
    assert mean_long["HR"] == pytest.approx(95.5)
    with pytest.raises(ValueError, match="max_length"):
        physionet2019_sepsis_statistics(synthetic_dataset, max_length=0)


def test_split_by_hospital_and_cohort_summary(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """Cross-hospital split has zero leakage and cohort summary matches counts."""
    samples = synthetic_dataset.set_task(PhysioNet2019Sepsis())

    summary = summarize_physionet2019_cohort(samples)
    assert summary["total"] == 7
    assert summary["positives"] == 3
    assert summary["negatives"] == 4
    assert summary["prevalence"] == pytest.approx(3 / 7)
    assert summary["by_hospital"]["A"]["total"] == 4
    assert summary["by_hospital"]["A"]["positives"] == 2
    assert summary["by_hospital"]["B"]["total"] == 3
    assert summary["by_hospital"]["B"]["positives"] == 1
    # Septic lengths: p000002(4), p000007(2), p100002(2) -> median 2.0
    assert summary["length_stats"]["septic"]["median"] == pytest.approx(2.0)

    train, val, test = split_by_hospital(
        samples, train_hospital="A", val_ratio=0.25, seed=42
    )
    train_pids = {train[i]["patient_id"] for i in range(len(train))}
    val_pids = {val[i]["patient_id"] for i in range(len(val))}
    test_pids = {test[i]["patient_id"] for i in range(len(test))}

    assert len(train_pids) == 3
    assert len(val_pids) == 1
    assert len(test_pids) == 3
    assert train_pids.isdisjoint(val_pids)
    assert train_pids.isdisjoint(test_pids)
    assert val_pids.isdisjoint(test_pids)
    assert all(train[i]["hospital"] == "A" for i in range(len(train)))
    assert all(val[i]["hospital"] == "A" for i in range(len(val)))
    assert all(test[i]["hospital"] == "B" for i in range(len(test)))

    # Reproducibility check
    train2, val2, test2 = split_by_hospital(
        samples, train_hospital="A", val_ratio=0.25, seed=42
    )
    assert {train2[i]["patient_id"] for i in range(len(train2))} == train_pids
    assert {val2[i]["patient_id"] for i in range(len(val2))} == val_pids
    assert {test2[i]["patient_id"] for i in range(len(test2))} == test_pids

    # Reverse direction: train on B, test on A
    train_b, val_b, test_a = split_by_hospital(
        samples, train_hospital="B", val_ratio=0.33, seed=7
    )
    assert all(train_b[i]["hospital"] == "B" for i in range(len(train_b)))
    assert all(val_b[i]["hospital"] == "B" for i in range(len(val_b)))
    assert all(test_a[i]["hospital"] == "A" for i in range(len(test_a)))

    # Validation guards
    with pytest.raises(ValueError, match="train_hospital"):
        split_by_hospital(samples, train_hospital="C")
    with pytest.raises(ValueError, match="val_ratio"):
        split_by_hospital(samples, val_ratio=1.0)
    with pytest.raises(ValueError, match="No samples found"):
        split_by_hospital(test, train_hospital="A")


def test_joint_seq_image_end_to_end_compatibility(
    synthetic_dataset: PhysioNet2019Dataset,
) -> None:
    """JointSeqImage runs forward and train_step cleanly on PhysioNet2019Sepsis."""
    mean, std = physionet2019_sepsis_statistics(
        synthetic_dataset, clean_clinical_units=True
    )
    samples = synthetic_dataset.set_task(
        PhysioNet2019Sepsis(
            mean=mean,
            std=std,
            clean_clinical_units=True,
            include_missing_features=True,
        )
    )
    loader = get_dataloader(samples, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    model = JointSeqImage(
        samples,
        image_type="line",
        image_size=48,
        image_model=None,
        swin_config={
            "embed_dim": 8,
            "depths": [1, 1],
            "num_heads": [1, 1],
            "window_size": 4,
        },
        time_range=(0.0, 60.0),
        hidden_dim=8,
        num_gru_layers=1,
        projection_dims=(16, 8),
        num_clusters=2,
    )
    out = model(**batch)
    assert out["y_prob"].shape == (4, 1)
    assert torch.isfinite(out["y_prob"]).all()
    assert torch.isfinite(out["loss"]).all()

    opt = torch.optim.AdamW(
        [
            p
            for n, p in model.named_parameters()
            if not n.startswith("discriminator.")
        ],
        lr=1e-3,
    )
    d_opt = torch.optim.AdamW(model.discriminator.parameters(), lr=1e-3)
    losses = model.train_step(batch, opt, d_opt)
    assert all(np.isfinite(v) for v in losses.values())


def test_parameter_validation_and_variable_parity() -> None:
    """Task constants match dataset constants and invalid args raise ValueError."""
    from pyhealth.tasks import physionet2019_sepsis as mod

    assert mod.VITAL_VARIABLES == VITAL_VARIABLES
    assert mod.LAB_VARIABLES == LAB_VARIABLES
    assert mod.DYNAMIC_VARIABLES == DYNAMIC_VARIABLES

    card = PhysioNet2019Sepsis(
        missing_mode="vital_ffill",
        include_missing_features=True,
        clean_clinical_units=True,
    ).task_card()
    assert card.columns["x"] == list(DYNAMIC_VARIABLES)
    assert card.columns["x_mask"] == list(DYNAMIC_VARIABLES)
    assert card.columns["x_delta"] == list(DYNAMIC_VARIABLES)
    assert card.feature("HR").group == "vital signs"
    assert card.feature("Lactate").group == "labs"
    assert card.feature("Lactate").direction == "+"
    assert len(card.exclusions) == 3

    with pytest.raises(ValueError, match="mean and std"):
        PhysioNet2019Sepsis(mean={"HR": 80.0})
    with pytest.raises(ValueError, match="variables"):
        PhysioNet2019Sepsis(variables=[])
    with pytest.raises(ValueError, match="max_length"):
        PhysioNet2019Sepsis(max_length=0)
    with pytest.raises(ValueError, match="max_stay_hours"):
        PhysioNet2019Sepsis(max_stay_hours=0)
    with pytest.raises(ValueError, match="missing_mode"):
        PhysioNet2019Sepsis(missing_mode="mean_fill")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="vital_ffill_window"):
        PhysioNet2019Sepsis(vital_ffill_window=0)
    with pytest.raises(ValueError, match="outlier_sd"):
        PhysioNet2019Sepsis(outlier_sd=-1.0)


def test_synthetic_cutoff_prevents_future_leakage(tmp_path: Path) -> None:
    """Twin-stay cutoff test: mutating post-cutoff hours never leaks into inputs.

    Constructs two copies of the same ICU stay that are identical through the
    pre-onset boundary hour (hour 4, right before ``SepsisLabel == 1`` at
    hour 5) and have identical target labels, but differ sharply at hours 5-6.
    Verifies bit-for-bit identical feature tensors and statistics under both
    ``raw`` and ``vital_ffill`` modes, and explicitly checks the boundary rule:
    measurements at ``first_sepsis_hour - 1`` are included, whereas
    measurements at ``first_sepsis_hour`` and later are excluded.
    """
    root = tmp_path / "cutoff_leakage"
    set_a = root / "training_setA"

    shared_pre_onset = [
        {"ICULOS": 1, "SepsisLabel": 0, "HR": 82.0, "O2Sat": 98.0},
        {"ICULOS": 2, "SepsisLabel": 0, "Temp": 99.5},
        {"ICULOS": 3, "SepsisLabel": 0, "HR": 86.0},
        # Explicit boundary hour (first_sepsis_hour - 1 = 4)
        {
            "ICULOS": 4,
            "SepsisLabel": 0,
            "HR": 104.0,
            "Lactate": 2.8,
            "FiO2": 40.0,
        },
    ]
    post_onset_copy_a = [
        {"ICULOS": 5, "SepsisLabel": 1, "HR": 112.0, "Lactate": 4.0},
        {"ICULOS": 6, "SepsisLabel": 1, "HR": 118.0, "Temp": 101.0},
    ]
    post_onset_copy_b = [
        {
            "ICULOS": 5,
            "SepsisLabel": 1,
            "HR": 210.0,
            "Lactate": 19.5,
            "O2Sat": 72.0,
        },
        {
            "ICULOS": 6,
            "SepsisLabel": 1,
            "HR": 225.0,
            "Temp": 106.0,
            "FiO2": 100.0,
        },
    ]
    # Third copy alters ONLY the boundary hour (hour 4) to confirm the test is
    # sensitive to the included boundary measurement itself.
    boundary_changed = [
        *shared_pre_onset[:-1],
        {
            "ICULOS": 4,
            "SepsisLabel": 0,
            "HR": 130.0,
            "Lactate": 6.1,
            "FiO2": 40.0,
        },
    ]

    _write_psv(set_a / "p000101.psv", shared_pre_onset + post_onset_copy_a)
    _write_psv(set_a / "p000102.psv", shared_pre_onset + post_onset_copy_b)
    _write_psv(set_a / "p000103.psv", boundary_changed + post_onset_copy_a)
    # One non-septic stay so BinaryLabelProcessor sees both classes.
    _write_psv(
        set_a / "p000104.psv",
        [
            {"ICULOS": 1, "SepsisLabel": 0, "HR": 72.0, "O2Sat": 99.0},
            {"ICULOS": 2, "SepsisLabel": 0, "HR": 74.0},
        ],
    )

    dataset = PhysioNet2019Dataset(
        root=str(root),
        cache_dir=str(tmp_path / "cache"),
        download=False,
    )

    # Pre-onset normalization statistics must be identical for copy A & copy B
    mean_a, std_a = physionet2019_sepsis_statistics(
        dataset, patient_ids=["p000101"], clean_clinical_units=True
    )
    mean_b, std_b = physionet2019_sepsis_statistics(
        dataset, patient_ids=["p000102"], clean_clinical_units=True
    )
    assert mean_a == mean_b
    assert std_a == std_b

    hr_idx = DYNAMIC_VARIABLES.index("HR")
    lac_idx = DYNAMIC_VARIABLES.index("Lactate")

    for mode in ("raw", "vital_ffill"):
        samples = dataset.set_task(
            PhysioNet2019Sepsis(
                mean=mean_a,
                std=std_a,
                missing_mode=mode,
                vital_ffill_window=4,
                include_missing_features=True,
                clean_clinical_units=True,
            )
        )
        by_pid = _by_patient(samples)
        sa, sb, sc = by_pid["p000101"], by_pid["p000102"], by_pid["p000103"]

        assert int(sa["sepsis"].item()) == int(sb["sepsis"].item()) == 1
        assert sa["seq_length"] == sb["seq_length"] == 4
        for field in ("x", "x_time", "x_mask", "x_delta"):
            np.testing.assert_array_equal(
                sa[field].numpy(), sb[field].numpy()
            )

        # Boundary hour (index 3, ICULOS=4) IS included; post-cutoff is padded NaN
        assert float(sa["x_time"][3].item()) == 4.0
        assert torch.isnan(sa["x_time"][4:]).all()
        assert torch.isnan(sa["x"][4:]).all()
        assert float(sa["x_mask"][3, hr_idx].item()) == 1.0
        assert float(sa["x_mask"][3, lac_idx].item()) == 1.0

        # Mutating the boundary hour (p000103) DOES change features at index 3
        assert not np.isclose(
            sa["x"][3, hr_idx].item(), sc["x"][3, hr_idx].item()
        )
        assert not np.isclose(
            sa["x"][3, lac_idx].item(), sc["x"][3, lac_idx].item()
        )
