# Author: Yuzhe Zhao
# Description: Unit tests for the RQ6 Regensburg pediatric appendicitis benchmark.

"""Tests for RegensburgPediatricAppendicitisDataset, task, scores and benchmark."""

from __future__ import annotations

import importlib.util
import json
import math
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

import pyhealth.datasets.regensburg_pediatric_appendicitis as reg_ds_mod
from pyhealth.benchmarks import (
    AlvaradoScoreModel,
    Evaluation,
    PediatricAppendicitisBenchmark,
    PediatricAppendicitisScoreModel,
    TabularHistGBM,
    TabularUltrasoundFusion,
    check_task,
    compute_alvarado_score,
    compute_pas_score,
)
from pyhealth.benchmarks.pediatric_appendicitis import (
    ALVARADO_PUBLISHED_CUTOFFS,
    PAS_PUBLISHED_CUTOFFS,
    _align_score_probs,
    _json_sanitize,
    compare_appendicitis_models,
    cutoff_operating_metrics,
    evaluate_appendicitis_predictions,
)
from pyhealth.datasets import (
    PatientSplit,
    RegensburgPediatricAppendicitisDataset,
    create_sample_dataset,
    get_dataloader,
)
from pyhealth.datasets.regensburg_pediatric_appendicitis import (
    _col_ref_to_index,
    _index_ultrasound_images,
    _read_xlsx_first_sheet,
)
from pyhealth.tasks import (
    ALL_TABULAR_FEATURES,
    CLINICAL_LAB_FEATURES,
    EXCLUDED_LEAKAGE_COLUMNS,
    SCORE_INPUT_FEATURES,
    MultiViewUltrasoundProcessor,
    PediatricAppendicitisTask,
)


def _write_minimal_xlsx(
    path: Path,
    sheet_xml: str,
    shared_strings: tuple[str, ...] = (),
    workbook_xml: str | None = None,
    target_path: str = "worksheets/sheet1.xml",
) -> Path:
    """Create a minimal OpenXML workbook exercising stdlib XML branches."""
    wb = workbook_xml or (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        '<sheets><sheet name="Sheet1" sheetId="1" r:id="rId1"/></sheets></workbook>'
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        f'<Relationship Id="rId1" Target="{target_path}"/></Relationships>'
    )
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("xl/workbook.xml", wb)
        zf.writestr("xl/_rels/workbook.xml.rels", rels)
        clean_target = target_path.lstrip("/")
        if not clean_target.startswith("xl/"):
            clean_target = f"xl/{clean_target}"
        zf.writestr(clean_target, sheet_xml)
        if shared_strings:
            items = "".join(f"<si><t>{s}</t></si>" for s in shared_strings)
            sst = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                '<sst xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
                f"{items}</sst>"
            )
            zf.writestr("xl/sharedStrings.xml", sst)
    return path


def _make_synthetic_root(root: Path, n_rows: int = 36) -> Path:
    """Write a small synthetic Regensburg cohort with US views for fast tests."""
    rng = np.random.default_rng(7)
    root.mkdir(parents=True, exist_ok=True)
    us_dir = root / "US_Pictures"
    us_dir.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    stools = ("normal", "diarrhea", "constipation", "obstipation", "other")
    sexes = ("female", "male", "unknown_val")
    for idx in range(n_rows):
        is_app = int(idx % 2 == 0)
        is_comp = int(is_app and idx % 4 == 0)
        us_num: Any = (200 + idx) if idx < n_rows - 2 else np.nan
        if idx == n_rows - 1:
            us_num = "bad_id"
        if isinstance(us_num, int) and idx % 3 != 0:
            arr = np.full((16, 16, 3), 180 if is_app else 60, dtype=np.uint8)
            png = us_dir / f"{us_num}.1 RLQ_view.png"
            Image.fromarray(arr).save(png)
            Image.fromarray(arr[:, :, 0]).save(
                us_dir / f"{us_num}.2 gray.bmp"
            )
            Image.fromarray(arr).save(
                us_dir / f"{us_num}.1 RLQ_view.png.bmp"
            )
        mgmt = (
            "simultaneous appendectomy"
            if idx == 0
            else (
                "secondary surgical"
                if is_comp
                else ("primary surgical" if is_app else "conservative")
            )
        )
        rows.append(
            {
                "Age": float(4 + (idx % 13)) if idx < n_rows - 1 else np.nan,
                "BMI": 17.5 + (idx % 5),
                "Sex": sexes[idx % 2] if idx < n_rows - 1 else sexes[2],
                "Height": 125.0 + idx,
                "Weight": 28.0 + idx * 0.5,
                "Length_of_Stay": 5.0 if is_comp else 2.0,
                "Management": mgmt,
                "Severity": "complicated" if is_comp else "uncomplicated",
                "Diagnosis_Presumptive": (
                    "appendicitis" if is_app else "no appendicitis"
                ),
                "Diagnosis": "appendicitis" if is_app else "no appendicitis",
                "Alvarado_Score": float(8 if is_app else 2)
                if idx < n_rows - 1
                else np.nan,
                "Paedriatic_Appendicitis_Score": float(7 if is_app else 2)
                if idx < n_rows - 1
                else np.nan,
                "Migratory_Pain": "yes" if is_app else "no",
                "Lower_Right_Abd_Pain": "yes" if is_app else "no",
                "Contralateral_Rebound_Tenderness": "yes" if is_app else "no",
                "Coughing_Pain": "yes" if is_app else "no",
                "Nausea": "yes" if is_app else "no",
                "Loss_of_Appetite": "yes" if is_app else "no",
                "Body_Temperature": 38.2 if is_app else 36.8,
                "WBC_Count": 14.5 if is_app else 7.2,
                "Neutrophil_Percentage": (
                    np.nan if idx == 1 else (80.0 if is_app else 55.0)
                ),
                "Segmented_Neutrophils": (
                    79.0 if idx == 1 else (78.0 if is_app else 52.0)
                ),
                "Neutrophilia": "yes" if is_app else "no",
                "CRP": float(
                    rng.uniform(20.0, 60.0) if is_app else rng.uniform(1.0, 8.0)
                ),
                "Ketones_in_Urine": "++" if is_app else "no",
                "Peritonitis": (
                    "generalized" if is_comp else ("local" if is_app else "no")
                ),
                "Stool": stools[idx % len(stools)],
                "US_Performed": "yes" if idx % 3 != 0 else "no",
                "US_Number": us_num,
                "Appendix_on_US": "yes" if is_app else "no",
                "Appendix_Diameter": 9.5 if is_app else 4.8,
                "Appendix_Wall_Layers": "irregular" if is_comp else "intact",
                "Appendicolith": "suspected" if is_comp else "no",
                "Perfusion": "hyperperfused" if is_app else "unremarkable",
                "Perforation": "not excluded" if is_comp else "no",
            }
        )
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(us_dir / "unmatched.png")
    pd.DataFrame(rows).to_csv(root / "data.csv", index=False)
    return root


def test_xlsx_reader_and_dataset_branches(tmp_path: Path, monkeypatch: Any) -> None:
    assert _col_ref_to_index("A1") == 0
    assert _col_ref_to_index("BD1") == 55
    assert _index_ultrasound_images(tmp_path / "missing_us") == {}

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        '<row r="1">'
        '<c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="inlineStr"><is><t>Paedriatic_Appendicitis_Score</t></is></c>'
        '<c r="C1" t="str"><v>US_Performed</v></c>'
        '<c t="inlineStr"><is><t>WBC_Count</t></is></c>'
        '<c r="E1" t="str"><v>US_Number</v></c>'
        "</row>"
        '<row r="2">'
        '<c r="A2" t="s"><v>1</v></c>'
        '<c r="B2"><v>8</v></c>'
        '<c r="C2" t="b"><v>1</v></c>'
        '<c><v>13.4</v></c>'
        '<c r="E2"><v>not_num</v></c>'
        "</row>"
        '<row r="3"><c r="A3" t="s"><v>2</v></c><c r="B3"/></row>'
        "</sheetData></worksheet>"
    )
    xlsx_dir = tmp_path / "xlsx_cohort"
    xlsx_dir.mkdir()
    _write_minimal_xlsx(
        xlsx_dir / "app_data.xlsx",
        sheet_xml,
        shared_strings=("Diagnosis", "appendicitis", "no appendicitis"),
        target_path="/xl/worksheets/sheet1.xml",
    )
    df_xlsx = _read_xlsx_first_sheet(xlsx_dir / "app_data.xlsx")
    assert list(df_xlsx["Diagnosis"]) == ["appendicitis", "no appendicitis"]
    assert df_xlsx.loc[0, "WBC_Count"] == pytest.approx(13.4)
    assert bool(df_xlsx.loc[0, "US_Performed"]) is True

    ds_xlsx = RegensburgPediatricAppendicitisDataset(
        root=xlsx_dir,
        cache_dir=str(tmp_path / "cache_xlsx"),
        metadata_dir=str(tmp_path / "meta_xlsx"),
    )
    assert len(ds_xlsx.unique_patient_ids) == 2
    assert ds_xlsx.default_task.target == "diagnosis"

    ns_uri = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    for bad_name, bad_wb, bad_ws, msg in (
        (
            "no_sheet.xlsx",
            f'<workbook xmlns="{ns_uri}"><sheets/></workbook>',
            sheet_xml,
            "no readable worksheet",
        ),
        (
            "empty.xlsx",
            None,
            f'<worksheet xmlns="{ns_uri}"><sheetData/></worksheet>',
            "is empty",
        ),
        (
            "no_hdr.xlsx",
            None,
            (
                f'<worksheet xmlns="{ns_uri}"><sheetData>'
                '<row r="1"><c r="A1"/></row></sheetData></worksheet>'
            ),
            "no column headers",
        ),
        (
            "xxe_doctype.xlsx",
            '<?xml version="1.0"?><!DOCTYPE wb [<!ENTITY x "1">]><workbook/>',
            sheet_xml,
            "DOCTYPE/ENTITY",
        ),
    ):
        p = _write_minimal_xlsx(tmp_path / bad_name, bad_ws, workbook_xml=bad_wb)
        with pytest.raises(ValueError, match=msg):
            _read_xlsx_first_sheet(p)

    with pytest.raises(FileNotFoundError):
        RegensburgPediatricAppendicitisDataset(
            root=tmp_path / "empty_dir", cache_dir=str(tmp_path / "c_err")
        )
    bad_csv_dir = tmp_path / "bad_csv"
    bad_csv_dir.mkdir()
    pd.DataFrame({"Age": [10.0]}).to_csv(bad_csv_dir / "data.csv", index=False)
    with pytest.raises(ValueError, match="outcome columns"):
        RegensburgPediatricAppendicitisDataset(
            root=bad_csv_dir, cache_dir=str(tmp_path / "c_bad")
        )

    dl_root = tmp_path / "dl_cohort"
    calls: list[str] = []
    monkeypatch.setattr(
        reg_ds_mod,
        "download_file",
        lambda url, dest: (
            calls.append("csv"),
            pd.DataFrame(
                {"Diagnosis": ["appendicitis"], "US_Number": [101], "Age": [9.0]}
            ).to_csv(dest, index=False),
        ),
    )
    monkeypatch.setattr(
        reg_ds_mod,
        "_download_archives",
        lambda urls, us_dir, **kw: (
            calls.append("us"),
            us_dir.mkdir(parents=True, exist_ok=True),
            Image.fromarray(np.zeros((10, 10, 3), dtype=np.uint8)).save(
                us_dir / "101.1 view.png"
            ),
        ),
    )
    ds_dl = RegensburgPediatricAppendicitisDataset(
        root=dl_root,
        download=True,
        download_ultrasound=True,
        cache_dir=str(tmp_path / "c_dl"),
    )
    assert calls == ["csv", "us"] and len(ds_dl.unique_patient_ids) == 1
    ds_cached = RegensburgPediatricAppendicitisDataset(
        root=dl_root, cache_dir=str(tmp_path / "c_dl")
    )
    assert ds_cached.metadata_path == ds_dl.metadata_path


def test_ultrasound_processor_and_task_leakage(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        MultiViewUltrasoundProcessor(image_size=4)
    with pytest.raises(ValueError):
        MultiViewUltrasoundProcessor(max_views=0)
    proc = MultiViewUltrasoundProcessor(image_size=16, max_views=3)
    assert proc.schema() == ("value",) and proc.is_token() is False
    assert proc.dim() == (4,) and proc.spatial() == (False, False, True, True)
    assert "image_size=16" in repr(proc)
    p_rgb = tmp_path / "v1.png"
    p_gray = tmp_path / "v2.png"
    Image.fromarray(np.full((12, 12, 3), 255, dtype=np.uint8)).save(p_rgb)
    Image.fromarray(np.full((12, 12), 128, dtype=np.uint8)).save(p_gray)
    t_json = proc.process(json.dumps([str(p_rgb), str(p_gray)]))
    assert t_json.shape == (3, 3, 16, 16)
    assert float(t_json[0].mean()) == pytest.approx(1.0)
    assert float(t_json[2].abs().max()) == 0.0
    assert proc.process(str(p_rgb)).shape == (3, 3, 16, 16)
    with pytest.raises(FileNotFoundError):
        proc.process([str(tmp_path / "missing_view.png")])

    for bad_kw in (
        {"target": "bad"},
        {"feature_set": "bad"},
        {"management_scheme": "bad"},
        {"max_views": 0},
        {"image_size": 4},
        {"age_bins": "9,13"},
        {"age_bins": [True]},
        {"age_bins": [float("nan")]},
        {"age_bins": [12.0, 9.0]},
    ):
        with pytest.raises((TypeError, ValueError)):
            PediatricAppendicitisTask(**bad_kw)  # type: ignore[arg-type]

    root = _make_synthetic_root(tmp_path / "syn_cohort", n_rows=36)
    us_map = _index_ultrasound_images(root / "US_Pictures")
    assert all(len(v) == 2 for v in us_map.values())
    ds = RegensburgPediatricAppendicitisDataset(
        root=root, cache_dir=str(tmp_path / "ds_cache")
    )
    assert set(ALL_TABULAR_FEATURES).isdisjoint(EXCLUDED_LEAKAGE_COLUMNS)
    assert {
        "Appendix_Diameter",
        "Perforation",
        "Appendicular_Abscess",
    } <= set(EXCLUDED_LEAKAGE_COLUMNS)
    assert len(SCORE_INPUT_FEATURES) == 10 and len(CLINICAL_LAB_FEATURES) == 30
    assert len(ALL_TABULAR_FEATURES) == 45
    with pytest.raises(ValueError, match="pre-ultrasound"):
        PediatricAppendicitisTask(target="diagnosis", feature_set="all_tabular")
    with pytest.raises(ValueError, match="pre-ultrasound"):
        PediatricAppendicitisTask(target="diagnosis", include_ultrasound=True)

    t_diag = PediatricAppendicitisTask(
        target="diagnosis",
        feature_set="clinical_lab",
    )
    card = t_diag.task_card()
    assert card.outcome["text"] == "diagnosis" and len(card.features) == 30
    split = PatientSplit(ratios=(0.7, 0.1, 0.2), seed=42)
    leak_rep = check_task(ds, t_diag, split=split)
    checked = [f for f in leak_rep.findings if f.check != "future_inputs"]
    assert checked and all(f.status == "pass" for f in checked)
    t_us = PediatricAppendicitisTask(
        target="management",
        feature_set="clinical_lab",
        include_ultrasound=True,
        max_views=2,
        image_size=16,
    )
    assert "ultrasound" in t_us.input_schema

    t_mc = PediatricAppendicitisTask(
        target="management",
        feature_set="score_inputs",
        management_scheme="multiclass",
        require_ultrasound=True,
        require_scores=True,
        normalize_features=False,
    )
    assert "multiclass" in t_mc.task_card().outcome["text"]
    mc_ds = ds.set_task(t_mc)
    assert 0 < len(mc_ds) < 36
    t_sev = PediatricAppendicitisTask(target="severity", feature_set="all_tabular")
    assert len(t_sev.task_card().features) == 45
    assert len(ds.set_task(t_sev)) == 36
    for tgt in ("diagnosis", "severity", "management"):
        assert (
            PediatricAppendicitisTask(target=tgt)._encode_label(  # type: ignore[arg-type]
                {"Diagnosis": "other", "Severity": "other", "Management": "other"}
            )
            is None
        )


def test_alvarado_and_pas_published_worked_examples() -> None:
    assert ALVARADO_PUBLISHED_CUTOFFS == (5, 7)
    assert PAS_PUBLISHED_CUTOFFS == (4, 6, 8)
    assert math.isnan(compute_alvarado_score({}))
    assert math.isnan(compute_pas_score({}))

    full_case = {
        "migratory_pain": "yes",
        "loss_of_appetite": "yes",
        "nausea": "yes",
        "lower_right_abd_pain": "yes",
        "contralateral_rebound_tenderness": "yes",
        "coughing_pain": "yes",
        "body_temperature": 38.3,
        "wbc_count": 15.2,
        "neutrophil_percentage": 82.0,
    }
    assert compute_alvarado_score(full_case) == 10.0
    assert compute_pas_score(full_case) == 10.0

    # Alvarado (1986) vs Samuel (2002) exact weighting/threshold divergence:
    # temp=37.5 (>=37.3 -> +1 Alvarado, <38.0 -> +0 PAS), WBC=12.4 (+2 Alv, +1 PAS),
    # cough tenderness (+0 Alv, +2 PAS), Segmented_Neutrophils=76% (+1 both).
    divergent = {
        "Migratory_Pain": 1,
        "Lower_Right_Abd_Pain": 1,
        "Coughing_Pain": 1,
        "Body_Temperature": 37.5,
        "WBC_Count": 12.4,
        "Segmented_Neutrophils": 76.0,
    }
    assert compute_alvarado_score(divergent) == 7.0
    assert compute_pas_score(divergent) == 7.0

    border = {
        "lower_right_abd_pain": 1,
        "body_temperature": 37.2,
        "wbc_count": 10.0,
        "neutrophil_percentage": 74.9,
    }
    assert compute_alvarado_score(border) == 2.0
    assert compute_pas_score({**border, "body_temperature": 38.0}) == 3.0


def test_score_models_metrics_gbm_and_fusion() -> None:
    score_rows = [
        {
            "patient_id": f"p{i}",
            "features": [float(i), float(i % 2)],
            "label": int(i >= 6),
            "alvarado_score": float("nan") if i == 0 else (7.0 if i >= 6 else 2.0),
            "pas_score": 8.0 if i >= 6 else 2.0,
            "score_items": {
                "lower_right_abd_pain": int(i >= 6),
                "wbc_count": 14.0 if i >= 6 else 7.0,
            },
        }
        for i in range(12)
    ]
    ds_bin = create_sample_dataset(
        score_rows, {"features": "tensor"}, {"label": "binary"}
    )
    loader = get_dataloader(ds_bin, batch_size=6, shuffle=False)
    alv_raw = AlvaradoScoreModel(ds_bin, score_source="recorded", calibration="none")
    alv_raw.fit(loader)
    out_raw = alv_raw(**next(iter(loader)))
    assert out_raw["y_prob"].shape == (6, 1) and "loss" in out_raw
    probs_all = np.concatenate(
        [alv_raw(**b)["y_prob"].detach().cpu().numpy().ravel() for b in loader]
    )
    cut7 = cutoff_operating_metrics(
        [r["label"] for r in score_rows], probs_all, cutoffs=[0.7], min_count=0
    )["0.7"]
    assert cut7["sensitivity"] == 1.0 and cut7["specificity"] == 1.0
    alv_platt = AlvaradoScoreModel(
        ds_bin, score_source="computed", calibration="platt"
    ).fit(loader)
    assert alv_platt(**ds_bin[0])["y_prob"].shape == (1, 1)
    from pyhealth.trainer import Trainer

    assert AlvaradoScoreModel.fit_outside_trainer is True
    assert PediatricAppendicitisScoreModel.fit_outside_trainer is True
    assert TabularHistGBM.fit_outside_trainer is True
    p_before = float(alv_platt(**ds_bin[0])["y_prob"].item())
    with pytest.raises(TypeError, match="fit_outside_trainer|model\\.fit"):
        Trainer(model=alv_platt, enable_logging=False).train(train_dataloader=loader)
    assert float(alv_platt(**ds_bin[0])["y_prob"].item()) == p_before
    pas_m = PediatricAppendicitisScoreModel(ds_bin).fit([])
    assert pas_m(features=torch.zeros(2, 2))["y_prob"].shape == (2, 1)

    mc_rows = [
        {
            "patient_id": f"m{i}",
            "features": [float(i), float(i % 3)],
            "label": f"c{i % 3}",
        }
        for i in range(18)
    ]
    ds_mc = create_sample_dataset(
        mc_rows, {"features": "tensor"}, {"label": "multiclass"}
    )
    with pytest.raises(ValueError, match="binary label"):
        AlvaradoScoreModel(ds_mc)
    with pytest.raises(ValueError, match="score_source"):
        AlvaradoScoreModel(ds_bin, score_source="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="calibration"):
        PediatricAppendicitisScoreModel(ds_bin, calibration="bad")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="identical length"):
        cutoff_operating_metrics([0, 1], [0.5])
    with pytest.raises(ValueError, match="groups must match"):
        cutoff_operating_metrics([0, 1], [0.2, 0.8], groups=["a"])
    with pytest.raises(ValueError, match="cutoff must lie"):
        cutoff_operating_metrics([0, 1], [0.2, 0.8], cutoffs=[1.5], min_count=0)
    sup = cutoff_operating_metrics([0, 1], [0.2, 0.8], cutoffs=[0.5], min_count=5)
    assert sup["0.5"]["suppressed"] is True
    assert math.isnan(
        compare_appendicitis_models([1, 1, 1], [0.8, 0.7, 0.9], [0.5, 0.5, 0.5])[
            "roc_auc"
        ]["estimate"]
    )
    sc_one, _ = evaluate_appendicitis_predictions(
        np.ones(6), np.full(6, 0.7), n_boot=10, min_count=2
    )
    assert math.isnan(sc_one["roc_auc"])
    sc_mc, det_mc = evaluate_appendicitis_predictions(
        np.array([0, 1, 2, 0, 1, 2]),
        np.tile([[0.7, 0.2, 0.1], [0.1, 0.8, 0.1], [0.1, 0.2, 0.7]], (2, 1)),
        is_multiclass=True,
    )
    assert sc_mc["accuracy"] == 1.0 and det_mc["mode"] == "multiclass"

    gbm_unfit = TabularHistGBM(ds_bin, max_iter=10, min_samples_leaf=2)
    with pytest.raises(RuntimeError, match="fit"):
        gbm_unfit(features=torch.zeros(2, 2))
    gbm_bin = gbm_unfit.fit(loader, val_loader=loader)
    assert gbm_bin(features=torch.zeros(2))["y_prob"].shape == (1, 1)
    mc_loader = get_dataloader(ds_mc, batch_size=6, shuffle=False)
    gbm_mc = TabularHistGBM(ds_mc, max_iter=10, min_samples_leaf=2).fit(
        mc_loader, val_loader=mc_loader
    )
    assert gbm_mc(**next(iter(mc_loader)))["y_prob"].shape == (6, 3)

    with pytest.raises(ValueError, match="ultrasound"):
        TabularUltrasoundFusion(ds_bin)
    us_rows = [
        {
            "patient_id": f"u{i}",
            "features": [0.2 * i, -0.1 * i],
            "ultrasound": torch.ones(2, 3, 16, 16) * (0.5 if i % 2 else 0.0),
            "ultrasound_mask": [1.0, 0.0] if i % 2 else [0.0, 0.0],
            "label": i % 2,
        }
        for i in range(4)
    ]
    ds_us = create_sample_dataset(
        us_rows,
        {"features": "tensor", "ultrasound": "tensor", "ultrasound_mask": "tensor"},
        {"label": "binary"},
    )
    with pytest.raises(ValueError, match="modality"):
        TabularUltrasoundFusion(ds_us, modality="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="backbone"):
        TabularUltrasoundFusion(ds_us, backbone="bad")  # type: ignore[arg-type]
    f_mm = TabularUltrasoundFusion(ds_us, modality="multimodal", embedding_dim=16)
    assert f_mm(**ds_us[0])["y_prob"].shape == (1, 1)
    f_rn = TabularUltrasoundFusion(
        ds_us, modality="ultrasound", backbone="resnet18", embedding_dim=16
    )
    assert f_rn(ultrasound=torch.ones(2, 2, 3, 16, 16))["y_prob"].shape == (2, 1)


def test_benchmark_runner_and_cli_synthetic(
    tmp_path: Path, monkeypatch: Any
) -> None:
    assert _json_sanitize({"a": np.float64("nan"), "b": np.bool_(True)}) == {
        "a": None,
        "b": True,
    }
    aligned = _align_score_probs(
        ["p1", "p0"], ["p0", "p1"], np.array([0.2, 0.8], dtype=float)
    )
    assert list(aligned) == [0.8, 0.2]
    with pytest.raises(RuntimeError, match="Mismatched"):
        _align_score_probs(["p2"], ["p0"], np.array([0.2]))

    for bad_kw in (
        {"targets": []},
        {"targets": ["bad"]},
        {"seeds": [True]},
        {"split_ratios": (0.5, 0.5)},
        {"management_scheme": "bad"},
        {"cohort": "../bad"},
    ):
        with pytest.raises(ValueError):
            PediatricAppendicitisBenchmark(tmp_path, **bad_kw)  # type: ignore[arg-type]

    root = _make_synthetic_root(tmp_path / "bench_root", n_rows=40)
    models = (
        {
            "id": "alvarado_score",
            "target": "pyhealth.benchmarks.AlvaradoScoreModel",
            "feature_set": "score_inputs",
            "binary_only": True,
            "params": {"score_source": "recorded", "calibration": "none"},
        },
        {
            "id": "hist_gbm_score_inputs",
            "target": "pyhealth.benchmarks.TabularHistGBM",
            "feature_set": "score_inputs",
            "params": {"max_iter": 8, "min_samples_leaf": 2},
        },
        {
            "id": "multimodal_fusion",
            "target": "pyhealth.benchmarks.TabularUltrasoundFusion",
            "feature_set": "clinical_lab",
            "include_ultrasound": True,
            "targets": ("management", "severity"),
            "params": {"modality": "multimodal", "backbone": "cnn", "embedding_dim": 8},
        },
        {
            "id": "mgmt_only_all_tab",
            "target": "pyhealth.benchmarks.TabularHistGBM",
            "feature_set": "all_tabular",
            "targets": ("management", "severity"),
            "params": {"max_iter": 8, "min_samples_leaf": 2},
        },
    )
    out_dir = tmp_path / "out_bin"
    cache_dir = tmp_path / "cache_bin"
    bench = PediatricAppendicitisBenchmark(
        dataset_root=root,
        targets=("diagnosis", "management"),
        models=models,
        seeds=(42, 1337),
        max_views=2,
        image_size=16,
        batch_size=16,
        epochs=2,
        n_boot=20,
        min_count=2,
    )
    assert bench.name == "pediatric_appendicitis"
    with pytest.raises(ValueError, match="unknown evaluation"):
        bench.validate_evaluations([Evaluation({"custom": 1})])

    res1 = bench.run(cache_dir=cache_dir, output_dir=out_dir)
    assert all(r.status == "success" for r in res1.values())
    for r_file in out_dir.rglob("result.json"):
        raw_txt = r_file.read_text(encoding="utf-8")
        parsed = json.loads(raw_txt)
        assert "patient_id" not in raw_txt and "patient_ids" not in raw_txt
        assert str(root) not in raw_txt
        assert parsed["status"] == "success"
    res2 = bench.run(cache_dir=cache_dir, output_dir=out_dir)
    assert [r.metrics for r in res2.values()] == [r.metrics for r in res1.values()]

    root_alt = _make_synthetic_root(tmp_path / "bench_root_alt", n_rows=28)
    alt_csv = root_alt / "data.csv"
    alt_df = pd.read_csv(alt_csv)
    alt_df["Alvarado_Score"] = 10.0 - alt_df["Alvarado_Score"]
    alt_df.to_csv(alt_csv, index=False)
    bench_cohort = PediatricAppendicitisBenchmark(
        dataset_root=root_alt,
        targets=("diagnosis",),
        models=models[:1],
        seeds=(42, 1337),
        n_boot=10,
        min_count=2,
        cohort="synthetic_alt",
    )
    res_cohort = bench_cohort.run(
        cache_dir=tmp_path / "cache_cohort", output_dir=out_dir
    )
    assert next(iter(res_cohort.values())).status == "success"
    assert (out_dir / "synthetic_alt").is_dir()
    assert bench.saved(next(iter(bench.run_configs)), out_dir) is not None

    bench_alt = PediatricAppendicitisBenchmark(
        dataset_root=root_alt,
        targets=("diagnosis",),
        models=models[:1],
        seeds=(42, 1337),
        n_boot=10,
        min_count=2,
    )
    assert bench_alt.data_fingerprint != bench.data_fingerprint
    ev_alt = next(iter(bench_alt.run_configs))
    assert bench_alt.saved(ev_alt, out_dir) is None
    res_alt = bench_alt.run(
        cache_dir=tmp_path / "cache_alt", output_dir=out_dir
    )
    alv_m1 = next(iter(res1.values())).metrics["roc_auc"]["mean"]
    alv_malt = res_alt[ev_alt].metrics["roc_auc"]["mean"]
    assert alv_malt != alv_m1

    bench_remote = PediatricAppendicitisBenchmark(
        dataset_root=tmp_path / "remote_stub",
        targets=("diagnosis",),
        models=models[:1],
        download=True,
        download_ultrasound=True,
    )
    assert (
        bench_remote.data_fingerprint
        == "tab=remote:uci938_csv|us=remote:zenodo_us"
    )

    bench_mc = PediatricAppendicitisBenchmark(
        dataset_root=root,
        targets=("management",),
        models=models[:2],
        seeds=(42,),
        management_scheme="multiclass",
        epochs=1,
        n_boot=10,
        min_count=2,
    )
    assert len(bench_mc.run_configs) == 1
    res_mc = bench_mc.run(cache_dir=cache_dir, output_dir=tmp_path / "out_mc")
    assert next(iter(res_mc.values())).status == "success"

    bench_fail = PediatricAppendicitisBenchmark(
        dataset_root=tmp_path / "nonexistent",
        targets=("diagnosis",),
        models=models[:1],
        seeds=(42,),
    )
    res_fail = bench_fail.run()
    assert next(iter(res_fail.values())).status == "failed"

    cli_path = (
        Path(__file__).resolve().parents[2]
        / "examples"
        / "clinical_scores"
        / "pediatric_appendicitis_benchmark.py"
    )
    spec = importlib.util.spec_from_file_location("rq6_cli", cli_path)
    assert spec is not None and spec.loader is not None
    cli_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(cli_mod)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        cli_mod.main([])
    with pytest.raises(SystemExit):
        cli_mod.main(["--synthetic", "--models", "no_such_model"])
    with pytest.raises(SystemExit):
        cli_mod.main(
            ["--synthetic", "--output-dir", "leaderboard/research/rq6"]
        )
    rc = cli_mod.main(
        [
            "--synthetic",
            "--synthetic-patients",
            "36",
            "--targets",
            "diagnosis",
            "--models",
            "alvarado_score",
            "logreg_score_inputs",
            "--seeds",
            "42",
            "--epochs",
            "1",
            "--n-boot",
            "10",
            "--min-count",
            "2",
            "--device",
            "cpu",
        ]
    )
    assert rc == 0
    assert (
        tmp_path
        / "leaderboard"
        / "research"
        / "rq6_synthetic"
        / "synthetic_regensburg"
    ).is_dir()
    assert not (tmp_path / "leaderboard" / "research" / "rq6").exists()
