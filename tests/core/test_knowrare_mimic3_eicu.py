import unittest
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import polars as pl
import torch
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, get_dataloader
from pyhealth.models import KnowRare
from pyhealth.models.knowrare import ConditionKnowledgeGraph
from pyhealth.tasks.knowrare_eicu import (
    KnowRareICUMortalityEICU,
    _eicu_icd_categories,
    _eicu_icd_category,
)
from pyhealth.tasks.knowrare_mimic3 import (
    KnowRareICUMortalityMIMIC3,
    _fill_both_ways,
)
from pyhealth.tasks.knowrare_mimic4 import select_rare_conditions

T0 = datetime(2150, 1, 1, 8, 0, 0)
MIMIC3_HR = KnowRareICUMortalityMIMIC3.DYNAMIC_FEATURES.index("hr")
EICU_HR = KnowRareICUMortalityEICU.DYNAMIC_FEATURES.index("hr")

_EICU_CONFIG = yaml.safe_load(
    (
        Path(__file__).parents[2]
        / "pyhealth"
        / "datasets"
        / "configs"
        / "eicu.yaml"
    ).read_text(encoding="utf-8")
)
_EICU_COLUMNS = [
    f"{table}/{column}"
    for table, config in _EICU_CONFIG["tables"].items()
    for column in config["attributes"]
]


# ------------------------------------------------------------------ helpers
def _mimic3_event(event_type, timestamp, **attrs):
    row = {"event_type": event_type, "timestamp": timestamp}
    for key, value in attrs.items():
        row[f"{event_type}/{key}"] = None if value is None else str(value)
    return row


def _fmt(time):
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _mimic3_patient(
    hr_hours,
    diagnoses=(),
    drugs=(),
    hours=48,
    patient_id="p1",
    hadm_id=1,
    stay_id=10,
    died=False,
    hr_base=80.0,
    extra_chart=(),
):
    """Builds one synthetic adult MIMIC-III patient with one ICU stay."""
    admit = T0 - timedelta(hours=10)
    disch = T0 + timedelta(hours=hours + 12)
    deathtime = _fmt(T0 + timedelta(hours=hours)) if died else None
    rows = [
        _mimic3_event(
            "patients",
            None,
            dob=_fmt(T0 - timedelta(days=365 * 60)),
            gender="F",
        ),
        _mimic3_event(
            "admissions",
            admit,
            hadm_id=hadm_id,
            dischtime=_fmt(disch),
            deathtime=deathtime,
            hospital_expire_flag=int(died),
        ),
        _mimic3_event(
            "transfers",
            admit,
            hadm_id=hadm_id,
            eventtype="admit",
            curr_careunit="MICU",
        ),
        _mimic3_event(
            "transfers",
            disch,
            hadm_id=hadm_id,
            eventtype="discharge",
            curr_careunit="MICU" if died else None,
        ),
        _mimic3_event(
            "icustays",
            T0,
            icustay_id=stay_id,
            hadm_id=hadm_id,
            first_careunit="MICU",
            outtime=_fmt(T0 + timedelta(hours=hours)),
        ),
    ]
    for hour in hr_hours:
        rows.append(
            _mimic3_event(
                "chartevents",
                T0 + timedelta(hours=hour, minutes=5),
                icustay_id=stay_id,
                hadm_id=hadm_id,
                itemid=220045,
                valuenum=hr_base + hour,
                valueuom="bpm",
            )
        )
    for hour, itemid, valuenum, unit in extra_chart:
        rows.append(
            _mimic3_event(
                "chartevents",
                T0 + timedelta(hours=hour, minutes=5),
                icustay_id=stay_id,
                hadm_id=hadm_id,
                itemid=itemid,
                valuenum=valuenum,
                valueuom=unit,
            )
        )
    for code, seq in diagnoses:
        rows.append(
            _mimic3_event(
                "diagnoses_icd",
                disch,
                hadm_id=hadm_id,
                icd9_code=code,
                seq_num=seq,
            )
        )
    for drug in drugs:
        rows.append(
            _mimic3_event("prescriptions", T0, hadm_id=hadm_id, drug=drug)
        )
    raw = pl.from_dicts(rows, infer_schema_length=None)
    df = raw.with_columns(
        pl.lit(patient_id).alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(pl.col(c).cast(pl.String) for c in raw.columns if "/" in c),
    )
    return Patient(patient_id=patient_id, data_source=df)


def _eicu_event(event_type, **attrs):
    row = {"event_type": event_type, "timestamp": None}
    for key, value in attrs.items():
        row[f"{event_type}/{key}"] = None if value is None else str(value)
    return row


def _eicu_patient(
    hr_hours,
    diagnoses=(),
    medications=(),
    hours=48,
    patient_id="ep1",
    stay_id=100,
    visit_id=1000,
    died=False,
    hr_base=80.0,
    drop_columns=(),
):
    """Builds one synthetic adult eICU patient with one ICU stay."""
    rows = [
        _eicu_event(
            "patient",
            patientunitstayid=stay_id,
            patienthealthsystemstayid=visit_id,
            hospitalid=1,
            age="65",
            gender="Female",
            admissionheight="165",
            admissionweight="70",
            unitdischargeoffset=int(hours * 60),
            unitdischargestatus="Expired" if died else "Alive",
        )
    ]
    for hour in hr_hours:
        rows.append(
            _eicu_event(
                "vitalperiodic",
                patientunitstayid=stay_id,
                observationoffset=hour * 60 + 10,
                heartrate=hr_base + hour,
            )
        )
    for offset, priority, code in diagnoses:
        rows.append(
            _eicu_event(
                "diagnosis",
                patientunitstayid=stay_id,
                diagnosisoffset=offset,
                diagnosispriority=priority,
                icd9code=code,
            )
        )
    for item in medications:
        if len(item) == 2:
            drug, cancelled = item
            start_offset = 60
        else:
            drug, start_offset, cancelled = item
        rows.append(
            _eicu_event(
                "medication",
                patientunitstayid=stay_id,
                drugname=drug,
                drugstartoffset=start_offset,
                drugordercancelled=cancelled,
            )
        )
    raw = pl.from_dicts(rows, infer_schema_length=None)
    keep_cols = [c for c in _EICU_COLUMNS if c not in drop_columns]
    df = raw.with_columns(
        pl.lit(patient_id).alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(
            (pl.col(c) if c in raw.columns else pl.lit(None))
            .cast(pl.String)
            .alias(c)
            for c in keep_cols
        ),
    )
    if drop_columns:
        df = df.drop([c for c in drop_columns if c in df.columns])
    return Patient(patient_id=patient_id, data_source=df)


# --------------------------------------------------------------- MIMIC-III
class TestKnowRareICUMortalityMIMIC3(unittest.TestCase):
    def setUp(self):
        self.task = KnowRareICUMortalityMIMIC3()

    def test_sample_fields(self):
        patient = _mimic3_patient(
            hr_hours=[2, *range(5, 48)],
            diagnoses=[("4280", 2), ("0389", 1), ("E8889", 3), (" ", 4)],
            drugs=["Heparin ", "heparin", "Furosemide"],
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["hadm_id"], 1)
        self.assertEqual(sample["mortality"], 0)
        self.assertEqual(sample["condition"], "ICD9:038")
        self.assertEqual(
            sample["diagnoses"], ["ICD9:038", "ICD9:428", "ICD9:E888"]
        )
        self.assertEqual(sample["drugs"], ["furosemide", "heparin"])
        self.assertEqual(len(sample["static"]), 4)
        for key in ("condition", "diagnoses", "drugs"):
            self.assertNotIn(key, self.task.input_schema)

        dynamic = sample["dynamic"]
        self.assertEqual(dynamic.dtype, np.float32)
        self.assertEqual(dynamic.shape, (24, len(self.task.DYNAMIC_FEATURES)))
        np.testing.assert_allclose(dynamic[:5, MIMIC3_HR], [82, 82, 82, 82, 82])
        np.testing.assert_allclose(
            dynamic[5:, MIMIC3_HR], 80 + np.arange(5, 24)
        )
        self.assertTrue(np.isnan(dynamic[:, MIMIC3_HR + 1]).all())

    def test_static_height_weight_do_not_leak_future_measurements(self):
        # 1) Adding hour-36 height/weight must not alter static features, while
        # hour-48 death label is still preserved from full follow-up.
        early = [
            (4, 226707, 170.0, "cm"),
            (4, 226512, 70.0, "kg"),
        ]
        early_plus_late = early + [
            (36, 226707, 190.0, "cm"),
            (36, 226512, 110.0, "kg"),
        ]
        s_early = self.task(
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1)],
                died=True,
                extra_chart=early,
            )
        )[0]
        s_both = self.task(
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1)],
                died=True,
                extra_chart=early_plus_late,
            )
        )[0]
        np.testing.assert_allclose(s_early["static"], s_both["static"])
        self.assertEqual(s_both["static"][2], 170.0)
        self.assertEqual(s_both["static"][3], 70.0)
        self.assertEqual(s_both["mortality"], 1)

        # 2) Height/weight measured ONLY at hour 36 must match never-measured
        # both before and after TensorProcessor (including missing indicators).
        s_late_only = self.task(
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1)],
                extra_chart=[(36, 226707, 180.0, "cm"), (36, 226512, 95.0, "kg")],
            )
        )[0]
        s_never = self.task(
            _mimic3_patient(range(48), diagnoses=[("0389", 1)])
        )[0]
        self.assertTrue(np.isnan(s_late_only["static"][2]))
        self.assertTrue(np.isnan(s_late_only["static"][3]))
        self.assertTrue(np.isnan(s_never["static"][2]))
        self.assertTrue(np.isnan(s_never["static"][3]))

        # 3) Pre-ICU negative-hour measurements (hour -5) must also be excluded
        # so static height/weight align with [0, observation_hours).
        s_pre_icu = self.task(
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1)],
                extra_chart=[(-5, 226707, 175.0, "cm"), (-5, 226512, 70.0, "kg")],
            )
        )[0]
        self.assertTrue(np.isnan(s_pre_icu["static"][2]))
        self.assertTrue(np.isnan(s_pre_icu["static"][3]))

        ds = create_sample_dataset(
            [s_early, s_late_only, s_never, s_pre_icu],
            self.task.input_schema,
            self.task.output_schema,
        )
        torch.testing.assert_close(ds[1]["static"], ds[2]["static"])
        torch.testing.assert_close(ds[3]["static"], ds[2]["static"])

    def test_requires_strict_principal_seq_num_1(self):
        for bad_diags in (
            [("4280", 2)],
            [("4280", None)],
            [("4280", "bad")],
        ):
            p = _mimic3_patient(range(48), diagnoses=bad_diags)
            self.assertEqual(self.task(p), [])

    def test_invalid_icd9_principal_excluded_without_promoting_secondary(self):
        for bad_code in ("1", "n/a", "A41.9", "E888.99"):
            p = _mimic3_patient(
                range(48), diagnoses=[(bad_code, 1), ("4280", 2)]
            )
            self.assertEqual(self.task(p), [])

    def test_tie_break_null_seq_and_empty_drugs(self):
        # Same seq_num=1 in reversed input orders picks lexicographically first.
        p_a = _mimic3_patient(
            range(48),
            diagnoses=[("4280", 1), ("0389", 1), ("5849", None)],
            drugs=[],
        )
        p_b = _mimic3_patient(
            range(48),
            diagnoses=[("5849", None), ("0389", 1), ("4280", 1)],
            drugs=[],
        )
        s_a = self.task(p_a)[0]
        s_b = self.task(p_b)[0]
        self.assertEqual(s_a["condition"], "ICD9:038")
        self.assertEqual(s_b["condition"], "ICD9:038")
        self.assertEqual(s_a["drugs"], [])

    def test_multi_stay_same_admission_and_multi_admission_isolation(self):
        # One patient: hadm 1 has 2 ICU stays (038 + 428); hadm 2 has 1 stay
        # (038 + 584). Graph visit_key="hadm_id" must count hadm 1 once.
        t1 = T0
        t2 = T0 + timedelta(hours=60)
        t3 = T0 + timedelta(days=10)
        rows = [
            _mimic3_event(
                "patients", None, dob=_fmt(T0 - timedelta(days=365 * 60)), gender="M"
            ),
            # Admission 1 (two ICU stays: 10 and 11)
            _mimic3_event(
                "admissions",
                t1 - timedelta(hours=4),
                hadm_id=1,
                dischtime=_fmt(t2 + timedelta(hours=60)),
                deathtime=None,
                hospital_expire_flag=0,
            ),
            _mimic3_event(
                "transfers", t1, hadm_id=1, eventtype="admit", curr_careunit="MICU"
            ),
            _mimic3_event(
                "icustays",
                t1,
                icustay_id=10,
                hadm_id=1,
                first_careunit="MICU",
                outtime=_fmt(t1 + timedelta(hours=48)),
            ),
            _mimic3_event(
                "icustays",
                t2,
                icustay_id=11,
                hadm_id=1,
                first_careunit="MICU",
                outtime=_fmt(t2 + timedelta(hours=48)),
            ),
            _mimic3_event(
                "diagnoses_icd", t2, hadm_id=1, icd9_code="0389", seq_num=1
            ),
            _mimic3_event(
                "diagnoses_icd", t2, hadm_id=1, icd9_code="4280", seq_num=2
            ),
            _mimic3_event("prescriptions", t1, hadm_id=1, drug="heparin"),
            # Admission 2 (one ICU stay: 12)
            _mimic3_event(
                "admissions",
                t3 - timedelta(hours=4),
                hadm_id=2,
                dischtime=_fmt(t3 + timedelta(hours=60)),
                deathtime=None,
                hospital_expire_flag=0,
            ),
            _mimic3_event(
                "transfers", t3, hadm_id=2, eventtype="admit", curr_careunit="MICU"
            ),
            _mimic3_event(
                "icustays",
                t3,
                icustay_id=12,
                hadm_id=2,
                first_careunit="MICU",
                outtime=_fmt(t3 + timedelta(hours=48)),
            ),
            _mimic3_event(
                "diagnoses_icd", t3, hadm_id=2, icd9_code="0389", seq_num=1
            ),
            _mimic3_event(
                "diagnoses_icd", t3, hadm_id=2, icd9_code="5849", seq_num=2
            ),
            _mimic3_event("prescriptions", t3, hadm_id=2, drug="insulin"),
        ]
        for stay_id, hadm_id, base_t in ((10, 1, t1), (11, 1, t2), (12, 2, t3)):
            for hour in range(48):
                rows.append(
                    _mimic3_event(
                        "chartevents",
                        base_t + timedelta(hours=hour, minutes=5),
                        icustay_id=stay_id,
                        hadm_id=hadm_id,
                        itemid=220045,
                        valuenum=80 + hour,
                        valueuom="bpm",
                    )
                )
        raw = pl.from_dicts(rows, infer_schema_length=None)
        df = raw.with_columns(
            pl.lit("pmulti").alias("patient_id"),
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(pl.col(c).cast(pl.String) for c in raw.columns if "/" in c),
        )
        samples = self.task(Patient("pmulti", df))
        self.assertEqual(len(samples), 3)
        by_stay = {s["stay_id"]: s for s in samples}
        self.assertEqual(by_stay[10]["hadm_id"], 1)
        self.assertEqual(by_stay[11]["hadm_id"], 1)
        self.assertEqual(by_stay[10]["drugs"], ["heparin"])
        self.assertEqual(by_stay[12]["hadm_id"], 2)
        self.assertEqual(by_stay[12]["diagnoses"], ["ICD9:038", "ICD9:584"])
        self.assertEqual(by_stay[12]["drugs"], ["insulin"])

        extra = [
            {
                "condition": "ICD9:428",
                "diagnoses": ["ICD9:428"],
                "drugs": [],
                "hadm_id": 98,
            },
            {
                "condition": "ICD9:584",
                "diagnoses": ["ICD9:584"],
                "drugs": [],
                "hadm_id": 99,
            },
        ]
        g_dedup = ConditionKnowledgeGraph.from_samples(
            samples + extra, record_key=None, drugs_key=None, visit_key="hadm_id"
        )
        g_raw = ConditionKnowledgeGraph.from_samples(
            samples + extra, record_key=None, drugs_key=None, visit_key=None
        )
        i038 = g_dedup.conditions.index("ICD9:038")
        i428 = g_dedup.conditions.index("ICD9:428")
        i584 = g_dedup.conditions.index("ICD9:584")
        self.assertAlmostEqual(g_dedup.weights["diagnosis"][i038, i428], 0.5)
        self.assertAlmostEqual(g_dedup.weights["diagnosis"][i038, i584], 0.5)
        self.assertAlmostEqual(g_raw.weights["diagnosis"][i038, i428], 2 / 3)

    def test_fill_both_ways_does_not_mutate_input(self):
        arr = np.array([[np.nan, 1.0], [2.0, np.nan]], dtype=np.float64)
        snapshot = arr.copy()
        filled = _fill_both_ways(arr)
        np.testing.assert_array_equal(arr, snapshot)
        np.testing.assert_array_equal(filled, [[2.0, 1.0], [2.0, 1.0]])

    def test_observation_hours(self):
        patient = _mimic3_patient(range(48), diagnoses=[("0389", 1)])
        for hours in (12, 25):
            task = KnowRareICUMortalityMIMIC3(observation_hours=hours)
            self.assertEqual(task(patient)[0]["dynamic"].shape[0], hours)
        for bad in (0, 26, True):
            with self.assertRaises(ValueError):
                KnowRareICUMortalityMIMIC3(observation_hours=bad)

    def test_stay_without_valid_diagnosis_or_hadm_is_excluded(self):
        self.assertEqual(self.task(_mimic3_patient(range(48))), [])
        blank = _mimic3_patient(range(48), diagnoses=[("  ", 1)])
        self.assertEqual(self.task(blank), [])
        null_hadm = _mimic3_patient(
            range(48), diagnoses=[("0389", 1)], hadm_id=None
        )
        self.assertEqual(self.task(null_hadm), [])

    def test_short_stay_is_excluded(self):
        patient = _mimic3_patient(
            range(29), diagnoses=[("0389", 1)], hours=29
        )
        self.assertEqual(self.task(patient), [])

    def test_pre_filter_requires_graph_tables(self):
        columns = {
            "patient_id": ["p1"],
            "event_type": ["icustays"],
            "timestamp": [T0],
            "labevents/itemid": ["50912"],
            "chartevents/itemid": ["220045"],
            "outputevents/itemid": ["40055"],
            "transfers/curr_careunit": ["MICU"],
        }
        with self.assertRaisesRegex(ValueError, "diagnoses_icd"):
            self.task.pre_filter(pl.LazyFrame(columns))
        columns["diagnoses_icd/icd9_code"] = [None]
        columns["prescriptions/drug"] = [None]
        self.task.pre_filter(pl.LazyFrame(columns)).collect()

    def test_end_to_end_graph_and_model_gradient(self):
        torch.manual_seed(0)
        patients = [
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1), ("4280", 2)],
                drugs=["heparin", "vancomycin"],
                patient_id="p1",
                hadm_id=1,
                stay_id=11,
                died=True,
                hr_base=90.0,
            ),
            _mimic3_patient(
                range(48),
                diagnoses=[("0389", 1)],
                drugs=["heparin"],
                patient_id="p2",
                hadm_id=2,
                stay_id=12,
                died=False,
                hr_base=70.0,
            ),
            _mimic3_patient(
                range(48),
                diagnoses=[("4280", 1), ("0389", 2)],
                drugs=["furosemide", "heparin"],
                patient_id="p3",
                hadm_id=3,
                stay_id=13,
                died=True,
                hr_base=85.0,
            ),
            _mimic3_patient(
                range(48),
                diagnoses=[("4280", 1)],
                drugs=["furosemide"],
                patient_id="p4",
                hadm_id=4,
                stay_id=14,
                died=False,
                hr_base=72.0,
            ),
        ]
        samples = [s for p in patients for s in self.task(p)]
        self.assertEqual(len(samples), 4)
        dataset = create_sample_dataset(
            samples, self.task.input_schema, self.task.output_schema
        )
        graph = ConditionKnowledgeGraph.from_samples(dataset)
        self.assertEqual(graph.conditions, ["ICD9:038", "ICD9:428"])

        model = KnowRare(
            dataset, temporal_key="dynamic", static_key="static", hidden_dim=8
        )
        batch = next(iter(get_dataloader(dataset, batch_size=len(dataset))))
        self.assertTrue(torch.isfinite(model.pretrain_loss(**batch)))

        model.set_domains(
            "ICD9:038", ["ICD9:428"], conditions=[s["condition"] for s in samples]
        )
        model.train()
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertIn("loss_adv", out)
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


# -------------------------------------------------------------------- eICU
class TestEICUIcdParser(unittest.TestCase):
    def test_eicu_icd_category(self):
        cases = [
            # Standard ICD-9 / ICD-10 pairs and singles
            ("038.9, A41.9", "ICD9:038"),
            ("A41.9, 038.9", "ICD9:038"),
            ("253.2, E23.0", "ICD9:253"),
            ("185, C61", "ICD9:185"),
            ("V45.81", "ICD9:V45"),
            ("V30.00", "ICD9:V30"),
            ("V01.1XXA", "ICD10:V01"),
            # Dotted & dotless E-code disambiguation (incl. ICD-9 E001.0)
            ("E001.0", "ICD9:E001"),
            ("E888.9", "ICD9:E888"),
            ("E87.1", "ICD10:E87"),
            ("E88.8", "ICD10:E88"),
            ("E799", "ICD10:E79"),
            ("E800", "ICD9:E800"),
            ("E999", "ICD9:E999"),
            ("E1000", "ICD10:E10"),
            ("R51", "ICD10:R51"),
            (", I10", "ICD10:I10"),
            # Malformed tokens must not override valid codes or form bogus nodes
            ("A41.9, 1", "ICD10:A41"),
            ("A41.9, E888.99", "ICD10:A41"),
            ("E888.99", None),
            ("12ABC", None),
            ("A4..1.9", None),
            ("n/a", None),
            ("NULL", None),
            ("unknown", None),
            ("-", None),
            ("", None),
            (" , ", None),
            (None, None),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                self.assertEqual(_eicu_icd_category(raw), expected)

    def test_eicu_icd_categories_multi_code_cell(self):
        # Real eICU demo cell "980.0, E980.2, T51.0" has two ICD-9 categories;
        # normal ICD-9/ICD-10 pair "038.9, A41.9" still yields one category.
        self.assertEqual(
            _eicu_icd_categories("980.0, E980.2, T51.0"),
            ["ICD9:980", "ICD9:E980"],
        )
        self.assertEqual(_eicu_icd_categories("038.9, A41.9"), ["ICD9:038"])
        self.assertEqual(
            _eicu_icd_categories("A41.9, E888.99"), ["ICD10:A41"]
        )

    def test_select_rare_conditions_exact_prevalence_boundary(self):
        # count=10, max_prevalence=1/2000 requires N > 20,000 strictly.
        conditions = ["ICD9:038"] * 10
        labels = [1] + [0] * 9
        pids = [f"p{i}" for i in range(10)]
        self.assertEqual(
            select_rare_conditions(
                conditions,
                labels,
                num_patients=20_000,
                patient_ids=pids,
                min_patients=10,
                max_prevalence=1 / 2000,
            ),
            [],
        )
        self.assertEqual(
            select_rare_conditions(
                conditions,
                labels,
                num_patients=20_001,
                patient_ids=pids,
                min_patients=10,
                max_prevalence=1 / 2000,
            ),
            ["ICD9:038"],
        )


class TestKnowRareICUMortalityEICU(unittest.TestCase):
    def setUp(self):
        self.task = KnowRareICUMortalityEICU()

    def test_sample_fields(self):
        patient = _eicu_patient(
            hr_hours=[2, *range(5, 48)],
            diagnoses=[
                (10, "Major", "253.2, E23.0"),
                (20, "Primary", ""),
                (30, "Primary", "038.9, A41.9"),
                (40, "Other", "E87.1"),
                (50, "Other", "R51"),
                (60, "Other", "n/a"),
            ],
            medications=[
                ("Heparin ", 30, "No"),
                ("heparin", 60, "No"),
                ("CancelledDrug", 60, "Yes"),
                ("LateDrug", 1500, "No"),
                ("Aspirin", 1440, None),
            ],
            visit_id=5001,
            died=True,
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["stay_id"], 100)
        self.assertEqual(sample["patienthealthsystemstayid"], 5001)
        self.assertEqual(sample["mortality"], 1)
        self.assertEqual(sample["condition"], "ICD9:038")
        self.assertEqual(
            sample["diagnoses"],
            ["ICD10:E87", "ICD10:R51", "ICD9:038", "ICD9:253"],
        )
        self.assertEqual(sample["drugs"], ["aspirin", "heparin"])
        self.assertEqual(sample["static"], [65.0, 0.0, 165.0, 70.0])
        for key in ("condition", "diagnoses", "drugs"):
            self.assertNotIn(key, self.task.input_schema)

        dynamic = sample["dynamic"]
        self.assertEqual(dynamic.dtype, np.float32)
        self.assertEqual(dynamic.shape, (24, len(self.task.DYNAMIC_FEATURES)))
        np.testing.assert_allclose(dynamic[:5, EICU_HR], [82, 82, 82, 82, 82])
        np.testing.assert_allclose(dynamic[5:, EICU_HR], 80 + np.arange(5, 24))
        self.assertTrue(np.isnan(dynamic[:, EICU_HR + 1]).all())

    def test_24h_time_boundaries(self):
        # Primary at 1439 min (< 1440) is accepted; 1440, 1800, or None rejected.
        ok = _eicu_patient(
            range(48),
            diagnoses=[(1439, "Primary", "038.9, A41.9")],
            medications=[("BorderDrug", 1440, "No"), ("AfterDrug", 1441, "No")],
        )
        sample = self.task(ok)[0]
        self.assertEqual(sample["condition"], "ICD9:038")
        self.assertEqual(sample["drugs"], ["borderdrug"])

        for bad_offset in (1440, 1800, None):
            p = _eicu_patient(
                range(48),
                diagnoses=[(bad_offset, "Primary", "038.9, A41.9")],
            )
            self.assertEqual(self.task(p), [])

        no_drugs = _eicu_patient(
            range(48),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            medications=[("Cancelled", 30, "Yes"), ("NoTime", None, "No")],
        )
        self.assertEqual(self.task(no_drugs)[0]["drugs"], [])

    def test_primary_tie_break_and_ordering(self):
        unordered = _eicu_patient(
            range(48),
            diagnoses=[
                (60, "Primary", "038.9, A41.9"),
                (20, "Primary", "428.0, I50.9"),
            ],
        )
        self.assertEqual(self.task(unordered)[0]["condition"], "ICD9:428")

        tie_a = _eicu_patient(
            range(48),
            diagnoses=[
                (30, "Primary", "428.0, I50.9"),
                (30, "Primary", "038.9, A41.9"),
            ],
        )
        tie_b = _eicu_patient(
            range(48),
            diagnoses=[
                (30, "Primary", "038.9, A41.9"),
                (30, "Primary", "428.0, I50.9"),
            ],
        )
        self.assertEqual(self.task(tie_a)[0]["condition"], "ICD9:038")
        self.assertEqual(self.task(tie_b)[0]["condition"], "ICD9:038")

    def test_multi_stay_same_visit_order_invariant_with_stay_id(self):
        # Two ICU stays (101, 102) in the SAME hospitalization (visit 500) carry
        # DISTINCT comorbidity sets: {038, 428} and {038, 584}. Using
        # visit_key="stay_id" keeps both edges regardless of stay order.
        rows = []
        stay_specs = [
            (101, 500, [("Primary", "038.9, A41.9"), ("Major", "428.0, I50.9")]),
            (102, 500, [("Primary", "038.9, A41.9"), ("Major", "584.9, N17.9")]),
        ]
        for stay_id, visit_id, diags in stay_specs:
            rows.append(
                _eicu_event(
                    "patient",
                    patientunitstayid=stay_id,
                    patienthealthsystemstayid=visit_id,
                    hospitalid=1,
                    age="65",
                    gender="Female",
                    admissionheight="165",
                    admissionweight="70",
                    unitdischargeoffset=48 * 60,
                    unitdischargestatus="Alive",
                )
            )
            for hour in range(48):
                rows.append(
                    _eicu_event(
                        "vitalperiodic",
                        patientunitstayid=stay_id,
                        observationoffset=hour * 60 + 10,
                        heartrate=80 + hour,
                    )
                )
            for idx, (priority, code) in enumerate(diags):
                rows.append(
                    _eicu_event(
                        "diagnosis",
                        patientunitstayid=stay_id,
                        diagnosisoffset=10 + idx * 10,
                        diagnosispriority=priority,
                        icd9code=code,
                    )
                )
        raw = pl.from_dicts(rows, infer_schema_length=None)
        df = raw.with_columns(
            pl.lit("ep_multi").alias("patient_id"),
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(
                (pl.col(c) if c in raw.columns else pl.lit(None))
                .cast(pl.String)
                .alias(c)
                for c in _EICU_COLUMNS
            ),
        )
        samples = self.task(Patient("ep_multi", df))
        self.assertEqual(len(samples), 2)
        anchors = [
            {
                "condition": "ICD9:428",
                "diagnoses": ["ICD9:428"],
                "drugs": [],
                "stay_id": 998,
                "patienthealthsystemstayid": 998,
            },
            {
                "condition": "ICD9:584",
                "diagnoses": ["ICD9:584"],
                "drugs": [],
                "stay_id": 999,
                "patienthealthsystemstayid": 999,
            },
        ]

        g_fwd = ConditionKnowledgeGraph.from_samples(
            samples + anchors,
            record_key=None,
            drugs_key=None,
            visit_key="stay_id",
        )
        g_rev = ConditionKnowledgeGraph.from_samples(
            list(reversed(samples)) + anchors,
            record_key=None,
            drugs_key=None,
            visit_key="stay_id",
        )
        np.testing.assert_allclose(
            g_fwd.weights["diagnosis"], g_rev.weights["diagnosis"]
        )
        i038 = g_fwd.conditions.index("ICD9:038")
        i428 = g_fwd.conditions.index("ICD9:428")
        i584 = g_fwd.conditions.index("ICD9:584")
        self.assertAlmostEqual(g_fwd.weights["diagnosis"][i038, i428], 0.5)
        self.assertAlmostEqual(g_fwd.weights["diagnosis"][i038, i584], 0.5)

    def test_multi_code_diagnosis_cell_preserves_all_preferred_categories(self):
        # Reproduces real eicudemo row "980.0, E980.2, T51.0": condition picks
        # first category while diagnoses retains both ICD-9 categories.
        patient = _eicu_patient(
            range(48),
            diagnoses=[
                (10, "Primary", "980.0, E980.2, T51.0"),
                (20, "Major", "348.30, G93.40"),
            ],
            medications=[],
        )
        samples = self.task(patient)
        self.assertEqual(len(samples), 1)
        sample = samples[0]
        self.assertEqual(sample["condition"], "ICD9:980")
        self.assertEqual(
            sample["diagnoses"], ["ICD9:348", "ICD9:980", "ICD9:E980"]
        )
        self.assertEqual(sample["drugs"], [])

    def test_missing_required_columns_raise_value_error(self):
        # Missing columns must raise even when the patient has ZERO rows in the
        # table (both direct task call and pre_filter).
        p_no_diag_off = _eicu_patient(
            range(48),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            drop_columns=("diagnosis/diagnosisoffset",),
        )
        with self.assertRaisesRegex(ValueError, "diagnosisoffset"):
            self.task(p_no_diag_off)

        p_no_cancel_with_meds = _eicu_patient(
            range(48),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            medications=[("heparin", 30, "No")],
            drop_columns=("medication/drugordercancelled",),
        )
        with self.assertRaisesRegex(ValueError, "drugordercancelled"):
            self.task(p_no_cancel_with_meds)

        p_no_cancel_zero_meds = _eicu_patient(
            range(48),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            medications=[],
            drop_columns=("medication/drugordercancelled",),
        )
        with self.assertRaisesRegex(ValueError, "drugordercancelled"):
            self.task(p_no_cancel_zero_meds)

        # Complete schema with zero medication rows -> valid empty drugs list.
        p_valid_zero_meds = _eicu_patient(
            range(48),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            medications=[],
        )
        self.assertEqual(self.task(p_valid_zero_meds)[0]["drugs"], [])

    def test_observation_hours(self):
        patient = _eicu_patient(
            range(48), diagnoses=[(10, "Primary", "038.9, A41.9")]
        )
        for hours in (12, 25):
            task = KnowRareICUMortalityEICU(observation_hours=hours)
            self.assertEqual(task(patient)[0]["dynamic"].shape[0], hours)
        for bad in (0, 26, False):
            with self.assertRaises(ValueError):
                KnowRareICUMortalityEICU(observation_hours=bad)

    def test_stay_without_primary_diagnosis_is_excluded(self):
        major_only = _eicu_patient(
            range(48), diagnoses=[(10, "Major", "401.9, I10")]
        )
        self.assertEqual(self.task(major_only), [])
        blank_primary = _eicu_patient(
            range(48), diagnoses=[(10, "Primary", "")]
        )
        self.assertEqual(self.task(blank_primary), [])

    def test_short_stay_is_excluded(self):
        patient = _eicu_patient(
            range(29),
            diagnoses=[(10, "Primary", "038.9, A41.9")],
            hours=29,
        )
        self.assertEqual(self.task(patient), [])

    def test_pre_filter_requires_graph_tables(self):
        columns = {
            "patient_id": ["ep1"],
            "event_type": ["patient"],
            "timestamp": [None],
            "lab/labname": ["creatinine"],
            "vitalperiodic/heartrate": ["80"],
            "vitalaperiodic/noninvasivemean": ["70"],
            "intakeoutput/celllabel": ["Urine"],
            "respiratorycharting/respchartvaluelabel": ["FiO2"],
            "nursecharting/nursingchartcelltypevalname": ["Heart Rate"],
        }
        with self.assertRaisesRegex(ValueError, "diagnosis"):
            self.task.pre_filter(pl.LazyFrame(columns))
        columns["diagnosis/patientunitstayid"] = [None]
        columns["diagnosis/icd9code"] = [None]
        columns["diagnosis/diagnosispriority"] = [None]
        columns["diagnosis/diagnosisoffset"] = [None]
        columns["medication/patientunitstayid"] = [None]
        columns["medication/drugname"] = [None]
        columns["medication/drugstartoffset"] = [None]
        with self.assertRaisesRegex(ValueError, "drugordercancelled"):
            self.task.pre_filter(pl.LazyFrame(columns))
        columns["medication/drugordercancelled"] = [None]
        self.task.pre_filter(pl.LazyFrame(columns)).collect()

    def test_end_to_end_graph_and_model_gradient(self):
        torch.manual_seed(0)
        patients = [
            _eicu_patient(
                range(48),
                diagnoses=[
                    (10, "Primary", "038.9, A41.9"),
                    (20, "Major", "428.0, I50.9"),
                ],
                medications=[("heparin", 30, "No"), ("vancomycin", 60, "No")],
                patient_id="ep1",
                stay_id=101,
                visit_id=2001,
                died=True,
                hr_base=92.0,
            ),
            _eicu_patient(
                range(48),
                diagnoses=[(10, "Primary", "038.9, A41.9")],
                medications=[("heparin", 30, "No")],
                patient_id="ep2",
                stay_id=102,
                visit_id=2002,
                died=False,
                hr_base=70.0,
            ),
            _eicu_patient(
                range(48),
                diagnoses=[
                    (10, "Primary", "428.0, I50.9"),
                    (20, "Major", "038.9, A41.9"),
                ],
                medications=[("furosemide", 30, "No"), ("heparin", 60, "No")],
                patient_id="ep3",
                stay_id=103,
                visit_id=2003,
                died=True,
                hr_base=86.0,
            ),
            _eicu_patient(
                range(48),
                diagnoses=[(10, "Primary", "428.0, I50.9")],
                medications=[("furosemide", 30, "No")],
                patient_id="ep4",
                stay_id=104,
                visit_id=2004,
                died=False,
                hr_base=72.0,
            ),
        ]
        samples = [s for p in patients for s in self.task(p)]
        self.assertEqual(len(samples), 4)
        dataset = create_sample_dataset(
            samples, self.task.input_schema, self.task.output_schema
        )
        graph = ConditionKnowledgeGraph.from_samples(
            dataset, visit_key="stay_id"
        )
        self.assertEqual(graph.conditions, ["ICD9:038", "ICD9:428"])

        model = KnowRare(
            dataset, temporal_key="dynamic", static_key="static", hidden_dim=8
        )
        batch = next(iter(get_dataloader(dataset, batch_size=len(dataset))))
        self.assertTrue(torch.isfinite(model.pretrain_loss(**batch)))

        model.set_domains(
            "ICD9:038", ["ICD9:428"], conditions=[s["condition"] for s in samples]
        )
        model.train()
        out = model(**batch)
        self.assertEqual(out["y_prob"].shape, (4, 1))
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertIn("loss_adv", out)
        out["loss"].backward()
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        self.assertGreater(len(grads), 0)
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


if __name__ == "__main__":
    unittest.main()
