"""Tests of the eICU acuity task, on small synthetic patients."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

import polars as pl
import torch
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import create_sample_dataset, eICUDataset, get_dataloader
from pyhealth.models import APRICOTM
from pyhealth.tasks import ICUAcuityEICU, ICUAcuityMIMIC4
from pyhealth.tasks.acuity_eicu import therapy_periods

ROOT = Path(__file__).parents[2]
CONFIG = yaml.safe_load(
    (ROOT / "pyhealth/datasets/configs/eicu.yaml").read_text()
)["tables"]
COLUMNS = [f"{t}/{c}" for t, cfg in CONFIG.items() for c in cfg["attributes"]]
LABELS = ICUAcuityEICU.LABELS
TABLES = [
    "lab", "vitalperiodic", "vitalaperiodic", "intakeoutput",
    "respiratorycharting", "nursecharting", "infusiondrug", "treatment",
    "careplangeneral",
]
NOREPI = "Norepinephrine (mcg/min)"
HOURS = (4.5, 8.5, 12.5, 15.0)


def _event(table, **attrs):
    row = {"event_type": table, "timestamp": None}
    row.update(
        {f"{table}/{k}": None if v is None else str(v) for k, v in attrs.items()}
    )
    return row


def _at(table, column, hour, stay_id, **attrs):
    offset = {column: round(hour * 60)}
    return _event(table, patientunitstayid=stay_id, **offset, **attrs)


def _vent(hour, label="PEEP", stay_id=1):
    return _at("respiratorycharting", "respchartoffset", hour, stay_id,
               respchartvaluelabel=label, respchartvalue=5)


def _plan(hour, value, group="Ventilation", stay_id=1):
    return _at("careplangeneral", "cplitemoffset", hour, stay_id,
               cplgroup=group, cplitemvalue=value)


def _drug(hour, name=NOREPI, rate=5, stay_id=1):
    return _at("infusiondrug", "infusionoffset", hour, stay_id,
               drugname=name, drugrate=rate)


def _crrt(hour, active=False, name="renal|dialysis|C V V H", stay_id=1):
    return _at("treatment", "treatmentoffset", hour, stay_id,
               treatmentstring=name, activeupondischarge=active)


def _blood(hour, volume, label="pRBCs", stay_id=1):
    return _at("intakeoutput", "intakeoutputoffset", hour, stay_id,
               celllabel=label, cellvaluenumeric=volume)


def _heart_rate(hour, stay_id=1, value=90):
    return _at("vitalperiodic", "observationoffset", hour, stay_id, heartrate=value)


def _rows(stay_id=1, *, hours=18.0, age="60", status="Alive", location="Home",
          vitals=True, hr_hours=HOURS, hospital_id=7):
    """One ICU stay: all six vitals at hour 0.5, heart rate at ``hr_hours``."""
    rows = [
        _event("patient", patientunitstayid=stay_id, hospitalid=hospital_id,
               gender="Female", age=age, admissionheight=165, admissionweight=70,
               unitdischargeoffset=round(hours * 60), unitdischargestatus=status,
               unitdischargelocation=location)
    ]
    if vitals:
        rows.append(
            _at("vitalperiodic", "observationoffset", 0.5, stay_id, heartrate=80,
                respiration=18, temperature=37, sao2=97, systemicsystolic=120,
                systemicdiastolic=70)
        )
    return rows + [_heart_rate(hour, stay_id) for hour in hr_hours]


def _patient(*extra, **stay):
    df = pl.from_dicts([*_rows(**stay), *extra], infer_schema_length=None)
    df = df.with_columns(
        pl.lit("p1").alias("patient_id"),
        pl.col("timestamp").cast(pl.Datetime("ms")),
        *(
            (pl.col(c) if c in df.columns else pl.lit(None)).cast(pl.String).alias(c)
            for c in COLUMNS
        ),
    )
    return Patient(patient_id="p1", data_source=df)


def _positives(sample):
    return {name for name, y in zip(LABELS, sample["acuity"]) if y}


def _labels(*extra, task=None, **stay):
    """The positive labels of windows 1 to 4 of an 18-hour stay."""
    return [
        _positives(s) for s in (task or ICUAcuityEICU())(_patient(*extra, **stay))
    ]


class TestTherapyPeriods(unittest.TestCase):
    def test_a_long_gap_splits_the_period(self):
        on = [(0, True), (1439, True)]
        self.assertEqual(therapy_periods(on, 1440), [(0, 1439)])
        on = [(0, True), (1440, True)]
        self.assertEqual(therapy_periods(on, 1440), [(0, 0), (1440, 1440)])
        self.assertEqual(therapy_periods(on), [(0, 1440)])

    def test_ends_at_the_next_off_observation(self):
        observed = [(90, False), (0, True), (60, True), (120, False)]
        self.assertEqual(therapy_periods(observed), [(0, 90)])

    def test_an_off_after_the_gap_does_not_extend_the_period(self):
        self.assertEqual(therapy_periods([(0, True), (2000, False)], 1440), [(0, 0)])

    def test_open_period_ends_at_the_last_observation(self):
        observed = [(0, False), (5, True), (50, True)]
        self.assertEqual(therapy_periods(observed), [(5, 50)])

    def test_on_wins_at_the_same_time(self):
        for pair in ([(0, True), (0, False)], [(0, False), (0, True)]):
            self.assertEqual(therapy_periods([*pair, (10, False)]), [(0, 10)])

    def test_never_on(self):
        self.assertEqual(therapy_periods([(0, False)]), [])
        self.assertEqual(therapy_periods([]), [])


class TestLabels(unittest.TestCase):
    def test_same_schema_as_mimic4(self):
        self.assertEqual(ICUAcuityEICU.LABELS, ICUAcuityMIMIC4.LABELS)
        self.assertEqual(ICUAcuityEICU.input_schema, ICUAcuityMIMIC4.input_schema)
        self.assertEqual(ICUAcuityEICU.output_schema, ICUAcuityMIMIC4.output_schema)

    def test_ventilation_and_vasopressor(self):
        # Ventilated in hours 5-10 (intervals 1 and 2), vasopressor in 13-14.
        labels = _labels(
            _vent(5), _vent(9), _plan(10, "Spontaneous - adequate"),
            _drug(13), _drug(14),
        )
        self.assertEqual(
            labels,
            [
                {"unstable", "stable_to_unstable", "mv_onset"},
                {"unstable"},
                {"unstable", "mv_stop", "vp_onset"},
                {"discharge", "vp_stop"},
            ],
        )

    def test_unstable_to_stable(self):
        labels = _labels(_drug(1), _drug(3))
        self.assertEqual(labels[0], {"stable", "unstable_to_stable", "vp_stop"})
        self.assertEqual(labels[1], {"stable"})

    def test_window_boundaries(self):
        # A period that ends at hour 8 sharp is absent from interval 2; one
        # that starts at hour 8 sharp is absent from interval 1.
        ends = _labels(_vent(5), _plan(8, "Spontaneous - adequate"))
        self.assertIn("mv_stop", ends[1])
        starts = _labels(_vent(8), _vent(9))
        self.assertEqual(starts[0], {"stable"})
        self.assertIn("mv_onset", starts[1])

    def test_care_plan_alone(self):
        labels = _labels(
            _plan(5, "Intubated/oral ETT", "Airway"),
            _plan(10, "Not intubated/normal airway", "Airway"),
        )
        self.assertIn("mv_onset", labels[0])
        self.assertIn("mv_stop", labels[2])
        for value in ("Non-invasive ventilation", "Spontaneous - tenuous", None):
            self.assertEqual(_labels(_plan(5, value))[0], {"stable"})

    def test_ventilation_entry_outranks_the_airway_entry(self):
        trach = _plan(5, "Intubated/trach-chronic", "Airway")
        breathing = _plan(5, "Spontaneous - adequate")
        for rows in ([trach, breathing], [breathing, trach]):
            self.assertEqual(_labels(*rows)[0], {"stable"})
            self.assertIn("mv_onset", _labels(*rows, _vent(5))[0])

    def test_without_care_plan(self):
        task = ICUAcuityEICU(use_care_plan=False)
        labels = _labels(_vent(5), _plan(6, "Intubated/oral ETT"), task=task)
        self.assertIn("mv_onset", labels[0])
        self.assertIn("mv_stop", labels[1])
        self.assertEqual(
            _labels(_plan(5, "Intubated/oral ETT"), task=task)[0], {"stable"}
        )

    def test_vasopressor_names(self):
        for name in (NOREPI, "EPINEPHrine(Adrenalin)STD 4 mg (mcg/min)",
                     "Levophed (mcg/min)", "Neo-Synephrine (mcg/min)",
                     "neo synephrine", "Vasopressin (units/min)",
                     "DOPamine STD 400 mg", "Phenylephrine ()"):
            self.assertIn("vp_onset", _labels(_drug(5, name))[0], name)
        for name in ("Dobutamine (mcg/kg/min)", "Propofol (mcg/kg/min)", None):
            self.assertEqual(_labels(_drug(5, name))[0], {"stable"}, name)

    def test_epinephrine_is_not_norepinephrine(self):
        # Stopping norepinephrine at hour 6 leaves epinephrine running.
        labels = _labels(
            _drug(5), _drug(5, "Epinephrine (mcg/min)"), _drug(6, rate=0),
            _drug(9, "Epinephrine (mcg/min)"),
        )
        self.assertIn("vp_onset", labels[0])
        self.assertEqual(labels[1], {"unstable"})
        self.assertIn("vp_stop", labels[2])

    def test_zero_rate_is_off(self):
        self.assertEqual(_labels(_drug(5, rate=0))[0], {"stable"})
        self.assertIn("vp_onset", _labels(_drug(5, rate=None))[0])
        labels = _labels(_drug(5), _drug(7, rate=0), _drug(13))
        self.assertIn("vp_stop", labels[1])
        self.assertIn("vp_onset", labels[2])

    def test_crrt(self):
        labels = _labels(_crrt(5), _crrt(9, name="renal|dialysis|C V V H D"))
        self.assertIn("crrt_onset", labels[0])
        self.assertEqual(labels[1], {"unstable"})
        self.assertIn("crrt_stop", labels[2])
        hemodialysis = _crrt(5, name="renal|dialysis|hemodialysis")
        self.assertEqual(_labels(hemodialysis)[0], {"stable"})

    def test_crrt_active_on_discharge_runs_to_discharge(self):
        labels = _labels(_crrt(5, active=True))
        self.assertIn("crrt_onset", labels[0])
        self.assertEqual(labels[1:], [{"unstable"}, {"unstable"}, {"discharge"}])

    def test_massive_transfusion_threshold(self):
        below = [_blood(1, 1000), _blood(5, 999)]
        self.assertEqual(_labels(*below)[0], {"stable"})
        # 2,000 mL, reached at hour 5; of any product, not of blood loss.
        reached = [_blood(1, 1000), _blood(5, 1000, "Volume-Transfuse plasma")]
        self.assertEqual(_labels(*reached)[0], {"unstable", "stable_to_unstable"})
        for label in ("Blood Loss", "Plasmalyte", "Plasma-Lyte A",
                      "PLASMA LYTE", "Cryoprecipitate",
                      "SN Total Blood Product Volume(ml)"):
            self.assertEqual(_labels(_blood(5, 3000, label))[0], {"stable"}, label)
        off = ICUAcuityEICU(include_massive_transfusion=False)
        self.assertEqual(_labels(*reached, task=off)[0], {"stable"})

    def test_transfusions_count_for_24_hours(self):
        hours = (4.5, 21.0, 25.0)
        near = _labels(_blood(1, 1000), _blood(25, 1000), hours=30, hr_hours=hours)
        self.assertTrue(any("unstable" in labels for labels in near))
        far = _labels(_blood(0.9, 1000), _blood(25, 1000), hours=30, hr_hours=hours)
        self.assertFalse(any("unstable" in labels for labels in far))

    def test_massive_transfusion_lasts_while_the_24_hour_total_does(self):
        def unstable(*rows):
            hours = tuple(range(1, 48, 4))
            samples = ICUAcuityEICU()(_patient(*rows, hours=48, hr_hours=hours))
            return [s["window"] for s in samples if "unstable" in _positives(s)]

        # Reached at hour 9; the first 1,000 mL are a day old at hour 25.
        reached = [_blood(1, 1000), _blood(9, 1000)]
        self.assertEqual(unstable(*reached), [2, 3, 4, 5, 6])
        # One more record at hour 21 keeps the total up until hour 33.
        self.assertEqual(unstable(*reached, _blood(21, 1000)), [2, 3, 4, 5, 6, 7, 8])
        # A volume above the threshold on its own lasts for the full 24 hours.
        self.assertEqual(unstable(_blood(1, 50), _blood(9, 2000)), list(range(2, 9)))


class TestOutcomesAndCohort(unittest.TestCase):
    def test_death(self):
        self.assertEqual(
            _labels(status="Expired", location="Death")[-1], {"deceased"}
        )
        self.assertEqual(_labels(status=None, location="Death")[-1], {"deceased"})

    def test_discharge_home_only(self):
        self.assertEqual(_labels(location="Floor")[-1], {"discharge"})
        task = ICUAcuityEICU(discharge_home_only=True)
        self.assertEqual(_labels(location="Home", task=task)[-1], {"discharge"})
        self.assertEqual(_labels(location="Floor", task=task)[-1], {"stable"})

    def test_unknown_outcome_drops_the_last_window(self):
        samples = ICUAcuityEICU()(_patient(status=None, location=None))
        self.assertEqual([s["window"] for s in samples], [1, 2, 3])

    def test_exclusions(self):
        self.assertEqual(len(_labels(hours=8, hr_hours=())), 1)
        self.assertEqual(_labels(hours=7.9), [])
        self.assertEqual(_labels(hours=30 * 24 + 1), [])
        self.assertEqual(_labels(age="17"), [])
        self.assertEqual(_labels(age=None), [])
        self.assertEqual(len(_labels(age="> 89")), 4)
        self.assertEqual(_labels(vitals=False), [])

    def test_vitals_outside_the_stay_do_not_count(self):
        before = _at("nursecharting", "nursingchartoffset", -1, 1,
                     nursingchartcelltypevalname="Temperature (C)",
                     nursingchartvalue=37)
        inside = _at("nursecharting", "nursingchartoffset", 1, 1,
                     nursingchartcelltypevalname="Temperature (C)",
                     nursingchartvalue=37)
        others = _at("vitalperiodic", "observationoffset", 0.5, 1, respiration=18,
                     sao2=97, systemicsystolic=120, systemicdiastolic=70)
        self.assertEqual(_labels(others, before, vitals=False), [])
        self.assertEqual(len(_labels(others, inside, vitals=False)), 4)

    def test_invalid_arguments(self):
        with self.assertRaises(ValueError):
            ICUAcuityEICU(window_hours=0)
        with self.assertRaises(ValueError):
            ICUAcuityEICU(window_hours=4, min_stay_hours=6)


class TestInputs(unittest.TestCase):
    def test_events_are_the_observation_window(self):
        samples = ICUAcuityEICU()(_patient(_heart_rate(4), _heart_rate(-1)))
        first, second = samples[0]["events"], samples[1]["events"]
        self.assertEqual(first["time"], [0.5] * 6)
        self.assertEqual(
            sorted(first["tokens"]), ["dbp", "hr", "o2sat", "resp", "sbp", "temp"]
        )
        # An event at hour 4 sharp belongs to the second window.
        self.assertEqual(second["time"], [4.0, 4.5])
        self.assertEqual(second["values"], [[90.0], [90.0]])
        self.assertEqual(samples[0]["static"], [60.0, 0.0, 165.0, 70.0])
        self.assertEqual(samples[0]["hospital_id"], 7)

    def test_event_times_are_exact_to_the_minute(self):
        # 247 minutes, in every table that measurements come from.
        time = 247 / 60
        rows = [
            _heart_rate(time),
            _at("vitalaperiodic", "observationoffset", time, 1, noninvasivemean=75),
            _at("lab", "labresultoffset", time, 1, labname="potassium", labresult=4),
            _at("intakeoutput", "intakeoutputoffset", time, 1, celllabel="Urine",
                cellvaluenumeric=100),
            _at("respiratorycharting", "respchartoffset", time, 1,
                respchartvaluelabel="FiO2", respchartvalue=40),
            _at("nursecharting", "nursingchartoffset", time, 1,
                nursingchartcelltypevalname="Temperature (C)", nursingchartvalue=37),
        ]
        events = ICUAcuityEICU()(_patient(*rows, hr_hours=()))[1]["events"]
        self.assertEqual(
            sorted(events["tokens"]), ["fio2", "hr", "k", "map", "temp", "urine"]
        )
        self.assertEqual(events["time"], [time] * 6)

    def test_later_records_do_not_change_the_inputs(self):
        later = [_heart_rate(8.1), _vent(8), _drug(8), _crrt(8, active=True),
                 _plan(8, "Intubated/oral ETT"), _blood(8, 5000)]
        plain = ICUAcuityEICU()(_patient())
        changed = ICUAcuityEICU()(_patient(*later))
        for before, after in zip(plain[:2], changed[:2]):
            self.assertEqual(before["events"], after["events"])
        self.assertNotEqual(plain[1]["acuity"], changed[1]["acuity"])

    def test_window_without_events_is_skipped(self):
        samples = ICUAcuityEICU()(_patient(hr_hours=(8.5,)))
        self.assertEqual([s["window"] for s in samples], [1, 3])


def _write_csvs(root, patients):
    """Writes the patients' rows as the eICU CSV files the task reads."""
    for table in ["patient", *TABLES]:
        config = CONFIG[table]
        columns = list(config["attributes"])
        if table == "patient":
            columns.append("uniquepid")
        rows = [
            {
                **{c: row.get(f"{table}/{c}") for c in config["attributes"]},
                "uniquepid": pid,
            }
            for pid, patient_rows in patients.items()
            for row in patient_rows
            if row["event_type"] == table
        ]
        pl.DataFrame(rows, schema=dict.fromkeys([*columns], pl.String)).write_csv(
            Path(root) / config["file_path"]
        )


class TestPipeline(unittest.TestCase):
    def test_missing_tables(self):
        def frame(tables):
            return pl.DataFrame(
                {"event_type": ["lab"], **{
                    c: pl.Series([None], dtype=pl.String)
                    for c in COLUMNS if c.split("/")[0] in tables}}
            ).lazy()

        without = [t for t in TABLES if t != "careplangeneral"]
        with self.assertRaisesRegex(ValueError, "careplangeneral"):
            ICUAcuityEICU().pre_filter(frame(without))
        ICUAcuityEICU(use_care_plan=False).pre_filter(frame(without))
        with self.assertRaisesRegex(ValueError, "infusiondrug"):
            ICUAcuityEICU().pre_filter(frame(["lab"]))

    def test_from_csv_files(self):
        # Through eICUDataset, whose pre-filter must keep the therapy rows.
        extra = [_vent(5), _vent(9), _plan(10, "Spontaneous - adequate"),
                 _drug(13), _crrt(13, active=True), _blood(9, 2500)]
        with tempfile.TemporaryDirectory() as root:
            _write_csvs(root, {"p1": [*_rows(1), *extra], "p2": _rows(2)})
            dataset = eICUDataset(root=root, tables=TABLES, cache_dir=f"{root}/cache",
                                  num_workers=1)
            samples = dataset.set_task(ICUAcuityEICU(), num_workers=1)
            by_window = {(s["stay_id"], s["window"]): s for s in samples}
            expected = _labels(*extra)
            self.assertEqual(len(by_window), 8)
            for j in range(1, 5):
                y = by_window[1, j]["acuity"].tolist()
                self.assertEqual(_positives({"acuity": y}), expected[j - 1])

    def test_samples_train_apricotm(self):
        torch.manual_seed(0)
        samples = ICUAcuityEICU()(_patient(_vent(5), _drug(13)))
        dataset = create_sample_dataset(
            samples=samples,
            input_schema=ICUAcuityEICU.input_schema,
            output_schema=ICUAcuityEICU.output_schema,
            dataset_name="acuity",
        )
        model = APRICOTM(dataset, static_key="static", embedding_dim=8,
                         hidden_dim=4, state_size=4)
        out = model(**next(iter(get_dataloader(dataset, batch_size=4))))
        self.assertEqual(out["y_prob"].shape, (4, 12))
        out["loss"].backward()
        grads = [p.grad for n, p in model.named_parameters() if n != "_dummy_param"]
        self.assertTrue(all(torch.isfinite(g).all() for g in grads))


class TestExampleHospitalSplit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = ROOT / "examples" / "apricotm_eicu_acuity.py"
        spec = importlib.util.spec_from_file_location("apricotm_eicu_acuity", path)
        cls.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.example)

    def test_parts(self):
        # Hospital 1 has 3 eligible stays, hospital 2 has 1; "mixed" has a
        # stay in both and is left out; the 5-hour stay does not count.
        patients = {f"a{i}": _rows(i, hospital_id=1) for i in range(2)}
        patients["b"] = _rows(10, hospital_id=2, hours=5)
        patients["mixed"] = [*_rows(20, hospital_id=1), *_rows(21, hospital_id=2)]
        with tempfile.TemporaryDirectory() as root:
            _write_csvs(root, patients)
            split = self.example.hospital_split(root, min_stays=3, seed=0)
        self.assertEqual(split.development, ("a0", "a1"))
        self.assertEqual(split.external, ("b",))
        index = {"a0": [0, 1], "a1": [2], "b": [3], "mixed": [4]}
        train, val, external = (p.tolist() for p in split.split_indices(index))
        self.assertEqual(sorted(train + val), [0, 1, 2])
        self.assertEqual(external, [3])
        self.assertEqual(split.to_dict()["kind"], "eicu_hospital")


if __name__ == "__main__":
    unittest.main()
