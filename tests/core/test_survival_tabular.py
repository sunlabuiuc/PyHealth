"""Time-to-event tasks and loaders for Rotterdam, PBC (R), FLCHAIN and NWTCO."""

import types

import pytest

from pyhealth.datasets import (
    FLChainDataset,
    MGUS2Dataset,
    NWTCODataset,
    PBCRDataset,
    RotterdamDataset,
)
from pyhealth.tasks import (
    CompetingRisksMGUS2,
    CompetingRisksPBCR,
    CompetingRisksRotterdam,
    SurvivalTimeToEventFLChain,
    SurvivalTimeToEventNWTCO,
    SurvivalTimeToEventPBCR,
    SurvivalTimeToEventRotterdamOS,
    SurvivalTimeToEventRotterdamRFS,
)
from pyhealth.tasks.survival_tabular import DAYS_PER_YEAR, _level, _number

TASKS = [
    SurvivalTimeToEventRotterdamOS, SurvivalTimeToEventRotterdamRFS, SurvivalTimeToEventPBCR,
    SurvivalTimeToEventFLChain, SurvivalTimeToEventNWTCO,
]


def _patient(table, **row):
    event = types.SimpleNamespace(attr_dict={k: str(v) for k, v in row.items()})
    return types.SimpleNamespace(patient_id="p1", get_events=lambda name: [event] if name == table else [])


ROTTERDAM = dict(year=1992, age=74, meno=1, size="20-50", grade=3, nodes=2, pgr=35, er=291, hormon=0, chemo=0, rtime=1000, recur=0, dtime=1800, death=1)
PBC = {"id": 1, "time": 400, "status": 2, "trt": 1, "age": 58.8, "sex": "f", "ascites": 1, "hepato": 1, "spiders": 1, "edema": 1, "bili": 14.5,
       "chol": 261, "albumin": 2.6, "copper": 156, "alk.phos": 1718, "ast": 137.95, "trig": 172, "platelet": 190, "protime": 12.2, "stage": 4}
FLCHAIN = {"age": 97, "sex": "F", "sample.yr": 1997, "kappa": 5.7, "lambda": 4.86, "flc.grp": 10, "creatinine": 1.7, "mgus": 0, "futime": 85, "death": 1, "chapter": "Circulatory"}
NWTCO = {"seqno": 1, "instit": 2, "histol": 2, "stage": 1, "study": 3, "rel": 0, "edrel": 6075, "age": 25, "in.subcohort": "FALSE"}


def test_number_and_level_parsing():
    assert _number("NA") is None and _number("") is None and _number(None) is None and _number("x") is None
    assert _number("3.5") == 3.5 and _number(True) == 1.0 and _number("TRUE") == 1.0 and _number("FALSE") == 0.0
    assert _number("inf") is None
    assert _level(2.0) == "2" and _level("2") == "2" and _level("<=20") == "<=20" and _level("NA") is None


def test_rotterdam_overall_and_recurrence_free_survival():
    os_sample = SurvivalTimeToEventRotterdamOS()(_patient("rotterdam", **ROTTERDAM))[0]
    assert os_sample["duration"] == [pytest.approx(1800 / DAYS_PER_YEAR)] and os_sample["event"] == [1.0]
    rfs = SurvivalTimeToEventRotterdamRFS()(_patient("rotterdam", **ROTTERDAM))[0]
    # a death after the last recurrence follow-up is counted at the time of death, never earlier
    assert rfs["duration"] == [pytest.approx(1800 / DAYS_PER_YEAR)] and rfs["event"] == [1.0]
    relapse = SurvivalTimeToEventRotterdamRFS()(_patient("rotterdam", **{**ROTTERDAM, "recur": 1}))[0]
    assert relapse["duration"] == [pytest.approx(1000 / DAYS_PER_YEAR)] and relapse["event"] == [1.0]
    censored = SurvivalTimeToEventRotterdamRFS()(_patient("rotterdam", **{**ROTTERDAM, "recur": 0, "death": 0, "rtime": 1800}))[0]
    assert censored["event"] == [0.0]
    names = SurvivalTimeToEventRotterdamOS.feature_names()
    assert len(os_sample["features"]) == len(names) == 11 and names[-2:] == ["size=20-50", "size=>50"]
    assert os_sample["features"][-2:] == [1.0, 0.0]


def test_pbc_death_is_the_event_and_transplant_censors():
    sample = SurvivalTimeToEventPBCR()(_patient("pbc_r", **PBC))[0]
    assert sample["event"] == [1.0] and sample["duration"] == [pytest.approx(400 / DAYS_PER_YEAR)]
    transplant = SurvivalTimeToEventPBCR()(_patient("pbc_r", **{**PBC, "status": 1}))[0]
    assert transplant["event"] == [0.0]
    assert len(sample["features"]) == len(SurvivalTimeToEventPBCR.feature_names())


def test_incomplete_records_are_dropped():
    assert SurvivalTimeToEventPBCR()(_patient("pbc_r", **{**PBC, "chol": "NA"})) == []
    assert SurvivalTimeToEventPBCR()(_patient("pbc_r", **{**PBC, "trt": "NA"})) == []
    assert SurvivalTimeToEventFLChain()(_patient("flchain", **{**FLCHAIN, "creatinine": "NA"})) == []
    assert SurvivalTimeToEventFLChain()(_patient("flchain", **{**FLCHAIN, "sex": "X"})) == []           # a level the task does not know


def test_flchain_and_nwtco():
    fl = SurvivalTimeToEventFLChain()(_patient("flchain", **FLCHAIN))[0]
    assert fl["event"] == [1.0] and fl["features"][:2] == [97.0, 1997.0] and fl["features"][-1] == 0.0     # sex=M indicator
    assert len(fl["features"]) == len(SurvivalTimeToEventFLChain.feature_names()) == 8
    nw = SurvivalTimeToEventNWTCO()(_patient("nwtco", **NWTCO))[0]
    assert nw["event"] == [0.0] and nw["duration"] == [pytest.approx(6075 / DAYS_PER_YEAR)]
    assert len(nw["features"]) == len(SurvivalTimeToEventNWTCO.feature_names())
    assert SurvivalTimeToEventNWTCO.feature_names() == ["age", "instit=2", "histol=2", "stage=2", "stage=3", "stage=4", "study=4"]


def test_a_zero_follow_up_gets_one_day():
    sample = SurvivalTimeToEventFLChain()(_patient("flchain", **{**FLCHAIN, "futime": 0}))[0]
    assert sample["duration"] == [pytest.approx(1 / DAYS_PER_YEAR)]


def test_a_patient_needs_exactly_one_record():
    patient = types.SimpleNamespace(patient_id="p", get_events=lambda name: [])
    with pytest.raises(ValueError, match="exactly one"):
        SurvivalTimeToEventFLChain()(patient)


def test_schemas_match_the_other_survival_tasks():
    for task in TASKS:
        assert task.input_schema == {"features": "tensor"} and task.output_schema == {"duration": "tensor", "event": "tensor"}
        assert task.task_name == task.__name__


def _write(path, header, rows):
    path.write_text(header + "\n" + "\n".join(rows) + "\n")


def test_the_loaders_read_a_csv_and_feed_the_task(tmp_path):
    flchain = tmp_path / "flchain"; flchain.mkdir()
    _write(flchain / "flchain.csv", "rownames,age,sex,sample.yr,kappa,lambda,flc.grp,creatinine,mgus,futime,death,chapter",
           ["1,97,F,1997,5.7,4.86,10,1.7,0,85,1,Circulatory", "2,55,M,2003,0.8,1.1,1,0.9,0,4000,0,NA", "3,60,F,1999,1.1,1.5,3,NA,0,3000,0,NA"])
    ds = FLChainDataset(root=str(flchain), tables=["flchain"], cache_dir=str(tmp_path / "cache1"))
    samples = ds.set_task(SurvivalTimeToEventFLChain())
    assert len(samples) == 2                                                  # the third patient has no creatinine
    nwtco = tmp_path / "nwtco"; nwtco.mkdir()
    _write(nwtco / "nwtco.csv", "rownames,seqno,instit,histol,stage,study,rel,edrel,age,in.subcohort",
           ["1,1,2,2,1,3,0,6075,25,FALSE", "2,2,1,1,2,3,1,1000,50,TRUE"])
    ds = NWTCODataset(root=str(nwtco), tables=["nwtco"], cache_dir=str(tmp_path / "cache2"))
    assert len(ds.set_task(SurvivalTimeToEventNWTCO())) == 2
    pbc = tmp_path / "pbc"; pbc.mkdir()
    cols = ",".join(["rownames"] + list(PBC))
    _write(pbc / "pbc_r.csv", cols, ["1," + ",".join(str(v) for v in PBC.values())])
    ds = PBCRDataset(root=str(pbc), tables=["pbc_r"], cache_dir=str(tmp_path / "cache3"))
    assert len(ds.set_task(SurvivalTimeToEventPBCR())) == 1


def test_the_loaders_check_their_arguments(tmp_path):
    with pytest.raises(FileNotFoundError, match="flchain.csv"):
        FLChainDataset(root=str(tmp_path), tables=["flchain"])
    (tmp_path / "nwtco.csv").write_text("rownames\n1\n")
    with pytest.raises(ValueError, match="supports only"):
        NWTCODataset(root=str(tmp_path), tables=["other"])


def test_the_rotterdam_loader_feeds_the_tasks(tmp_path):
    root = tmp_path / "rotterdam"
    root.mkdir()
    columns = ["rownames", "pid", *(k for k in ROTTERDAM if k != "pid")]
    values = {**ROTTERDAM, "rownames": 1, "pid": 1}
    _write(root / "rotterdam.csv", ",".join(columns), [",".join(str(values[c]) for c in columns)])
    ds = RotterdamDataset(root=str(root), cache_dir=str(tmp_path / "cache"))
    for task in (SurvivalTimeToEventRotterdamOS(), SurvivalTimeToEventRotterdamRFS()):
        assert len(ds.set_task(task)) == 1


def _tcga_patient(**row):
    import types

    event = types.SimpleNamespace(attr_dict=row)
    return types.SimpleNamespace(patient_id="TCGA-XX-0001", get_events=lambda table: [event])


def test_tcga_embedding_duration_in_years_and_event():
    import json

    from pyhealth.tasks import SurvivalTimeToEventTCGA

    (sample,) = SurvivalTimeToEventTCGA()(_tcga_patient(cohort="TCGA-BRCA", duration="730.5", event="1", embedding=json.dumps([0.5] * 256)))
    assert len(sample["features"]) == 256
    assert abs(sample["duration"][0] - 2.0) < 1e-3
    assert sample["event"] == [1.0] and sample["cohort"] == "TCGA-BRCA"


def test_tcga_missing_or_broken_records_are_left_out():
    from pyhealth.tasks import SurvivalTimeToEventTCGA

    task = SurvivalTimeToEventTCGA()
    assert task(_tcga_patient(cohort="X", duration="10", event="0", embedding="not json")) == []
    assert task(_tcga_patient(cohort="X", duration="", event="0", embedding="[1.0]")) == []
    assert task(_tcga_patient(cohort="X", duration="10", event="0", embedding="[NaN]")) == []


MGUS2 = {"id": 1, "age": 70, "sex": "M", "dxyr": 1981, "hgb": 13.1, "creat": 1.3, "mspike": 0.5, "ptime": 30, "pstat": 0, "futime": 40, "death": 1}


def _outcome(task, table, **row):
    (sample,) = task()(_patient(table, **row))
    return sample["duration"][0] * DAYS_PER_YEAR, sample["event"][0]


@pytest.mark.parametrize("change, days, cause", [
    ({"recur": 1, "death": 1}, 1000, 1.0),  # recurrence comes first
    ({"recur": 0, "death": 1}, 1800, 2.0),  # death without recurrence, at the time of death
    ({"recur": 0, "death": 0}, 1800, 0.0),
])
def test_rotterdam_competing_risks(change, days, cause):
    assert _outcome(CompetingRisksRotterdam, "rotterdam", **{**ROTTERDAM, **change}) == (pytest.approx(days), cause)


def test_pbc_competing_risks_keeps_transplant_and_death_apart():
    for status, cause in ((0, 0.0), (1, 1.0), (2, 2.0)):
        assert _outcome(CompetingRisksPBCR, "pbc_r", **{**PBC, "status": status}) == (pytest.approx(400), cause)
    assert CompetingRisksPBCR()(_patient("pbc_r", **{**PBC, "status": 3})) == []


def test_mgus2_competing_risks_in_months():
    month = DAYS_PER_YEAR / 12
    assert _outcome(CompetingRisksMGUS2, "mgus2", **MGUS2) == (pytest.approx(40 * month), 2.0)
    assert _outcome(CompetingRisksMGUS2, "mgus2", **{**MGUS2, "death": 0}) == (pytest.approx(40 * month), 0.0)
    assert _outcome(CompetingRisksMGUS2, "mgus2", **{**MGUS2, "pstat": 1}) == (pytest.approx(30 * month), 1.0)
    assert CompetingRisksMGUS2()(_patient("mgus2", **{**MGUS2, "hgb": "NA"})) == []


def test_the_mgus2_loader_reads_a_csv_and_feeds_the_task(tmp_path):
    root = tmp_path / "mgus2"; root.mkdir()
    _write(root / "mgus2.csv", ",".join(["rownames", *MGUS2]),
           ["1," + ",".join(str(v) for v in MGUS2.values()), "2," + ",".join(str(v) for v in {**MGUS2, "id": 2, "creat": "NA"}.values())])
    ds = MGUS2Dataset(root=str(root), tables=["mgus2"], cache_dir=str(tmp_path / "cache"))
    assert len(ds.set_task(CompetingRisksMGUS2())) == 1
