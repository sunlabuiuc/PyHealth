"""Native YAIB calls without dataset-wide fitting."""

import csv
import gzip
from types import SimpleNamespace as Box

import polars as pl
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.tasks import YAIBAKIEICU, YAIBAKIMIMIC4
from pyhealth.tasks import yaib_eicu as ya

# Use the demo audit column projection for native hourly AKI extraction.
KEEP = {
    "patients": "gender anchor_age anchor_year",
    "admissions": "hadm_id race hospital_expire_flag deathtime",
    "icustays": "hadm_id stay_id outtime",
    "transfers": "hadm_id eventtype careunit",
    "labevents": "hadm_id itemid valuenum valueuom",
    "chartevents": "hadm_id stay_id itemid valuenum valueuom",
    "outputevents": "hadm_id stay_id itemid value valueuom",
}


def load(folder, cache, task):
    db = MIMIC4EHRDataset(
        root=str(folder),
        tables=["transfers", "labevents", "chartevents", "outputevents"],
        cache_dir=str(cache),
        num_workers=1,
    )
    cols = ["patient_id", "event_type", "timestamp", "_source_row"]
    cols += [f"{t}/{name}" for t, fields in KEEP.items() for name in fields.split()]
    events = task.pre_filter(db.load_data()).select(cols).collect()
    assert events["patient_id"].null_count() == 0
    assert set(events["event_type"].unique()) == set(KEEP)
    return events


def mimic(folder, cache):
    task = YAIBAKIMIMIC4()
    events = load(folder, cache, task)
    return [
        r
        for frame in events.partition_by("patient_id", maintain_order=True)
        for r in task(Patient(frame["patient_id"][0], frame))
    ]


# Selected-table adapter adapted from yaib_eicu_demo.py.
FILES = (
    "patient.csv.gz",
    "lab.csv.gz",
    "vitalPeriodic.csv.gz",
    "vitalAperiodic.csv.gz",
    "intakeOutput.csv.gz",
    "respiratoryCharting.csv.gz",
    "nurseCharting.csv.gz",
)


class Slice:
    def __init__(self, pid, blocks, index):
        self.patient_id = pid
        self.blocks = blocks
        self.index = index

    def get_events(self, event_type, return_df=False):
        frame = self.blocks[event_type]
        start, length = self.index[event_type].get(self.patient_id, (0, 0))
        frame = frame.slice(start, length)
        if return_df:
            return frame
        assert event_type == "patient"
        return [
            Box(
                event_type=event_type,
                attr_dict={k.split("/")[1]: v for k, v in rec.items()},
            )
            for rec in frame.iter_rows(named=True)
        ]


def read(path, name, wanted):
    with gzip.open(path, "rt", encoding="utf-8-sig") as f:
        cols = {k.lower(): k for k in next(csv.reader(f))}
    raw = pl.read_csv(
        path, columns=[cols[c] for c in sorted(wanted)], infer_schema=False
    )
    return raw.rename({k: name + "/" + k.lower() for k in raw.columns})


def partition(directory):
    stay = "patientunitstayid"
    name = "patient"
    wanted = {
        "uniquepid",
        "patientunitstayid",
        "unitdischargeoffset",
        "hospitalid",
        "unitdischargestatus",
        "age",
        "gender",
        "ethnicity",
        "admissionheight",
        "admissionweight",
    }
    table = read(directory / "patient.csv.gz", name, wanted)
    owners = table.select(
        pl.col("patient/" + stay).alias("sid"), pl.col("patient/uniquepid").alias("pid")
    )
    assert owners["sid"].n_unique() == owners.height and not owners["pid"].null_count()
    blocks, index = {}, {}
    for fname in FILES:
        name = fname.split(".")[0].lower()
        if name == "patient":
            frame = table.with_columns(pl.col("patient/uniquepid").alias("pid"))
        else:
            wanted = {stay, ya._TABLE_OFFSETS[name]}
            if name == "lab":
                wanted.update(("labname", "labresult", "labmeasurenameinterface"))
            else:
                for _, _, items in ya._DYNAMIC_FEATURES.values():
                    for item in items:
                        if item.table == name:
                            wanted.update(
                                k for k in (item.value_column, item.selector) if k
                            )
            raw = read(directory / fname, name, wanted)
            frame = raw.join(
                owners,
                left_on=name + "/" + stay,
                right_on="sid",
                how="inner",
                maintain_order="left",
            )
            assert frame.height == raw.height
            del raw
        blocks[name] = frame.rename({"pid": "patient_id"}).with_columns(
            pl.lit(name).alias("event_type"),
            pl.lit(None, dtype=pl.Datetime).alias("timestamp"),
        )
    assert set(blocks) == {"patient", *ya._TABLE_OFFSETS}
    # Offsets are native YAIB inputs. A stable null timestamp preserves file order.
    task = YAIBAKIEICU()
    events = pl.concat([f.lazy() for f in blocks.values()], how="diagonal")
    allowed = task.pre_filter(events)
    for name, frame in list(blocks.items()):
        cols = [c for c in frame.columns if c.startswith(name + "/")]
        frame = (
            allowed.filter(pl.col("event_type") == name)
            .select(pl.col("patient_id").alias("pid"), *cols)
            .collect(engine="streaming")
        )
        frame = frame.sort("pid", maintain_order=True)
        sizes = frame.group_by("pid", maintain_order=True).len()
        index[name] = {}
        start = 0
        for pid, size in sizes.iter_rows():
            index[name][pid] = (start, size)
            start += size
        assert start == frame.height
        blocks[name] = frame.drop("pid")
    assert set(blocks) == {"patient", *ya._TABLE_OFFSETS}
    for pid in index["patient"]:
        yield Slice(pid, blocks, index)


def eicu(folder):
    task = YAIBAKIEICU()
    return [row for patient in partition(folder) for row in task(patient)]
