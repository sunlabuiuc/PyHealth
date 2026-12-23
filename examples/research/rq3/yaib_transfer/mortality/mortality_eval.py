"""Aggregate-only offline transfer on launcher-provided inputs."""

import csv
import gzip
import hashlib
import math
import pickle
from itertools import combinations
from types import SimpleNamespace as Box

import numpy as np
import polars as pl
from pyhealth.benchmarks.yaib_transfer import YAIBMortalityTransfer
from pyhealth.data import Patient
from pyhealth.datasets import MIMIC4EHRDataset
from pyhealth.metrics import binary_metrics_fn
from pyhealth.tasks import YAIBMortalityEICU, YAIBMortalityMIMIC4
from pyhealth.tasks import yaib_eicu as ya
from sklearn.linear_model import LogisticRegression

SEEDS = (42, 1337, 2024)
C = 1.0
HR = YAIBMortalityMIMIC4.DYNAMIC_FEATURES.index("hr")
AGE = YAIBMortalityMIMIC4.STATIC_FEATURES.index("age")
PARTS = ("train", "validation", "source_test", "target_test")
METRICS = ("roc_auc", "pr_auc", "ECE", "brier")
FILES = (
    "patient.csv.gz",
    "lab.csv.gz",
    "vitalPeriodic.csv.gz",
    "vitalAperiodic.csv.gz",
    "intakeOutput.csv.gz",
    "respiratoryCharting.csv.gz",
    "nurseCharting.csv.gz",
)
# The native loader executes the configured joins. Retain just the columns needed.
KEEP = {
    "patients": "gender anchor_age anchor_year",
    "admissions": "hadm_id race hospital_expire_flag deathtime",
    "icustays": "hadm_id stay_id outtime",
    "transfers": "hadm_id eventtype careunit",
    "labevents": "hadm_id itemid valuenum valueuom",
    "chartevents": "hadm_id stay_id itemid valuenum valueuom",
    "outputevents": "hadm_id stay_id itemid value valueuom",
}


def require(ok):
    if not ok:
        raise ValueError("inconsistent audit input")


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
    require(events["patient_id"].null_count() == 0)
    require(set(events["event_type"].unique()) == set(KEEP))
    return events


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


def _matrix(view: YAIBMortalityTransfer, part: str) -> tuple[np.ndarray, np.ndarray]:
    features, labels = [], []
    for x, y in view.batches(part, batch_size=13):
        # Packed values are first. YAIB mortality has exactly 25 bins per stay.
        hr = x["dynamic"][0][:, HR].reshape(len(y), 25).mean(dim=1)
        age = x["static"][0][:, AGE]
        features.append(np.column_stack((hr.numpy(), age.numpy())))
        labels.append(y.numpy().ravel())
    return np.concatenate(features), np.concatenate(labels).astype(int)


def cohort(mimic, eicu, cache):
    task = YAIBMortalityMIMIC4()
    frame = load(mimic, cache, task)
    m = [
        row
        for part in frame.partition_by("patient_id")
        for row in task(Patient(part["patient_id"][0], part))
    ]
    del frame
    task = YAIBMortalityEICU()
    e = [r for person in partition(eicu) for r in task(person)]
    return {"mimic4": m, "eicu": e}


def state(view, model):
    # Trusted in-process objects only. No state, identifiers or digests exported.
    return tuple(
        hashlib.sha256(pickle.dumps(obj, protocol=5)).digest()
        for obj in (view._processors, model)
    )


def _rank_reference(pos, neg, label_dtype):
    """Independent rank checks for at least one positive, with exact score ties."""
    positives = np.sort(pos, kind="stable")
    negatives = np.sort(neg, kind="stable")
    below = np.searchsorted(negatives, positives, side="left")
    scores = {}
    if len(neg):
        # Twice the pair credit is the sum of strict and inclusive ranks.
        through = np.searchsorted(negatives, positives, side="right")
        scores["roc_auc"] = math.fsum(below + through) / (2 * len(pos) * len(neg))

    # Every tied positive uses precision after including the entire tie block.
    hits = len(pos) - np.searchsorted(positives, positives, side="left")
    precision = hits / (hits + (len(neg) - below))
    if label_dtype.kind == "f":
        # Preserve the original floating-label mean's output precision.
        precision = precision.astype(label_dtype, copy=False)
    scores["pr_auc"] = math.fsum(precision) / len(pos)
    return scores


def metrics(y, p):
    require(y.shape == p.shape and len(y) > 0 and np.isin(y, [0, 1]).all())
    require(np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all())
    pos = p[y == 1]
    neg = p[y == 0]
    defined = ["ECE", "brier"]
    reasons = {}
    if len(pos) and len(neg):
        defined.append("roc_auc")
    else:
        reasons["roc_auc"] = "single class"
    if len(pos):
        defined.append("pr_auc")
    else:
        reasons["pr_auc"] = "no positive cases"
    native = binary_metrics_fn(y, p, metrics=defined)
    residual = np.zeros(20)
    for a, b in zip(y, p, strict=True):
        residual[sum(b > j / 20 for j in range(1, 20))] += int(a) - float(b)
    ref = {
        "ECE": sum(abs(residual)) / len(y),
        "brier": math.fsum(
            (float(a) - float(b)) ** 2 for a, b in zip(y, p, strict=True)
        )
        / len(y),
    }
    if "pr_auc" in defined:
        ref.update(_rank_reference(pos, neg, y.dtype))
    require(set(native) == set(ref))
    result = dict.fromkeys(METRICS)
    for k, v in ref.items():
        require(math.isclose(v, native[k], abs_tol=1e-12, rel_tol=0))
        result[k] = float(native[k])
    return {"scores": result, "undefined": reasons}


def assess(data, source, seed, observe=None):
    target = next(k for k in data if k != source)
    view = YAIBMortalityTransfer(**data, source=source, seed=seed)
    groups = [{key[0] for key in view.keys(s)} for s in PARTS]
    require(all(a.isdisjoint(b) for a, b in combinations(groups, 2)))
    for d, parts in ((source, PARTS[:3]), (target, PARTS[3:])):
        actual = [key for part in parts for key in view.keys(part)]
        expected = {
            ((d, str(r["patient_id"])), (d, str(r["stay_id"]))) for r in data[d]
        }
        require(
            set(actual) == expected and len(actual) == len(expected) == len(data[d])
        )
    patients = sorted({str(r["patient_id"]) for r in data[source]})
    n = len(patients)
    order = np.random.Generator(np.random.PCG64(seed)).permutation(n)
    cuts = [0, 8 * n // 10, 9 * n // 10, n]
    for i, group in enumerate(groups[:3]):
        require(group == {(source, patients[j]) for j in order[cuts[i] : cuts[i + 1]]})
    train = [r for r in data[source] if (source, str(r["patient_id"])) in groups[0]]
    for field, col in (("dynamic", HR), ("static", AGE)):
        raw = np.concatenate([np.asarray(r[field]["values"])[:, col] for r in train])
        stats = view._processors[field]._normalizers[0].statistics._stats
        require(bool(stats))
        for item in stats.values():
            actual = [item["mean"].ravel()[col], item["std"].ravel()[col]]
            require(
                np.allclose(
                    actual, [np.nanmean(raw), np.nanstd(raw)], rtol=1e-5, atol=1e-6
                )
            )
    x, y = _matrix(view, "train")
    out = {"source": source, "target": target, "seed": seed}
    if len(np.unique(y)) != 2:
        for part in PARTS[2:]:
            out[part] = {
                "scores": dict.fromkeys(METRICS),
                "undefined": dict.fromkeys(METRICS, "single-class training"),
            }
        return out
    model = LogisticRegression(
        C=C, solver="lbfgs", max_iter=300, tol=1e-10, random_state=seed
    ).fit(x, y)
    require(model.n_iter_.max() < 300 and model.classes_.tolist() == [0, 1])
    for proc in view._processors.values():
        for learner in (
            proc._normalizers[0].statistics,
            *proc._imputers[0].statistics.values(),
        ):
            for stats in learner._stats.values():
                for array in stats.values():
                    array.setflags(write=False)
    for a in (model.coef_, model.intercept_, model.classes_):
        a.setflags(write=False)
    frozen = state(view, model)
    for part in PARTS[2:]:
        require(state(view, model) == frozen)
        tx, ty = _matrix(view, part)
        probability = model.predict_proba(tx)[:, 1]
        out[part] = metrics(ty, probability)
        if observe is not None:
            observe(
                source, seed, part, [key[0] for key in view.keys(part)], ty, probability
            )
        require(state(view, model) == frozen)
    out["state_verified"] = True
    return out


def run(mimic, eicu, cache, mode, observe=None):
    for label in (0, 1):
        check = metrics(np.full(4, label), np.array([0.05, 0.1, 0.5, 0.95]))
        require(check["scores"]["roc_auc"] is None)
        require(check["scores"]["pr_auc"] == (1.0 if label else None))
    data = cohort(mimic, eicu, cache)
    runs = [assess(data, src, seed, observe) for src in data for seed in SEEDS]
    return {
        "scope": ("public demos only" if mode == "demo" else "full data")
        + "; retrospective stay-level engineering check",
        "source_patient_split": [0.8, 0.1, 0.1],
        "C": C,
        "tuning": False,
        "runs": runs,
    }
