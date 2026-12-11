"""KnowRare rare-condition ICU mortality on MIMIC-III and eICU.

Demonstrates ``KnowRareICUMortalityMIMIC3`` and ``KnowRareICUMortalityEICU``
paired with :class:`~pyhealth.models.KnowRare`: extracting 24-hour ICU
samples with principal/primary condition and graph metadata, building the
:class:`~pyhealth.models.knowrare.ConditionKnowledgeGraph` on the training
split only, selecting a rare target condition via
:func:`~pyhealth.tasks.knowrare_mimic4.select_rare_conditions`, running
condition-agnostic ``model.pretrain(...)`` on all training patients,
fine-tuning on ``target + sources`` with adversarial domain adaptation, and
evaluating specifically on target-condition validation patients.

Data:
    - Real runs use MIMIC-III v1.4 (credentialed,
      https://physionet.org/content/mimiciii/1.4/) or eICU-CRD v2.0
      (credentialed, https://physionet.org/content/eicu-crd/2.0/). Note
      that retaining the full ``medication`` (~7.5M rows on eICU) or
      ``prescriptions`` table for graph construction increases RAM usage.
    - Without credentials, omit ``--root`` to run a fast synthetic smoke
      pipeline with disjoint train/validation patients offline. Synthetic
      metrics only confirm the code path runs and carry no clinical meaning.

Usage:
    # Offline synthetic smoke run (default, no credentials required):
    python examples/mortality_prediction/knowrare_mimic3_eicu.py

    # Real MIMIC-III v1.4:
    python examples/mortality_prediction/knowrare_mimic3_eicu.py \\
        --dataset mimic3 --root /path/to/mimic-iii/1.4 --epochs 5

    # Real eICU-CRD v2.0:
    python examples/mortality_prediction/knowrare_mimic3_eicu.py \\
        --dataset eicu --root /path/to/eicu-crd/2.0 --epochs 5
"""

import argparse
from datetime import datetime, timedelta
from pathlib import Path

import polars as pl
import torch
import yaml

from pyhealth.data import Patient
from pyhealth.datasets import (
    MIMIC3Dataset,
    PatientSplit,
    create_sample_dataset,
    eICUDataset,
    get_dataloader,
)
from pyhealth.models import KnowRare
from pyhealth.models.knowrare import (
    ConditionKnowledgeGraph,
    TuckER,
    select_source_conditions,
)
from pyhealth.tasks import KnowRareICUMortalityEICU, KnowRareICUMortalityMIMIC3
from pyhealth.tasks.knowrare_mimic4 import select_rare_conditions
from pyhealth.trainer import Trainer

T0 = datetime(2150, 1, 1, 8, 0, 0)


def _build_mimic3_patients(specs) -> list[Patient]:
    """Builds minimal synthetic MIMIC-III patients from tuple specs."""

    def _ev(et, ts, **attrs):
        row = {"event_type": et, "timestamp": ts}
        for k, v in attrs.items():
            row[f"{et}/{k}"] = None if v is None else str(v)
        return row

    def _fmt(t):
        return t.strftime("%Y-%m-%d %H:%M:%S")

    patients = []
    for pid, hadm_id, stay_id, diags, drugs, died, hr_base in specs:
        admit = T0 - timedelta(hours=10)
        disch = T0 + timedelta(hours=60)
        death = _fmt(T0 + timedelta(hours=48)) if died else None
        rows = [
            _ev(
                "patients",
                None,
                dob=_fmt(T0 - timedelta(days=365 * 62)),
                gender="M",
            ),
            _ev(
                "admissions",
                admit,
                hadm_id=hadm_id,
                dischtime=_fmt(disch),
                deathtime=death,
                hospital_expire_flag=died,
            ),
            _ev(
                "transfers",
                admit,
                hadm_id=hadm_id,
                eventtype="admit",
                curr_careunit="MICU",
            ),
            _ev(
                "transfers",
                disch,
                hadm_id=hadm_id,
                eventtype="discharge",
                curr_careunit="MICU" if died else None,
            ),
            _ev(
                "icustays",
                T0,
                icustay_id=stay_id,
                hadm_id=hadm_id,
                first_careunit="MICU",
                outtime=_fmt(T0 + timedelta(hours=48)),
            ),
        ]
        for hour in range(48):
            rows.append(
                _ev(
                    "chartevents",
                    T0 + timedelta(hours=hour, minutes=5),
                    icustay_id=stay_id,
                    hadm_id=hadm_id,
                    itemid=220045,
                    valuenum=hr_base + (hour % 5),
                    valueuom="bpm",
                )
            )
        for code, seq in diags:
            rows.append(
                _ev(
                    "diagnoses_icd",
                    disch,
                    hadm_id=hadm_id,
                    icd9_code=code,
                    seq_num=seq,
                )
            )
        for drug in drugs:
            rows.append(_ev("prescriptions", T0, hadm_id=hadm_id, drug=drug))
        raw = pl.from_dicts(rows, infer_schema_length=None)
        df = raw.with_columns(
            pl.lit(pid).alias("patient_id"),
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(pl.col(c).cast(pl.String) for c in raw.columns if "/" in c),
        )
        patients.append(Patient(patient_id=pid, data_source=df))
    return patients


def _synthetic_mimic3_splits() -> tuple[list[Patient], list[Patient]]:
    """Disjoint synthetic train (6) and validation (3) MIMIC-III patients."""
    train_specs = [
        ("p1", 1, 11, [("0389", 1), ("4280", 2)], ["heparin", "vanc"], 1, 95),
        ("p2", 2, 12, [("0389", 1), ("4280", 2)], ["heparin"], 0, 72),
        ("p3", 3, 13, [("4280", 1), ("0389", 2)], ["lasix", "heparin"], 1, 88),
        ("p4", 4, 14, [("4280", 1)], ["lasix"], 0, 70),
        ("p5", 5, 15, [("5849", 1), ("4280", 2)], ["lasix", "insulin"], 1, 90),
        ("p6", 6, 16, [("5849", 1)], ["insulin"], 0, 68),
    ]
    val_specs = [
        ("p7", 7, 17, [("0389", 1)], ["heparin"], 1, 92),
        ("p8", 8, 18, [("0389", 1)], ["heparin"], 0, 74),
        ("p9", 9, 19, [("4280", 1)], ["lasix"], 0, 71),
    ]
    return _build_mimic3_patients(train_specs), _build_mimic3_patients(val_specs)


def _build_eicu_patients(specs) -> list[Patient]:
    """Builds minimal synthetic eICU patients from tuple specs."""
    cfg_path = (
        Path(__file__).resolve().parents[2]
        / "pyhealth"
        / "datasets"
        / "configs"
        / "eicu.yaml"
    )
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    all_cols = [
        f"{table}/{col}"
        for table, spec in cfg["tables"].items()
        for col in spec["attributes"]
    ]

    def _ev(et, **attrs):
        row = {"event_type": et, "timestamp": None}
        for k, v in attrs.items():
            row[f"{et}/{k}"] = None if v is None else str(v)
        return row

    patients = []
    for pid, visit_id, stay_id, diags, drugs, died, hr_base in specs:
        rows = [
            _ev(
                "patient",
                patientunitstayid=stay_id,
                patienthealthsystemstayid=visit_id,
                hospitalid=1,
                age="64",
                gender="Female",
                admissionheight="168",
                admissionweight="72",
                unitdischargeoffset=48 * 60,
                unitdischargestatus="Expired" if died else "Alive",
            )
        ]
        for hour in range(48):
            rows.append(
                _ev(
                    "vitalperiodic",
                    patientunitstayid=stay_id,
                    observationoffset=hour * 60 + 10,
                    heartrate=hr_base + (hour % 5),
                )
            )
        for idx, (priority, code) in enumerate(diags):
            rows.append(
                _ev(
                    "diagnosis",
                    patientunitstayid=stay_id,
                    diagnosisoffset=10 + idx * 10,
                    diagnosispriority=priority,
                    icd9code=code,
                )
            )
        for idx, drug in enumerate(drugs):
            rows.append(
                _ev(
                    "medication",
                    patientunitstayid=stay_id,
                    drugname=drug,
                    drugstartoffset=30 + idx * 10,
                    drugordercancelled="No",
                )
            )
        raw = pl.from_dicts(rows, infer_schema_length=None)
        df = raw.with_columns(
            pl.lit(pid).alias("patient_id"),
            pl.col("timestamp").cast(pl.Datetime("ms")),
            *(
                (pl.col(c) if c in raw.columns else pl.lit(None))
                .cast(pl.String)
                .alias(c)
                for c in all_cols
            ),
        )
        patients.append(Patient(patient_id=pid, data_source=df))
    return patients


def _synthetic_eicu_splits() -> tuple[list[Patient], list[Patient]]:
    """Disjoint synthetic train (6) and validation (3) eICU patients."""
    train_specs = [
        (
            "ep1",
            1001,
            101,
            [("Primary", "038.9, A41.9"), ("Major", "428.0, I50.9")],
            ["heparin", "vanc"],
            True,
            95,
        ),
        ("ep2", 1002, 102, [("Primary", "038.9, A41.9")], ["heparin"], False, 72),
        (
            "ep3",
            1003,
            103,
            [("Primary", "428.0, I50.9"), ("Major", "038.9, A41.9")],
            ["lasix", "heparin"],
            True,
            88,
        ),
        ("ep4", 1004, 104, [("Primary", "428.0, I50.9")], ["lasix"], False, 70),
        (
            "ep5",
            1005,
            105,
            [("Primary", "584.9, N17.9"), ("Major", "428.0, I50.9")],
            ["lasix", "insulin"],
            True,
            90,
        ),
        ("ep6", 1006, 106, [("Primary", "584.9, N17.9")], ["insulin"], False, 68),
    ]
    val_specs = [
        ("ep7", 1007, 107, [("Primary", "038.9, A41.9")], ["heparin"], True, 92),
        ("ep8", 1008, 108, [("Primary", "038.9, A41.9")], ["heparin"], False, 74),
        ("ep9", 1009, 109, [("Primary", "428.0, I50.9")], ["lasix"], False, 71),
    ]
    return _build_eicu_patients(train_specs), _build_eicu_patients(val_specs)


def _run_pipeline(
    name: str,
    train_ds,
    val_ds,
    epochs: int,
    hidden_dim: int,
    visit_key: str,
    synthetic: bool,
) -> None:
    conditions = [s["condition"] for s in train_ds]
    labels = [int(s["mortality"].item()) for s in train_ds]
    patient_ids = [s["patient_id"] for s in train_ds]
    num_patients = len(set(patient_ids))

    # Paper uses n=10, min_patients=10, max_prevalence=1/2000 (which requires
    # >20,000 unique training patients); relaxed only for synthetic smoke mode.
    min_patients = 1 if synthetic else 10
    max_prevalence = None if synthetic else 1 / 2000
    rare = select_rare_conditions(
        conditions,
        labels,
        num_patients=num_patients,
        patient_ids=patient_ids,
        n=1 if synthetic else 10,
        min_patients=min_patients,
        max_prevalence=max_prevalence,
    )
    if not rare:
        print(
            f"[{name}] No qualifying rare conditions found "
            f"(train_patients={num_patients}, min_patients={min_patients}, "
            f"max_prevalence={max_prevalence}). Note that count >= 10 with "
            "count / N < 1/2000 requires N > 20,000 unique training patients."
        )
        return

    # Demo keeps every edge (1.0); the paper keeps the top 50% (0.5).
    top_ratio = 1.0 if synthetic else 0.5
    graph = ConditionKnowledgeGraph.from_samples(
        train_ds,
        visit_key=visit_key,
        record_top_ratio=top_ratio,
        drug_top_ratio=top_ratio,
    )
    triples = graph.triples()
    tucker = TuckER(
        len(graph.conditions), len(graph.relations), entity_dim=8, relation_dim=4
    )
    tucker.fit(triples, epochs=20, lr=0.01, batch_size=4, seed=0)

    target = rare[0]
    # Paper selects int(0.1 * N) + 1 source conditions (1 in synthetic smoke).
    k_sources = 1 if synthetic else int(0.1 * len(graph.conditions)) + 1
    sources = select_source_conditions(
        tucker.entity_embeddings, graph.conditions, target, k=k_sources
    )
    print(
        f"[{name}] conditions={graph.conditions} | target={target} | "
        f"sources={sources}"
    )

    model = KnowRare(
        train_ds, temporal_key="dynamic", static_key="static", hidden_dim=hidden_dim
    )
    all_train_loader = get_dataloader(train_ds, batch_size=4, shuffle=True)
    all_val_loader = get_dataloader(val_ds, batch_size=4, shuffle=False)

    # Stage 1: condition-agnostic self-supervised pre-training on all patients.
    model.pretrain(all_train_loader, all_val_loader, epochs=epochs, patience=None)

    # Stage 2: adversarial domain adaptation restricted to target + sources.
    active_domains = {target, *sources}
    domain_idx = [i for i, c in enumerate(conditions) if c in active_domains]
    domain_train_ds = train_ds.subset(domain_idx)
    domain_conditions = [conditions[i] for i in domain_idx]
    model.set_domains(target, sources, conditions=domain_conditions)
    domain_train_loader = get_dataloader(domain_train_ds, batch_size=4, shuffle=True)

    target_val_idx = [i for i, s in enumerate(val_ds) if s["condition"] == target]
    target_val_labels = {int(val_ds[i]["mortality"].item()) for i in target_val_idx}
    has_target_eval = len(target_val_idx) > 0 and len(target_val_labels) >= 2
    target_val_loader = (
        get_dataloader(val_ds.subset(target_val_idx), batch_size=4, shuffle=False)
        if target_val_idx
        else None
    )

    trainer = Trainer(model=model, enable_logging=False)
    trainer.train(
        train_dataloader=domain_train_loader,
        val_dataloader=target_val_loader if has_target_eval else None,
        epochs=epochs,
    )
    note = " (synthetic smoke only)" if synthetic else ""
    if has_target_eval:
        metrics = trainer.evaluate(target_val_loader)
        print(f"[{name}] target-condition ({target}) val metrics{note}:", metrics)
    else:
        print(
            f"[{name}] Skipping target-only ROC-AUC for {target} "
            f"(target val samples={len(target_val_idx)}, "
            f"classes={sorted(target_val_labels)})."
        )


def _fit_synthetic_datasets(task, train_patients, val_patients):
    """Fits processors on training patients only, then transforms val patients."""
    train_samples = [s for p in train_patients for s in task(p)]
    val_samples = [s for p in val_patients for s in task(p)]
    train_ds = create_sample_dataset(
        train_samples, task.input_schema, task.output_schema
    )
    val_ds = create_sample_dataset(
        val_samples,
        task.input_schema,
        task.output_schema,
        input_processors=train_ds.input_processors,
        output_processors=train_ds.output_processors,
    )
    return train_ds, val_ds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=["both", "mimic3", "eicu"],
        default="both",
        help="Which dataset task to run (default: both in synthetic mode).",
    )
    parser.add_argument(
        "--root",
        type=str,
        default=None,
        help="Path to credentialed MIMIC-III 1.4 or eICU 2.0 root directory.",
    )
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--hidden-dim", type=int, default=16)
    args = parser.parse_args()

    torch.manual_seed(0)

    if args.root is None:
        if args.dataset in ("both", "mimic3"):
            train_p, val_p = _synthetic_mimic3_splits()
            train_ds, val_ds = _fit_synthetic_datasets(
                KnowRareICUMortalityMIMIC3(), train_p, val_p
            )
            _run_pipeline(
                "MIMIC-III (synthetic)",
                train_ds,
                val_ds,
                args.epochs,
                args.hidden_dim,
                visit_key="hadm_id",
                synthetic=True,
            )

        if args.dataset in ("both", "eicu"):
            train_p, val_p = _synthetic_eicu_splits()
            train_ds, val_ds = _fit_synthetic_datasets(
                KnowRareICUMortalityEICU(), train_p, val_p
            )
            _run_pipeline(
                "eICU (synthetic)",
                train_ds,
                val_ds,
                args.epochs,
                args.hidden_dim,
                visit_key="stay_id",
                synthetic=True,
            )
        return

    # Note: PatientSplit is unstratified; the paper stratifies per condition.
    if args.dataset == "mimic3":
        dataset = MIMIC3Dataset(
            root=args.root,
            tables=[
                "labevents",
                "chartevents",
                "outputevents",
                "transfers",
                "diagnoses_icd",
                "prescriptions",
            ],
        )
        train_ds, val_ds, _ = dataset.set_task(
            KnowRareICUMortalityMIMIC3(),
            split=PatientSplit(ratios=(0.67, 0.16, 0.17), seed=0),
        )
        _run_pipeline(
            "MIMIC-III",
            train_ds,
            val_ds,
            args.epochs,
            args.hidden_dim,
            visit_key="hadm_id",
            synthetic=False,
        )
    elif args.dataset == "eicu":
        dataset = eICUDataset(
            root=args.root,
            tables=[
                "lab",
                "vitalperiodic",
                "vitalaperiodic",
                "intakeoutput",
                "respiratorycharting",
                "nursecharting",
                "diagnosis",
                "medication",
            ],
        )
        train_ds, val_ds, _ = dataset.set_task(
            KnowRareICUMortalityEICU(),
            split=PatientSplit(ratios=(0.67, 0.16, 0.17), seed=0),
        )
        _run_pipeline(
            "eICU",
            train_ds,
            val_ds,
            args.epochs,
            args.hidden_dim,
            visit_key="stay_id",
            synthetic=False,
        )
    else:
        raise ValueError(
            "Pass --dataset mimic3 or --dataset eicu when --root is set."
        )


if __name__ == "__main__":
    main()
