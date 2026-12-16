# Author: lee-leonardo (NetID: ll37)

"""Shared synthetic data and workflow for the two MIMIC KEEP examples.

Reusing the OMOP example's ``write_athena_bundle`` and ``report`` is intentional:
Athena vocabulary releases are independent of MIMIC cohort versions. Both
readers use one fixed synthetic ontology so differences reflect their patient
schemas and diagnosis identities. The MIMIC patient tables are generated here;
the OMOP example's patient cohort and reader configuration are not reused.
Changes to the shared vocabulary or reporting apply to all three examples.

Direct consumers of this module:

- ``examples/mimic3_keep_cooccurrence_matrix.py``
- ``examples/mimic4_keep_cooccurrence_matrix.py``
- ``tests/core/test_keep_mimic_examples.py``

KEEP's paper describes UK Biobank and MIMIC-IV in OMOP CDM (Section 4.2),
including MIMIC-IV clinical evaluation (Section 5.4). MIMIC-III is an added
reader-compatibility example. See https://proceedings.mlr.press/v287/elhussein25a.html.
The MIMIC-IV fixture trains for two CPU epochs with ``--train``; MIMIC-III
demonstrates the prevalence-only case, which has no eligible training pairs.
"""

import csv
import gzip
from pathlib import Path
from tempfile import TemporaryDirectory

from examples.keep_synthetic import fit_cooccurrence
from examples.omop_keep_cooccurrence_matrix import report, write_athena_bundle
from pyhealth import datasets
from pyhealth.medcode import OMOPVocabulary
from pyhealth.tasks import KeepConditionHistoryTask, build_keep_omop_ancestor_rollup

CONFIGS = Path(datasets.__file__).with_name("configs")


def _write_table(root, filename, fields, rows):
    path = root / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def _write_mimic_cohort(root, version):
    patients = [("1",), ("2",)]
    admitted = "2020-01-01 09:00:00"
    admissions = [("1", "11", admitted), ("2", "21", admitted)]
    stays = [("1", admitted)]

    if version == 3:
        _write_table(root, "PATIENTS.csv.gz", ("SUBJECT_ID",), patients)
        _write_table(
            root,
            "ADMISSIONS.csv.gz",
            ("SUBJECT_ID", "HADM_ID", "ADMITTIME"),
            admissions,
        )
        _write_table(root, "ICUSTAYS.csv.gz", ("SUBJECT_ID", "INTIME"), stays)
        _write_table(
            root,
            "DIAGNOSES_ICD.csv.gz",
            ("SUBJECT_ID", "HADM_ID", "ROW_ID", "ICD9_CODE"),
            [
                ("1", "11", "101", "0010"),
                ("1", "11", "101", "0010"),  # Exact copy.
                ("1", "11", "102", "0010"),  # Same code, distinct diagnosis.
                ("2", "21", "201", "0010"),
            ],
        )
    else:
        _write_table(root, "hosp/patients.csv.gz", ("subject_id",), patients)
        _write_table(
            root,
            "hosp/admissions.csv.gz",
            ("subject_id", "hadm_id", "admittime"),
            admissions,
        )
        _write_table(root, "icu/icustays.csv.gz", ("subject_id", "intime"), stays)
        _write_table(
            root,
            "hosp/diagnoses_icd.csv.gz",
            ("subject_id", "hadm_id", "seq_num", "icd_code", "icd_version"),
            [
                ("1", "11", "1", "K1", "10"),
                ("1", "11", "1", "K1", "10"),  # Exact copy.
                ("1", "11", "1", "I214", "10"),  # Same sequence, distinct diagnosis.
                ("2", "21", "1", "K1", "10"),  # One row maps to multiple concepts.
            ],
        )


def _report_histories(histories):
    print("Mapped patient histories (synthetic)")
    for history in histories:
        print(f"Patient {history['patient_id']}")
        for diagnosis in history["conditions"]:
            print(
                f"  {diagnosis['diagnosis_id']!r} in visit {diagnosis['visit_id']} "
                f"at {diagnosis['timestamp']}: "
                f"{diagnosis['source_value']} -> {diagnosis['concept_ids']}"
            )
    print()


def run_example(version, load_dataset, *, train=False):
    """Build, display, and reuse the synthetic histories for KEEP counting."""
    with TemporaryDirectory(prefix=f"keep_mimic{version}_") as temporary:
        workdir = Path(temporary)
        root = workdir / "mimic"
        _write_mimic_cohort(root, version)
        athena = workdir / "athena"
        write_athena_bundle(athena)
        vocabulary = OMOPVocabulary(athena)
        rollup = build_keep_omop_ancestor_rollup(
            vocabulary,
            target_policy="all_retained",
            include_root=False,
            max_depth=5,
            path_source="closure",
            on_unmapped="empty",
        )
        dataset = load_dataset(root, workdir / "cache")
        task = KeepConditionHistoryTask(
            mimic_version=version,
            vocabulary=vocabulary,
            vocabulary_release="synthetic",
        )
        histories = dataset.set_task(task)
        _report_histories(histories)
        result = task.build_cooccurrence(
            histories,
            rollup=rollup,
            concept_ids=sorted(rollup.retained_codes),
        )
        report(result)
        if train:
            # Deliberately different graph/reference order, including graph-only
            # root and deep nodes. These explicit vectors are synthetic fixtures.
            references = {
                code: [(index + 1) / 100.0] * 8
                for index, code in enumerate(
                    reversed(tuple(rollup.knowledge_graph.entity2id))
                )
            }
            fit_cooccurrence(result, references)
        return result
