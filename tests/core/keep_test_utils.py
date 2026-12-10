"""Synthetic construction helpers shared by KEEP task tests.

Direct consumers:

- tests/core/test_keep_cooccurrence.py: exact counts and diagnosis identity.
- tests/core/test_keep_occurrence_rule.py: diagnosis/admission support rules.
- tests/core/test_keep_preprocessing_training.py: trainer input alignment.

Fixture builders live here; test cases and expected count matrices remain in
the consumer modules. This module follows tests/core/omop_test_utils.py.
"""

from datetime import datetime

import polars as pl

from pyhealth.data import Patient
from pyhealth.graph import KnowledgeGraph
from pyhealth.medcode import ICDToSNOMEDMapper
from pyhealth.processors import AncestorRollupProcessor

TIMESTAMP = datetime(2020, 1, 1, 12, 0, 0)

TRIPLES = [
    ("1", "is_a", "10"),
    ("1", "is_a", "11"),
    ("10", "is_a", "801"),
    ("10", "is_a", "802"),
    ("11", "is_a", "802"),
    ("11", "is_a", "803"),
]
ENTITY2ID = {
    "1": 0, "10": 1, "11": 2, "12": 3, "801": 4, "802": 5, "803": 6,
    "90": 7,
}
ROOT_DEPTHS = {
    "1": 0, "10": 1, "11": 1, "12": 1, "801": 2, "802": 2, "803": 2,
}
CODES = tuple(ENTITY2ID)
DOMAIN_BY_CODE = {code: "Condition" for code in CODES}
DOMAIN_BY_CODE["90"] = "Observation"  # SNOMED concept outside the domain

def make_processor(
    on_unmapped: str = "empty", max_depth: int = 1, include_root: bool = False
) -> AncestorRollupProcessor:
    """Builds the toy roll-up processor over the toy hierarchy."""
    graph = KnowledgeGraph(
        triples=TRIPLES, entity2id=ENTITY2ID, relation2id={"is_a": 0}
    )
    return AncestorRollupProcessor(
        knowledge_graph=graph,
        domain_by_code=dict(DOMAIN_BY_CODE),
        hierarchy_relation="is_a",
        root="1",
        target_policy="all_retained",
        include_root=include_root,
        max_depth=max_depth,
        on_unmapped=on_unmapped,
        root_depths=ROOT_DEPTHS,
    )


def make_mapper() -> ICDToSNOMEDMapper:
    """Builds the peer's mapper over the toy mapping table."""
    return ICDToSNOMEDMapper(
        pl.DataFrame(
            {
                "icd_version": [10, 10, 10, 10, 10, 9],
                "icd_code": ["K1", "K1", "K2", "UNKN", "OBSX", "0010"],
                "source_code": ["K1", "K1", "K2", "UNKN", "OBSX", "001.0"],
                "source_concept_id": [9001, 9001, 9002, 9005, 9006, 9003],
                "concept_id": [801, 802, 801, 999, 90, 803],
                "concept_name": [
                    "Deep X",
                    "Multi-parent C",
                    "Deep X",
                    "Outside",
                    "Observation",
                    "Deep Y",
                ],
                "target_domain_id": ["Condition"] * 6,
                "target_vocabulary_id": ["SNOMED"] * 6,
            }
        )
    )


def make_patient(patient_id: str, diagnoses) -> Patient:
    """Builds one patient from condition_occurrence row descriptions.

    Each description maps onto the event attributes the OMOP config must
    expose: ``dx`` (diagnosis id), ``concept``, ``source``, ``visit`` and
    ``ts`` (timestamp, ``TIMESTAMP`` by default).
    """
    rows = [
        {
            "dx": diagnosis["dx"],
            "concept": diagnosis.get("concept"),
            "source": diagnosis.get("source"),
            "visit": diagnosis.get("visit"),
            "ts": diagnosis.get("ts", TIMESTAMP),
        }
        for diagnosis in diagnoses
    ]
    frame = pl.DataFrame(
        {
            "patient_id": [patient_id] * len(rows),
            "event_type": ["condition_occurrence"] * len(rows),
            "timestamp": [row["ts"] for row in rows],
            "_source_row": list(range(len(rows))),
            "condition_occurrence/condition_occurrence_id": [
                row["dx"] for row in rows
            ],
            "condition_occurrence/condition_concept_id": [
                row["concept"] for row in rows
            ],
            "condition_occurrence/condition_source_value": [
                row["source"] for row in rows
            ],
            "condition_occurrence/visit_occurrence_id": [
                row["visit"] for row in rows
            ],
        },
        schema={
            "patient_id": pl.Utf8,
            "event_type": pl.Utf8,
            "timestamp": pl.Datetime,
            "_source_row": pl.Int64,
            "condition_occurrence/condition_occurrence_id": pl.Utf8,
            "condition_occurrence/condition_concept_id": pl.Utf8,
            "condition_occurrence/condition_source_value": pl.Utf8,
            "condition_occurrence/visit_occurrence_id": pl.Utf8,
        },
    )
    return Patient(patient_id=patient_id, data_source=frame)
