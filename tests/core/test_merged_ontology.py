"""Tests for pyhealth.medcode.merged_ontology.

All codes and labels are made up. The fixture is:

    lung (fma, ma)            disease (doid, ncit)
      ^ part-of                 ^ is-a [doid, ncit]
    bronchus (fma)            airway disease (doid, ncit)  --located in--> bronchus
                                ^ is-a [doid]
                              asthma (doid, ncit, icd10cm)
                                ^ is-a [icd10cm]
                              mild asthma (icd10cm)
"""

import gzip
import tempfile
import unittest
from pathlib import Path

import polars as pl

from pyhealth.medcode import MergedOntology, OntologyMember

ICD = "http://example.org/ICD10CM/"
OBO = "http://example.org/obo/"
IS_A, PART_OF, HAS_LOCATION = "rdfs:subClassOf", "BFO:0000050", "RO:0004026"

MAPPINGS = [
    ("C:disease", OBO + "DOID_1", "doid", "disease", "0.9"),
    ("C:disease", OBO + "NCIT_1", "ncit", "Disease", "0.9"),
    ("C:airway", OBO + "DOID_2", "doid", "airway disease", "0.8"),
    ("C:airway", OBO + "NCIT_2", "ncit", "Airway Disorder", "0.8"),
    ("C:asthma", OBO + "DOID_3", "doid", "asthma", "0.7"),
    ("C:asthma", OBO + "NCIT_3", "ncit", "Asthma", "0.7"),
    ("C:asthma", ICD + "J45", "icd10cm", '"Asthma', ""),
    ("C:mild", ICD + "J45.2", "icd10cm", "Mild asthma", ""),
    ("C:lung", OBO + "FMA_1", "fma", "Lung", "0.9"),
    ("C:lung", OBO + "MA_1", "ma", "lung", "0.9"),
    ("C:bronchus", OBO + "FMA_2", "fma", "Bronchus", ""),
]
EDGES = [
    ("C:airway", "C:disease", IS_A, "doid,ncit", "kept"),
    ("C:asthma", "C:airway", IS_A, "doid", "kept"),
    ("C:mild", "C:asthma", IS_A, "icd10cm", "kept"),
    ("C:bronchus", "C:lung", PART_OF, "fma", "kept"),
    ("C:airway", "C:bronchus", HAS_LOCATION, "doid", "kept"),
    ("C:disease", "C:mild", IS_A, "ncit", "removed_cycle"),
]
MAPPING_COLUMNS = [
    "subject_id", "object_id", "object_source", "object_label", "confidence",
]
EDGE_COLUMNS = ["subject_id", "object_id", "predicate", "sources", "status"]


def write_tsv(path, columns, rows, comment=""):
    with gzip.open(path, "wt") as handle:
        handle.write(comment)
        for row in [columns, *rows]:
            handle.write("\t".join(row) + "\n")


def frames(mappings, edges):
    return (
        pl.DataFrame(mappings, schema=MAPPING_COLUMNS[:4], orient="row"),
        pl.DataFrame(edges, schema=EDGE_COLUMNS[:4], orient="row"),
    )


class TestMergedOntology(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = tempfile.TemporaryDirectory()
        cls.root = Path(cls.folder.name)
        write_tsv(
            cls.root / "mappings.sssom.tsv.gz", MAPPING_COLUMNS, MAPPINGS,
            comment="# license: made up\n",
        )
        write_tsv(cls.root / "edges.tsv.gz", EDGE_COLUMNS, EDGES)
        write_tsv(
            cls.root / "concepts.tsv.gz", ["concept_id", "preferred_label"],
            [("C:asthma", "bronchial asthma")],
        )
        cls.ontology = MergedOntology.load(cls.root)

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    # --- loading

    def test_load(self):
        self.assertEqual(len(self.ontology), 6)
        self.assertIn("C:lung", self.ontology)
        self.assertEqual(
            repr(self.ontology), "MergedOntology(concepts=6, codes=11, edges=5)"
        )

    def test_quote_in_label_does_not_swallow_rows(self):
        self.assertEqual(
            self.ontology.members("C:asthma", "icd10cm"),
            [OntologyMember("icd10cm", ICD + "J45", '"Asthma', None)],
        )
        self.assertEqual(self.ontology.concept_of(ICD + "J45.2"), "C:mild")

    def test_labels_prefer_concepts_file(self):
        self.assertEqual(self.ontology.label("C:asthma"), "bronchial asthma")
        self.assertEqual(self.ontology.label("C:lung"), "Lung")
        self.assertIsNone(self.ontology.label("C:none"))

    def test_missing_file(self):
        with (
            tempfile.TemporaryDirectory() as empty,
            self.assertRaisesRegex(FileNotFoundError, "mappings.sssom"),
        ):
            MergedOntology.load(empty)

    def test_missing_column(self):
        mappings, edges = frames([row[:4] for row in MAPPINGS], [])
        with self.assertRaisesRegex(ValueError, "object_source"):
            MergedOntology(mappings.drop("object_source"), edges)

    # --- identity

    def test_map(self):
        for code in (ICD + "J45", "J45"):
            self.assertEqual(
                self.ontology.map(code, "icd10cm", "doid"), [OBO + "DOID_3"]
            )
        self.assertEqual(
            self.ontology.map("DOID:3", "doid", "icd10cm"), [ICD + "J45"]
        )
        self.assertEqual(self.ontology.map("J45.2", "icd10cm", "doid"), [])
        self.assertEqual(self.ontology.map("Z99", "icd10cm", "doid"), [])

    def test_concept_of(self):
        self.assertEqual(self.ontology.concept_of("C:lung"), "C:lung")
        self.assertIsNone(self.ontology.concept_of("J45"))
        self.assertIsNone(self.ontology.concept_of("J45", source="doid"))

    def test_code_shared_by_two_sources(self):
        ontology = MergedOntology(*frames(
            [("C1", "X:1", "a", "one"), ("C2", "X:1", "b", "two")], []
        ))
        with self.assertRaisesRegex(ValueError, "source="):
            ontology.concept_of("X:1")
        self.assertEqual(ontology.concept_of("X:1", source="b"), "C2")

    def test_ambiguous_short_code_is_not_guessed(self):
        ontology = MergedOntology(*frames(
            [("C1", "p/1", "a", "one"), ("C2", "q/1", "a", "two")], []
        ))
        self.assertIsNone(ontology.concept_of("1", source="a"))
        self.assertEqual(ontology.concept_of("q/1", source="a"), "C2")

    # --- scores

    def test_source_reliability(self):
        # doid: airway->disease is confirmed by ncit; asthma->airway is not.
        # ncit: airway->disease is confirmed by doid.
        # icd10cm: no other source has "mild asthma", so nothing is checked.
        self.assertEqual(
            self.ontology.source_reliability(), {"doid": 0.5, "ncit": 1.0}
        )

    def test_edge_score_is_noisy_or(self):
        self.assertEqual(self.ontology.edge_score("C:airway", "C:disease"), 1.0)
        self.assertEqual(self.ontology.edge_score("C:asthma", "C:airway"), 0.5)
        # unchecked source: the median (upper of the two values here)
        self.assertEqual(self.ontology.edge_score("C:mild", "C:asthma"), 1.0)
        self.assertEqual(self.ontology.edge_score("C:disease", "C:mild"), 0.0)

    def test_unscored_source_gets_the_median(self):
        ontology = MergedOntology(*frames(
            [(c, f"{s}:{c}", s, c) for c in ("A", "B") for s in ("s", "t")],
            [("A", "B", IS_A, "s,llm_placement"), ("A", "B", IS_A, "t")],
        ))
        self.assertEqual(ontology.source_reliability(), {"s": 1.0, "t": 1.0})

    # --- queries

    def test_kinds_of(self):
        self.assertEqual(
            self.ontology.kinds_of("C:disease", target="icd10cm"),
            [(ICD + "J45", 0.5), (ICD + "J45.2", 0.5)],
        )
        self.assertEqual(
            self.ontology.kinds_of("C:disease", target="icd10cm", min_score=0.6),
            [],
        )
        self.assertEqual(
            self.ontology.kinds_of("C:airway", target="doid", weighted=False),
            [(OBO + "DOID_2", 1.0), (OBO + "DOID_3", 1.0)],
        )

    def test_located_in_reaches_diseases_of_parts(self):
        # lung <- bronchus (part-of, median 1.0) <- airway disease <- asthma
        self.assertEqual(
            self.ontology.located_in("C:lung", target="doid"),
            [(OBO + "DOID_2", 1.0), (OBO + "DOID_3", 0.5)],
        )
        # the structure itself is not a disease
        self.assertEqual(self.ontology.located_in("C:lung", target="fma"), [])

    def test_best_path_wins(self):
        ontology = MergedOntology(*frames(
            [(c, f"{s}:{c}", s, c) for c in "ABC" for s in ("s", "t")],
            [
                ("C", "A", IS_A, "s"),
                ("C", "B", IS_A, "s,t"),
                ("B", "A", IS_A, "s,t"),
            ],
        ))
        # t confirms C->A through B, so the direct edge scores 1 as well
        self.assertEqual(ontology.source_reliability(), {"s": 1.0, "t": 1.0})
        self.assertEqual(ontology.kinds_of("A", target="s")[-1], ("s:C", 1.0))

    def test_cycles_terminate(self):
        ontology = MergedOntology(*frames(
            [("A", "s:A", "s", "a"), ("B", "s:B", "s", "b")],
            [("A", "B", IS_A, "s"), ("B", "A", IS_A, "s")],
        ))
        self.assertEqual(ontology.kinds_of("A"), [("s:A", 1.0), ("s:B", 0.5)])

    def test_unknown_concept(self):
        for query in (self.ontology.kinds_of, self.ontology.located_in):
            with self.assertRaisesRegex(KeyError, "concept_of"):
                query("C:none")

    # --- export

    def test_to_triples(self):
        triples = self.ontology.to_triples()
        self.assertEqual(len(triples), 5)
        self.assertIn(("C:bronchus", "part_of", "C:lung"), triples)
        self.assertIn(
            ("C:bronchus", "location_of", "C:airway"),
            self.ontology.to_triples("parent_to_child"),
        )
        with self.assertRaisesRegex(ValueError, "direction"):
            self.ontology.to_triples("sideways")

    def test_to_knowledge_graph(self):
        graph = self.ontology.to_knowledge_graph()
        self.assertEqual(graph.num_entities, 6)
        self.assertEqual(graph.num_triples, 5)
        self.assertEqual(
            set(graph.relation2id), {"subsumes", "has_part", "location_of"}
        )
        with self.assertRaisesRegex(ValueError, "no edges"):
            MergedOntology(*frames([("A", "s:A", "s", "a")], [])).to_knowledge_graph()


if __name__ == "__main__":
    unittest.main()
