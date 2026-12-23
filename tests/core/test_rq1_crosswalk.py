# Zhaojie Chai (ZhaojieC)
"""Synthetic checks on candidate links."""

from examples.rq1_crosswalk import candidate


def test_strict_candidate():
    meta = {"label": "example", "category": "synthetic", "fluid": "synthetic"}
    a = dict(
        **meta,
        omop_concept_code="999-0",
        valueuom="u",
        omop_standard_concept="S",
        omop_domain_id="Measurement",
        omop_vocabulary_id="LOINC",
        sssom_subject_source_version="MIMIC-IV v2.0",
        common_vocabulary_version="2.71",
        sssom_confidence="",
        sssom_comment="",
        sssom_reviewer_id="example",
    )
    b = dict(**meta, loinc_version="2.71", loinc="", valueuom="u", notes="")
    assert candidate(meta, a, b, {"u"}) == "999-0"
    for key, value in [
        ("fluid", "other"),
        ("valueuom", ""),
        ("sssom_comment", "ambiguous"),
        ("sssom_confidence", "0.5"),
        ("omop_concept_code", ""),
    ]:
        assert candidate(meta, {**a, key: value}, b, {"u"}) is None
    assert candidate(meta, a, {**b, "loinc": "111-1"}, {"u"}) is None
    assert candidate(meta, a, b, {"u", "v"}) is None
    assert candidate(meta, a, b, {"U"}) is None
