# Author: Ooi Pin Jun (pinjun99)
# Tests NDC standardization, lookup, and cross-vocabulary mapping.

import unittest
from collections import defaultdict

import networkx as nx

from pyhealth.medcode import ATC, NDC, CrossMap


class TestNDCStandardize(unittest.TestCase):
    def test_standardize_valid_layouts(self):
        cases = (
            ("0527-0512-10", "00527051210"),
            ("00527-512-10", "00527051210"),
            ("00527-0512-1", "00527051201"),
            (" 00527-0512-10 ", "00527051210"),
            ("0002-0800", "000020800"),
            ("00002-800", "000020800"),
            ("00002-0800", "000020800"),
        )
        for code, expected in cases:
            with self.subTest(code=code):
                self.assertEqual(NDC.standardize(code), expected)

    def test_standardize_preserves_other_inputs(self):
        for code in (
            "000020800",
            "00527051210",
            "0527051210",
            " 00527051210 ",
            "052-70512-10",
            "00527--10",
            "00527-051A-10",
            "00527-051\u0662-10",
            " 00527-051A-10 ",
            None,
            527051210,
        ):
            with self.subTest(code=code):
                self.assertIs(NDC.standardize(code), code)

    def test_contains_and_lookup(self):
        ndc = object.__new__(NDC)
        ndc.graph = nx.DiGraph()
        ndc.graph.add_node("00527051210", name="Example package")
        ndc.graph.add_node("000020800", name="Example product")

        for code, name in (
            ("0527-0512-10", "Example package"),
            ("0002-0800", "Example product"),
        ):
            with self.subTest(code=code):
                self.assertIn(code, ndc)
                self.assertEqual(ndc.lookup(code), name)

    def test_crossmap_map(self):
        mapping = object.__new__(CrossMap)
        mapping._s_class = NDC
        mapping._t_class = ATC
        mapping.mapping = defaultdict(list, {"00527051210": ["A01AA01"]})

        for code in ("00527051210", "0527-0512-10"):
            with self.subTest(code=code):
                self.assertEqual(mapping.map(code), ["A01AA01"])
