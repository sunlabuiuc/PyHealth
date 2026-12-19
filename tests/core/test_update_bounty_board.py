"""Tests for tools/update_bounty_board.py: sections and the `remaining` field."""

import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest import mock

_PATH = Path(__file__).resolve().parents[2] / "tools" / "update_bounty_board.py"
_spec = importlib.util.spec_from_file_location("update_bounty_board", _PATH)
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)

YAML = textwrap.dedent("""\
    bounty:
      - id: 1
        priority: 1
        category: model
        title: Unclaimed one
        description: "Do A."
        complete: ~
      - id: 2
        priority: 1
        category: model
        title: Partly delivered
        description: "Do B and C."
        complete: ~
        remaining:
          - "C on MIMIC-IV"
      - id: 3
        priority: 1
        category: model
        title: Done
        description: "Do D."
        complete: "#10"
      - id: 4
        priority: 2
        category: task
        title: In progress
        description: "Do E."
        complete: ~
    """)


def pr(number, bid, state="MERGED", author="alice"):
    return {"number": number, "title": f"[BTY-{bid}] x", "state": state, "author": author}


class TestBoard(unittest.TestCase):
    def load(self, text):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "bounty.yaml"
            path.write_text(text)
            return board.load_bounties(path)

    def sections(self, prs):
        bounties = self.load(YAML)
        claims, _ = board.link_prs(bounties, prs)
        return {
            name: [e.split("\n")[0] for _, entries in cats for e in entries]
            for name, cats in board.build_sections(bounties, claims)
        }

    def test_research_category_is_listed_first(self):
        text = YAML + (
            "  - id: 5\n"
            "    priority: 3\n"
            "    category: research\n"
            "    title: An open question\n"
            '    description: "Answer Q."\n'
            "    complete: ~\n"
        )
        bounties = self.load(text)
        self.assertEqual(bounties[5]["category"], "research")
        claims, _ = board.link_prs(bounties, [])
        unclaimed = dict(board.build_sections(bounties, claims))["Unclaimed"]
        self.assertEqual([title for title, _ in unclaimed], ["Research", "Task", "Model"])
        self.assertIn("BTY-5", unclaimed[0][1][0])

    def test_unknown_category_is_rejected(self):
        with self.assertRaises(SystemExit):
            self.load(YAML.replace("category: task", "category: survey"))

    def test_header_explains_research_bounties(self):
        header = board.render_header("o/r", 0, 1)
        self.assertIn("*Research* bounties pose an open research question", header)
        self.assertIn("Research bounties earn authorship", header)

    def test_complete_bounties_are_dropped(self):
        self.assertEqual(sorted(self.load(YAML)), [1, 2, 4])

    def test_partly_delivered_bounty_is_open_for_remaining_work(self):
        s = self.sections([pr(11, 2), pr(12, 4, "OPEN", "bob")])
        self.assertEqual(len(s["Open for remaining work"]), 1)
        self.assertIn("BTY-2", s["Open for remaining work"][0])
        self.assertIn("Partly delivered by @alice through #11", s["Open for remaining work"][0])
        self.assertTrue(any("BTY-4" in h for h in s["Claimed"]))
        self.assertTrue(any("BTY-1" in h for h in s["Unclaimed"]))

    def test_partly_delivered_without_tagged_prs_names_nobody(self):
        # delivered by PRs without a [BTY] tag: no empty "by" in the heading
        s = self.sections([])
        self.assertEqual(len(s["Open for remaining work"]), 1)
        self.assertIn("Partly delivered · Open for the remaining work", s["Open for remaining work"][0])
        self.assertNotIn("by ·", s["Open for remaining work"][0])

    def test_open_pr_on_remaining_work_claims_it(self):
        s = self.sections([pr(11, 2), pr(13, 2, "OPEN", "bob")])
        self.assertEqual(s["Open for remaining work"], [])
        self.assertTrue(any("BTY-2" in h and "@bob through #13" in h for h in s["Claimed"]))

    def test_entry_is_one_line_that_links_to_the_details(self):
        bounty = self.load(YAML)[1]
        self.assertEqual(
            board.render_entry(bounty, []).split(" · ", 1)[1],
            "[BTY-1](https://pyhealth.dev/bounties.html#BTY-1) · Unclaimed one · To be claimed",
        )
        issue = "https://github.com/o/r/issues/7"
        bounty["description"] += f" [brief and discussion]({issue})"
        self.assertIn(f"[BTY-1]({issue})", board.render_entry(bounty, []))

    def test_top_picks_are_unclaimed_and_highest_first(self):
        bounties = self.load(YAML)
        self.assertEqual(
            [line.split(" · ")[1] for line in board.top_picks(bounties, {}).splitlines()],
            ["Unclaimed one", "In progress"],
        )
        self.assertEqual(len(board.top_picks(bounties, {}, limit=1).splitlines()), 1)
        self.assertEqual(board.top_picks({1: {**bounties[1], "priority": 3}}, {}), "_None right now._")
        claims, _ = board.link_prs(bounties, [pr(12, 4, "OPEN"), pr(13, 1, "OPEN")])
        self.assertEqual(board.top_picks(bounties, claims), "_None right now._")

    def test_fold_splits_long_categories_and_keeps_every_line(self):
        lines = [f"- {n}" for n in range(5)]
        folded = dict(board.fold([("Unclaimed", [("Model", lines)]), ("Claimed", [])], size=2))
        blocks = folded["Unclaimed"][0][1]
        self.assertEqual([b.split("</summary>")[0].split("</b>")[1] for b in blocks],
                         [": 5 (1 to 2)", ": 5 (3 to 4)", ": 5 (5 to 5)"])
        self.assertEqual([x for b in blocks for x in b.splitlines() if x.startswith("- ")], lines)
        self.assertEqual(folded["Claimed"], [])

    def test_a_board_of_300_bounties_fits_on_one_page(self):
        bounties = {
            n: {"id": n, "priority": 3, "category": "model", "title": "A bounty title " * 3,
                "description": "x" * 900, "remaining": []}
            for n in range(300)
        }
        header = board.render_header("o/r", 0, 300, picks=board.top_picks(bounties, {}))
        pages = board.paginate(header, board.fold(board.build_sections(bounties, {})))
        self.assertEqual(len(pages), 1)

    def test_remaining_must_be_a_list_of_strings(self):
        with self.assertRaises(SystemExit):
            self.load(YAML.replace('- "C on MIMIC-IV"', "- 3"))
        with self.assertRaises(SystemExit):
            self.load(YAML.replace('complete: "#10"', 'complete: "#10"\n    remaining: ["x"]'))

    def test_section_counts_and_header(self):
        bounties = self.load(YAML)
        claims, _ = board.link_prs(bounties, [pr(11, 2), pr(12, 4, "OPEN", "bob")])
        counts = board.section_counts(bounties, claims)
        self.assertEqual(
            counts, {"Unclaimed": 1, "Open for remaining work": 1, "Claimed": 1}
        )
        header = board.render_header("o/r", 1, 1, 1)
        self.assertIn(
            "Open bounties: 3 (1 unclaimed, 1 open for remaining work, 1 claimed).",
            header,
        )

    def test_cli_summary_line(self):
        prs = [pr(11, 2), pr(12, 4, "OPEN", "bob"), pr(14, 3)]
        with tempfile.TemporaryDirectory() as d:
            yaml_path, prs_path = Path(d) / "bounty.yaml", Path(d) / "prs.json"
            yaml_path.write_text(YAML)
            prs_path.write_text(json.dumps(prs))
            argv = ["x", "--bounty-file", str(yaml_path), "--repo", "o/r",
                    "--prs-file", str(prs_path), "--dry-run"]
            out = io.StringIO()
            with mock.patch.object(sys, "argv", argv), \
                    mock.patch.dict(os.environ, {"GITHUB_TOKEN": "", "GH_TOKEN": ""}), \
                    contextlib.redirect_stdout(out):
                board.main()
        lines = out.getvalue().splitlines()
        self.assertEqual(
            lines[0],
            "3 open bounties (1 claimed, 1 open for remaining work), "
            "3 PRs scanned, 1 page(s).",
        )
        self.assertIn("::notice::PR #14 names BTY-3, which is not an open bounty.", lines)


if __name__ == "__main__":
    unittest.main()
