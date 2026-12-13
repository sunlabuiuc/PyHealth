"""Tests for tools/update_bounty_board.py: sections and the `remaining` field."""

import importlib.util
import tempfile
import textwrap
import unittest
from pathlib import Path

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

    def test_complete_bounties_are_dropped(self):
        self.assertEqual(sorted(self.load(YAML)), [1, 2, 4])

    def test_partly_delivered_bounty_is_open_for_remaining_work(self):
        s = self.sections([pr(11, 2), pr(12, 4, "OPEN", "bob")])
        self.assertEqual(len(s["Open for remaining work"]), 1)
        self.assertIn("BTY-2", s["Open for remaining work"][0])
        self.assertIn("Partly delivered by @alice through #11", s["Open for remaining work"][0])
        self.assertTrue(any("BTY-4" in h for h in s["Claimed"]))
        self.assertTrue(any("BTY-1" in h for h in s["Unclaimed"]))

    def test_open_pr_on_remaining_work_claims_it(self):
        s = self.sections([pr(11, 2), pr(13, 2, "OPEN", "bob")])
        self.assertEqual(s["Open for remaining work"], [])
        self.assertTrue(any("BTY-2" in h and "@bob through #13" in h for h in s["Claimed"]))

    def test_remaining_items_are_listed(self):
        bounties = self.load(YAML)
        text = board.render_entry(bounties[2], [pr(11, 2)])
        self.assertIn("**Remaining:**\n- C on MIMIC-IV", text)

    def test_remaining_must_be_a_list_of_strings(self):
        with self.assertRaises(SystemExit):
            self.load(YAML.replace('- "C on MIMIC-IV"', "- 3"))
        with self.assertRaises(SystemExit):
            self.load(YAML.replace('complete: "#10"', 'complete: "#10"\n    remaining: ["x"]'))


if __name__ == "__main__":
    unittest.main()
