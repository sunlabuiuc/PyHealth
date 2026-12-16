"""Tests for tools/check_bounty_additions.py."""

import importlib.util
import unittest
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "check_bounty_additions", _ROOT / "tools" / "check_bounty_additions.py"
)
rules = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(rules)

ISSUE = "https://github.com/sunlabuiuc/PyHealth/issues/2000"
LIST = "proposers:\n  - Alice\n"


def bounty(bid, **fields):
    return {"id": bid, "priority": 3, "category": "model", "title": f"B{bid}",
            "description": "Do it.", "complete": None, **fields}


def text(*items):
    return yaml.safe_dump({"bounty": list(items)})


BASE = text(bounty(1), bounty(2))


class TestBountyAdditions(unittest.TestCase):
    def check(self, *items, author="alice"):
        return rules.check(BASE, text(*items), LIST, author)

    def test_listed_author_may_add(self):
        self.assertEqual(self.check(bounty(1), bounty(2), bounty(3)), [])

    def test_unlisted_author_is_sent_to_the_issue_form(self):
        errors = self.check(bounty(1), bounty(2), bounty(3), author="mallory")
        self.assertEqual(len(errors), 1)
        self.assertIn("propose_a_bounty", errors[0])

    def test_empty_author_is_not_listed(self):
        self.assertEqual(
            len(self.check(bounty(1), bounty(2), bounty(3), author="")), 1
        )

    def test_no_new_id_passes_for_anyone(self):
        items = bounty(1, complete="@bob (#5)"), bounty(2)
        self.assertEqual(self.check(*items, author="mallory"), [])

    def test_existing_bounties_must_stay(self):
        edited = self.check(bounty(1, priority=1), bounty(2), bounty(3))
        self.assertIn("BTY-1", edited[0])
        removed = self.check(bounty(1), bounty(3))
        self.assertIn("BTY-2", removed[0])

    def test_reused_or_low_id(self):
        self.assertIn("used twice", self.check(bounty(1), bounty(2), bounty(2))[0])
        self.assertIn("start at 3", self.check(bounty(0), bounty(1), bounty(2))[0])

    def test_new_bounty_starts_open(self):
        for fields in ({"complete": "@alice"}, {"remaining": ["x"]}):
            errors = self.check(bounty(1), bounty(2), bounty(3, **fields))
            self.assertIn("starts open", errors[0])

    def test_clinical_bounty_links_its_issue(self):
        missing = self.check(bounty(1), bounty(2), bounty(3, category="clinical"))
        self.assertIn("must link its GitHub issue", missing[0])
        linked = bounty(3, category="clinical", description=f"Do it. [brief]({ISSUE})")
        self.assertEqual(self.check(bounty(1), bounty(2), linked), [])

    def test_repo_files_parse(self):
        listed = rules.proposers((_ROOT / rules.PROPOSERS).read_text())
        self.assertTrue(listed)
        self.assertTrue(rules.entries((_ROOT / rules.BOUNTIES).read_text()))


if __name__ == "__main__":
    unittest.main()
