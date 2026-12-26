"""Tests for the claim-lapse rule in tools/update_bounty_board.py."""

import importlib.util
import unittest
from datetime import datetime, timezone
from pathlib import Path

_PATH = Path(__file__).resolve().parents[2] / "tools" / "update_bounty_board.py"
_spec = importlib.util.spec_from_file_location("update_bounty_board_lapse", _PATH)
board = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(board)

NOW = datetime(2026, 12, 13, tzinfo=timezone.utc)
BOUNTIES = {
    77: {"id": 77, "priority": 1, "category": "research", "title": "RQ1 lead", "description": "d77", "remaining": []},
    78: {"id": 78, "priority": 2, "category": "research", "title": "RQ1 sub", "description": "d78", "remaining": []},
}


def pr(number, bid, state="OPEN", updated="2026-12-10T00:00:00Z"):
    return {"number": number, "title": f"[BTY-{bid}] work", "state": state,
            "author": "alice", "updated_at": updated}


class TestClaimLapse(unittest.TestCase):
    def split(self, prs):
        claims, _ = board.link_prs(BOUNTIES, prs)
        return board.split_lapsed(claims, now=NOW)

    def test_recent_open_pr_holds_claim(self):
        active, lapsed = self.split([pr(1, 77)])
        self.assertIn(77, active)
        self.assertEqual(lapsed, {})

    def test_open_pr_idle_over_21_days_lapses(self):
        active, lapsed = self.split([pr(1, 77, updated="2026-11-01T00:00:00Z")])
        self.assertNotIn(77, active)
        self.assertEqual([p["number"] for p in lapsed[77]], [1])

    def test_merged_pr_never_lapses(self):
        active, lapsed = self.split([pr(1, 77, state="MERGED", updated="2025-01-01T00:00:00Z")])
        self.assertIn(77, active)
        self.assertEqual(lapsed, {})

    def test_one_active_pr_keeps_the_claim(self):
        active, _ = self.split([pr(1, 77, updated="2026-11-01T00:00:00Z"), pr(2, 77)])
        self.assertEqual([p["number"] for p in active[77]], [1, 2])

    def test_missing_timestamp_is_active(self):
        p = pr(1, 77)
        del p["updated_at"]
        active, _ = self.split([p])
        self.assertIn(77, active)

    def test_lapsed_bounty_is_listed_as_unclaimed(self):
        active, lapsed = self.split([pr(5, 78, updated="2026-11-01T00:00:00Z")])
        sections = dict(board.build_sections(BOUNTIES, active, lapsed))
        unclaimed = "\n".join(e for _, entries in sections["Unclaimed"] for e in entries)
        self.assertIn("BTY-78", unclaimed)
        self.assertIn("claim through #5 lapsed: no activity since 2026-11-01", unclaimed)
        self.assertEqual(sections["Claimed"], [])

    def test_lapsed_claim_on_partly_delivered_bounty(self):
        # remaining work and only a lapsed claim: still open for the
        # remaining work, and the heading says the claim lapsed
        bounties = {**BOUNTIES, 79: {**BOUNTIES[78], "id": 79, "title": "RQ1 part",
                                     "remaining": ["the second cohort"]}}
        claims, _ = board.link_prs(bounties, [pr(6, 79, updated="2026-11-01T00:00:00Z")])
        active, lapsed = board.split_lapsed(claims, now=NOW)
        sections = dict(board.build_sections(bounties, active, lapsed))
        remaining = "\n".join(e for _, entries in sections["Open for remaining work"] for e in entries)
        self.assertIn("#BTY-79) · RQ1 part · Partly delivered · Open for the remaining work"
                      " (claim through #6 lapsed: no activity since 2026-11-01)", remaining)
        self.assertNotIn("BTY-79", "\n".join(e for _, entries in sections["Unclaimed"] for e in entries))
        self.assertEqual(sections["Claimed"], [])


if __name__ == "__main__":
    unittest.main()
