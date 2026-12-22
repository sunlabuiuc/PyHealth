"""Check the repository's bounty configuration before the board is published."""

import unittest

from tools import update_bounty_board as board


class TestBountyConfig(unittest.TestCase):
    def test_repository_bounties_are_valid(self):
        # The loader validates every entry, including completed bounties.
        board.load_bounties(board.REPO_ROOT / "bounty.yaml")
