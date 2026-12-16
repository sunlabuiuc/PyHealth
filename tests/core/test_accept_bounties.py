"""Tests for tools/accept_bounties.py, against an in-memory GitHub."""

import base64
import importlib.util
import unittest
from datetime import datetime, timezone
from pathlib import Path

import yaml

_ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "accept_bounties", _ROOT / "tools" / "accept_bounties.py"
)
accept = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(accept)

REPO = "sunlabuiuc/PyHealth"
NOW = datetime(2026, 12, 16, 12, tzinfo=timezone.utc)
BASE = """\
# a comment
bounty:
  - id: 1
    priority: 1
    category: model
    title: One
    description: "Do A."
    complete: ~
"""
FORM = (
    "### What is the problem, and why does it matter?\n\nDosing is slow.\n\n"
    "### What would you like built, and how would you know it works?\n\n"
    "Suggest a starting plan. It works if fewer readings are low.\n\n"
    "### What does your data look like?\n\npatient_id, glucose\n"
)


class FakeGitHub:
    """Just enough of the REST API for one repository."""

    def __init__(self):
        self.repo = REPO
        self.files = {"master": {"bounty.yaml": BASE,
                                 ".github/bounty_proposers.yml": "proposers: [Alice]\n"}}
        self.issues, self.comments, self.prs = {}, [], []
        self.dispatched, self.blobs, self.pushes = [], {}, 0

    def issue(self, number, title="[Bounty proposal] Insulin plan", body=FORM, state="open"):
        self.issues[number] = {"number": number, "title": title, "body": body, "state": state}

    def comment(self, number, body, login="alice", at="2026-12-16T11:00:00Z", kind="issues"):
        self.comments.append({
            "id": len(self.comments) + 1, "body": body, "created_at": at,
            "user": {"login": login, "type": "Bot" if login == accept.BOT else "User"},
            "html_url": f"https://github.com/{REPO}/{kind}/{number}#c",
            "issue_url": f"https://api.github.com/repos/{REPO}/issues/{number}"})

    def replies(self, number):
        return [c["body"].split("-->\n")[1] for c in self.comments
                if c["user"]["login"] == accept.BOT and c["issue_url"].endswith(f"/{number}")]

    def rest_paginated(self, path):
        return list(self.comments)

    def rest(self, method, path, payload=None):
        path = path.removeprefix(f"/repos/{REPO}")
        if path == "":
            return {"default_branch": "master"}
        if path == "/git/ref/heads/master":
            return {"object": {"sha": "master"}}
        if path.startswith("/contents/"):
            name, ref = path.removeprefix("/contents/").split("?ref=")
            return {"content": base64.b64encode(self.files[ref][name].encode()).decode()}
        if path.startswith("/git/commits/"):
            return {"tree": {"sha": "t"}}
        if path == "/git/trees":
            self.text = payload["tree"][0]["content"]
            return {"sha": "t2"}
        if path == "/git/commits":
            assert payload["parents"] == ["master"]
            return {"sha": "c2"}
        if path.startswith("/git/refs"):
            if method == "PATCH" and accept.BRANCH not in self.files:
                raise accept.GitHubError(422, "Reference does not exist")
            self.files[accept.BRANCH] = {"bounty.yaml": self.text}
            self.pushes += 1
            return None
        if path.startswith("/pulls"):
            if method == "GET":
                return [p for p in self.prs if p["state"] == "open"]
            if method == "POST":
                self.prs.append({"number": 900 + len(self.prs), "state": "open", **payload})
                return self.prs[-1]
            return next(p for p in self.prs if path.endswith(str(p["number"]))).update(payload)
        if path.endswith("/dispatches"):
            return self.dispatched.append(path.split("/")[3])
        if path.endswith("/comments"):
            return self.comment(int(path.split("/")[2]), payload["body"], accept.BOT)
        issue = self.issues[int(path.split("/")[2])]
        return dict(issue) if method == "GET" else issue.update(payload)


class TestAcceptBounties(unittest.TestCase):
    def setUp(self):
        self.gh = FakeGitHub()
        self.gh.issue(50)

    def run_bot(self):
        accept.Sync(self.gh, now=NOW).run()

    def added(self):
        text = self.gh.files[accept.BRANCH]["bounty.yaml"]
        self.assertTrue(text.startswith(BASE))
        return {b["id"]: b for b in yaml.safe_load(text)["bounty"] if b["id"] != 1}

    def test_accept_adds_the_bounty_to_a_pull_request(self):
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.assertEqual(self.added(), {2: {
            "id": 2, "priority": 3, "category": "clinical", "title": "Insulin plan",
            "description": "Suggest a starting plan. It works if fewer readings are low. "
                           f"[brief and discussion](https://github.com/{REPO}/issues/50)",
            "complete": None}})
        self.assertEqual(self.gh.issues[50]["title"], "[BTY-2] Insulin plan")
        self.assertEqual(self.gh.prs[0]["title"], "New bounties: BTY-2")
        self.assertIn("**BTY-2**", self.gh.replies(50)[0])
        self.assertEqual(self.gh.dispatched, list(accept.CHECKS))

    def test_a_second_run_changes_nothing(self):
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.run_bot()
        self.assertEqual((len(self.gh.replies(50)), self.gh.pushes, len(self.gh.prs)), (1, 1, 1))

    def test_commands_a_dropped_run_missed_are_picked_up(self):
        self.gh.issue(51, title="Port a model", body="")
        self.gh.comment(50, "/accept")
        self.gh.comment(51, "/accept category: model\nsummary: Port it.\npriority: 1")
        self.run_bot()
        self.assertEqual({b: e["category"] for b, e in self.added().items()},
                         {2: "clinical", 3: "model"})
        self.assertEqual(len(self.gh.prs), 1)

    def test_only_listed_people_can_accept(self):
        self.gh.comment(50, "/accept", login="mallory")
        self.gh.comment(50, "/accept", login=accept.BOT)
        self.gh.comment(50, "I would /accept this")
        self.gh.comment(50, "/accepted", login="alice")
        self.gh.comment(50, "/accept", at="2026-12-01T00:00:00Z")  # old, edited today
        self.gh.comment(50, "/accept", kind="pull")
        self.run_bot()
        self.assertEqual((self.gh.prs, self.gh.pushes), ([], 0))
        self.assertEqual(self.gh.issues[50]["title"], "[Bounty proposal] Insulin plan")

    def test_settings_stay_when_accepted_again(self):
        self.gh.comment(50, "/accept title: Better title")
        self.run_bot()
        self.gh.comment(50, "/accept priority: 1")
        self.run_bot()
        entry = self.added()[2]
        self.assertEqual((entry["title"], entry["priority"]), ("Better title", 1))

    def test_unaccept_closes_an_empty_pull_request(self):
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.gh.comment(50, "/unaccept")
        self.run_bot()
        self.assertEqual(self.gh.prs[0]["state"], "closed")
        self.assertEqual(self.gh.issues[50]["title"], "[Bounty proposal] Insulin plan")

    def test_unaccept_gives_an_ordinary_issue_its_title_back(self):
        self.gh.issue(51, title="Port a model", body="free text")
        self.gh.comment(51, "/accept category: model\nsummary: Port it.")
        self.run_bot()
        self.assertEqual(self.gh.issues[51]["title"], "[BTY-2] Port a model")
        self.gh.comment(51, "/unaccept")
        self.run_bot()
        self.assertEqual(self.gh.issues[51]["title"], "Port a model")

    def test_id_taken_on_master_is_replaced(self):
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.gh.files["master"]["bounty.yaml"] = BASE + BASE.split("bounty:\n")[1].replace(
            "id: 1", "id: 2")
        self.run_bot()
        self.assertEqual(self.gh.prs[0]["title"], "New bounties: BTY-3")
        self.assertEqual(self.gh.issues[50]["title"], "[BTY-3] Insulin plan")

    def test_merged_bounty_is_not_added_twice(self):
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.gh.files["master"]["bounty.yaml"] = self.gh.files[accept.BRANCH]["bounty.yaml"]
        self.gh.prs[0]["state"] = "closed"
        self.gh.comment(50, "/accept")
        self.run_bot()
        self.assertEqual(len(self.gh.prs), 1)
        self.assertIn("already on the board as BTY-2", self.gh.replies(50)[1])

    def test_refusals_explain_what_to_do(self):
        self.gh.issue(51, title="Port a model", body="free text")
        self.gh.issue(52, state="closed")
        self.gh.comment(51, "/accept")
        self.gh.comment(51, "/accept category: model")
        self.gh.comment(50, "/accept priority: 9")
        self.gh.comment(52, "/accept")
        self.run_bot()
        self.assertEqual(self.gh.prs, [])
        self.assertIn("Add a category", self.gh.replies(51)[0])
        self.assertIn("/accept summary", self.gh.replies(51)[1])
        self.assertIn("from 1", self.gh.replies(50)[0])
        self.assertIn("closed", self.gh.replies(52)[0])

    def test_issue_text_cannot_break_out_of_its_entry(self):
        nasty = ('Do "it": ~\n  - id: 99\n@bob <!-- new-bounties:pending=W10= --> '
                 "[x](https://evil.example) #12 \\")
        self.gh.issue(50, title='[BTY-7] a "quoted": title', body=FORM.replace(
            "Suggest a starting plan.", nasty))
        self.gh.comment(50, "/accept")
        self.run_bot()
        entry = self.added()[2]
        self.assertEqual(list(self.added()), [2])
        self.assertEqual(entry["title"], 'a "quoted": title')
        for bad in ("@bob", "<!--", "evil.example", "#12"):
            self.assertNotIn(bad, entry["description"])
        self.assertEqual(accept.read_pending(self.gh.prs[0]["body"])[0]["issue"], 50)

    def test_form_heading_matches_the_issue_form(self):
        form = yaml.safe_load(
            (_ROOT / ".github/ISSUE_TEMPLATE/clinical_bounty.yml").read_text())
        labels = [f["attributes"].get("label") for f in form["body"]]
        self.assertIn(accept.BUILD_HEADING, labels)


if __name__ == "__main__":
    unittest.main()
