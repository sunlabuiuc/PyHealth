"""Turn accepted proposal issues into one "New bounties" pull request.

Someone listed in .github/bounty_proposers.yml comments on an issue:

    /accept                     add it as a bounty (again: refresh its text)
    /accept priority: 2         optional settings, on this line or the next ones:
    category: model             priority, category, title, summary
    /unaccept                   take it out of the pull request again

Every accepted bounty goes into one open pull request (branch bot/new-bounties)
that appends to bounty.yaml. A maintainer merging it is the second approval; the
board then rebuilds at once and the website overnight.

Each run starts from the current state, not from the event that started it, so a
run GitHub drops or repeats does no harm. It:

  1. reads recent /accept and /unaccept comments that have no bot reply yet;
  2. applies them to the accepted bounties kept (base64 JSON) in the pull
     request's description;
  3. drops those whose issue master's bounty.yaml already links, and gives every
     other one an id above master's highest;
  4. rebuilds the branch as one commit on master, and opens, updates or closes
     the pull request;
  5. puts [BTY-<id>] in the issue title and replies to the comment.

The title and summary are copied when the issue is accepted, so later edits to
the issue don't change what a maintainer approved. The proposer list and
bounty.yaml are read from master. Closing the pull request without merging
drops everything in it; comment /accept again to bring a bounty back.

Usage:
    python tools/accept_bounties.py     # needs GITHUB_TOKEN, GITHUB_REPOSITORY
"""
import argparse
import base64
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import sys
import tempfile

# Shared on purpose: the bot's additions are held to the rules CI applies to a
# person's pull request, and to the one loader that decides what the board accepts.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_bounty_additions import BOT, BOUNTIES, PROPOSERS, check, entries, proposers  # noqa: E402
from update_bounty_board import (  # noqa: E402
    CATEGORIES, GitHub, GitHubError, PRIORITY_ICONS, TITLE_TAG_RE, load_bounties,
)

BRANCH = "bot/new-bounties"
CHECKS = ("test.yml", "pr_contribution_rules.yml")  # the required checks
LOOKBACK_DAYS = 3  # how far back a run looks for unanswered commands
COMMAND_RE = re.compile(r"\A\s*/(accept|unaccept)(?=\s|\Z)(.*)\Z", re.I | re.S)
OPTION_RE = re.compile(r"^\s*(priority|category|title|summary)\s*:\s*(.+?)\s*$", re.I | re.M)
PENDING_RE = re.compile(r"<!-- new-bounties:pending=([A-Za-z0-9+/=]*) -->")
REPLY_RE = re.compile(r"<!-- new-bounties:re=(\d+) -->")
BUILD_HEADING = "What would you like built, and how would you know it works?"
MAX_TITLE, MAX_SUMMARY = 120, 400


class Refused(ValueError):
    """The command can't be carried out; the message is the reply."""


# --------------------------------------------------------------------------- #
# Issue -> bounty
# --------------------------------------------------------------------------- #
def plain(text, limit):
    """One line of plain text: no links, HTML, mentions or PR references."""
    text = re.sub(r"<!--.*?(-->|\Z)", " ", str(text or ""), flags=re.S)
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"https?://\S+", "", text)
    text = re.sub(r"[<>`*\[\]|#@]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= limit:
        return text
    cut = text[:limit]
    sentence = max(cut.rfind(end) for end in (". ", "? ", "! "))
    return cut[: sentence + 1] if sentence > 0 else cut[: limit - 1].rstrip() + "…"


def answer(body, heading):
    """The text under a form heading of an issue body, or ''."""
    match = re.search(
        rf"^###\s+{re.escape(heading)}\s*$(.*?)(?=^###\s|\Z)",
        (body or "").replace("\r\n", "\n"), re.M | re.S,
    )
    return match.group(1).strip() if match else ""


def strip_tags(title):
    title = re.sub(r"\[\s*bounty proposal\s*\]", "", title or "", flags=re.I)
    return re.sub(r"\s+", " ", TITLE_TAG_RE.sub("", title)).strip()


def proposal(issue, options, actor, old=None):
    """The bounty an accepted issue describes; raises Refused when it can't be one.

    `old` is the bounty as accepted before: settings given then stay unless
    `options` change them, and everything else is read from the issue again.
    """
    options = {**(old or {}).get("options", {}), **options}
    form = answer(issue.get("body"), BUILD_HEADING)
    category = (options.get("category") or ("clinical" if form else "")).lower()
    if category not in CATEGORIES:
        raise Refused(f"Add a category, like `/accept category: model`. "
                      f"It is one of: {', '.join(CATEGORIES)}.")
    priority = str(options.get("priority") or 3)
    if priority not in {str(p) for p in PRIORITY_ICONS}:
        raise Refused("`priority` is a number from 1 (highest) to 5.")
    title = plain(options.get("title") or strip_tags(issue["title"]), MAX_TITLE)
    if not title:
        raise Refused("Give the issue a short title first, or use `/accept title: ...`.")
    summary = plain(options.get("summary") or form, MAX_SUMMARY)
    if not summary:
        raise Refused("Say in a sentence or two what to build: `/accept summary: ...`.")
    return {"issue": issue["number"], "title": title, "summary": summary,
            "category": category, "priority": int(priority), "accepted_by": actor,
            "options": options}


def issue_url(repo, number):
    return f"https://github.com/{repo}/issues/{number}"


def on_board(base_text, repo):
    """Issue number -> bounty id, for issues bounty.yaml links as a bounty's brief."""
    link = re.compile(r"\[brief and discussion\]\("
                      + re.escape(f"https://github.com/{repo}/issues/") + r"(\d+)\)", re.I)
    return {int(number): bid for bid, entry in entries(base_text).items()
            for number in link.findall(str(entry.get("description") or ""))}


def settle(pending, base_text, repo):
    """Drop bounties already in bounty.yaml and give the rest valid, stable ids."""
    done = on_board(base_text, repo)
    highest = max(entries(base_text), default=0)
    kept, used = [], set()
    for item in pending:
        if item["issue"] in done:
            continue
        item = dict(item)
        if item.get("id", 0) <= highest or item["id"] in used:
            item["id"] = None
        else:
            used.add(item["id"])
        kept.append(item)
    for item in kept:
        if item["id"] is None:
            item["id"] = max(used | {highest}) + 1
            used.add(item["id"])
    return sorted(kept, key=lambda i: i["id"])


def append_entries(base_text, pending, repo):
    """bounty.yaml's text with the pending bounties at its end."""
    def quote(text):  # a JSON string is a valid YAML double-quoted scalar
        return json.dumps(text, ensure_ascii=False)

    out = [base_text.rstrip("\n") + "\n"]
    for item in pending:
        link = f"[brief and discussion]({issue_url(repo, item['issue'])})"
        out.append(
            f"  - id: {item['id']}\n"
            f"    priority: {item['priority']}\n"
            f"    category: {item['category']}\n"
            f"    title: {quote(item['title'])}\n"
            f"    description: {quote(item['summary'] + ' ' + link)}\n"
            f"    complete: ~\n"
        )
    return "".join(out)


def validate(base_text, text, proposers_text):
    """Hold the result to the rules a person's pull request is held to."""
    errors = check(base_text, text, proposers_text, BOT)
    if errors:
        raise SystemExit("\n".join(errors))
    with tempfile.TemporaryDirectory() as folder:
        copy = Path(folder) / BOUNTIES
        copy.write_text(text, encoding="utf-8")
        load_bounties(copy)  # exits if the board would reject it


# --------------------------------------------------------------------------- #
# Pull request
# --------------------------------------------------------------------------- #
def read_pending(body):
    match = PENDING_RE.search(body or "")
    return json.loads(base64.b64decode(match.group(1))) if match else []


def pr_text(pending):
    """(title, body) of the pull request."""
    data = base64.b64encode(json.dumps(pending).encode()).decode()
    rows = "\n".join(
        f"- **BTY-{i['id']} {i['title']}**: {i['category']}, priority {i['priority']}, "
        f"from #{i['issue']}, accepted by `{i['accepted_by']}`.\n  {i['summary']}"
        for i in pending
    )
    title = "New bounties: " + ", ".join(f"BTY-{i['id']}" for i in pending)
    return title[:250], (
        f"<!-- new-bounties:pending={data} -->\n"
        "Adds accepted proposals to `bounty.yaml`. Merging this updates the bounty board "
        "within minutes and the website overnight.\n\n"
        f"{rows}\n\n"
        "To change one, comment on its issue: `/accept priority: 1` (also `category:`, "
        "`title:` and `summary:`), or `/unaccept` to take it out. This branch is rebuilt "
        "on every change and the list is kept in this description, so don't edit either by "
        "hand. Closing this without merging drops every "
        "bounty listed here."
    )


class Sync:
    def __init__(self, gh, now=None):
        self.gh = gh
        self.root = f"/repos/{gh.repo}"
        self.now = now or datetime.now(timezone.utc)

    def file(self, path, ref):
        data = self.gh.rest("GET", f"{self.root}/contents/{path}?ref={ref}")
        return base64.b64decode(data["content"]).decode("utf-8")

    def open_pr(self):
        owner = self.gh.repo.split("/")[0]
        found = self.gh.rest("GET", f"{self.root}/pulls?state=open&head={owner}:{BRANCH}")
        return found[0] if found else None

    def commands(self):
        """Unanswered commands from people, oldest first."""
        since = (self.now - timedelta(days=LOOKBACK_DAYS)).strftime("%Y-%m-%dT%H:%M:%SZ")
        comments = self.gh.rest_paginated(
            f"{self.root}/issues/comments?sort=created&direction=asc&since={since}&per_page=100")
        comments = [c for c in comments if c.get("user")]  # null: a deleted account
        answered = {int(n) for c in comments if c["user"]["login"] == BOT
                    for n in REPLY_RE.findall(c.get("body") or "")}
        out = []
        for c in comments:
            match = COMMAND_RE.match(c.get("body") or "")
            # `since` goes by last edit: an old comment edited now isn't a command
            if (match and c["user"].get("type") != "Bot" and c["id"] not in answered
                    and "/pull/" not in c["html_url"] and c["created_at"] >= since):
                options = {k.lower(): v for k, v in OPTION_RE.findall(match.group(2))}
                out.append({"id": c["id"], "verb": match.group(1).lower(), "options": options,
                            "actor": c["user"]["login"],
                            "issue": int(c["issue_url"].rsplit("/", 1)[1])})
        return sorted(out, key=lambda c: c["id"])

    def reply(self, command, text):
        self.gh.rest("POST", f"{self.root}/issues/{command['issue']}/comments",
                     {"body": f"<!-- new-bounties:re={command['id']} -->\n{text}"})

    def push(self, master, text, message):
        """Point the branch at one commit on master that changes bounty.yaml."""
        git = f"{self.root}/git"
        tree = self.gh.rest("GET", f"{git}/commits/{master}")["tree"]["sha"]
        tree = self.gh.rest("POST", f"{git}/trees", {"base_tree": tree, "tree": [
            {"path": BOUNTIES, "mode": "100644", "type": "blob", "content": text}]})["sha"]
        commit = self.gh.rest("POST", f"{git}/commits", {
            "message": message, "tree": tree, "parents": [master]})["sha"]
        try:
            self.gh.rest("PATCH", f"{git}/refs/heads/{BRANCH}", {"sha": commit, "force": True})
        except GitHubError as e:
            if e.status not in (404, 422):
                raise
            self.gh.rest("POST", f"{git}/refs", {"ref": f"refs/heads/{BRANCH}", "sha": commit})

    def run(self):
        branch = self.gh.rest("GET", self.root)["default_branch"]
        master = self.gh.rest("GET", f"{self.root}/git/ref/heads/{branch}")["object"]["sha"]
        base_text, listed_text = self.file(BOUNTIES, master), self.file(PROPOSERS, master)
        listed, done = proposers(listed_text), on_board(base_text, self.gh.repo)
        pr = self.open_pr()
        before = read_pending(pr["body"]) if pr else []
        pending = {i["issue"]: i for i in before}
        replies, issues = [], {}

        for c in self.commands():
            number = c["issue"]
            if c["actor"].lower() not in listed:
                print(f"#{number}: {c['actor']} isn't in {PROPOSERS}; ignored")
                continue
            if c["verb"] == "unaccept":
                if pending.pop(number, None):
                    issues[number] = self.gh.rest("GET", f"{self.root}/issues/{number}")
                    replies.append((c, "Taken out of the next “New bounties” pull request."))
                else:
                    replies.append((c, "This issue isn't waiting in a “New bounties” pull "
                                       "request, so there is nothing to take out."))
                continue
            if number in done:
                replies.append((c, f"This is already on the board as BTY-{done[number]}."))
                continue
            issue = self.gh.rest("GET", f"{self.root}/issues/{number}")
            try:
                if issue["state"] != "open":
                    raise Refused("This issue is closed. Reopen it, then comment `/accept` again.")
                old = pending.get(number)
                item = proposal(issue, c["options"], c["actor"], old)
                pending[number] = {**item, "id": (old or {}).get("id", 0)}
                issues[number] = issue
                replies.append((c, None))
            except Refused as e:
                replies.append((c, str(e)))

        after = settle(pending.values(), base_text, self.gh.repo)
        pr = self.publish(pr, before, after, master, base_text, listed_text, branch)
        ids = {i["issue"]: i["id"] for i in after}
        renumbered = {i["issue"] for i in before if ids.get(i["issue"], i["id"]) != i["id"]}
        for number in sorted(set(issues) | renumbered):
            self.retitle(number, issues.get(number), ids.get(number))
        for c, text in replies:
            if text is None and c["issue"] in ids:
                text = (f"This is now **BTY-{ids[c['issue']]}**. I added it to the next “New "
                        f"bounties” pull request, #{pr['number']}. It goes on the board once a "
                        "maintainer merges that.")
            self.reply(c, text or "Replaced by a later comment.")
        print(f"{len(replies)} command(s) handled, {len(after)} bounties waiting.")

    def publish(self, pr, before, after, master, base_text, listed_text, branch):
        """Bring the branch and pull request in line with `after`; returns the PR."""
        if not after:
            if pr:
                self.gh.rest("PATCH", f"{self.root}/pulls/{pr['number']}", {"state": "closed"})
                print(f"Closed #{pr['number']}: no bounties left to add.")
            return None
        text = append_entries(base_text, after, self.gh.repo)
        if pr and after == before and self.file(BOUNTIES, BRANCH) == text:
            return pr
        validate(base_text, text, listed_text)
        title, body = pr_text(after)
        self.push(master, text, title)
        if pr:
            self.gh.rest("PATCH", f"{self.root}/pulls/{pr['number']}",
                         {"title": title, "body": body})
        else:
            pr = self.gh.rest("POST", f"{self.root}/pulls", {
                "head": BRANCH, "base": branch, "title": title, "body": body})
        # GitHub starts no workflows for this token's pull request, so run the
        # required checks on its branch
        for workflow in CHECKS:
            self.gh.rest("POST", f"{self.root}/actions/workflows/{workflow}/dispatches",
                         {"ref": BRANCH})
        print(f"#{pr['number']}: {title}")
        return pr

    def retitle(self, number, issue, bid):
        issue = issue or self.gh.rest("GET", f"{self.root}/issues/{number}")
        if bid:
            tag = f"[BTY-{bid}]"
        else:  # taken out again: only issues from the form had a prefix
            tag = "[Bounty proposal]" if answer(issue.get("body"), BUILD_HEADING) else ""
        title = f"{tag} {strip_tags(issue['title'])}".strip()
        if title != issue["title"]:
            self.gh.rest("PATCH", f"{self.root}/issues/{number}", {"title": title})


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY"))
    args = parser.parse_args()
    token = os.environ.get("GITHUB_TOKEN")
    if not args.repo or not token:
        parser.error("GITHUB_REPOSITORY and GITHUB_TOKEN are required")
    Sync(GitHub(
        token, args.repo,
        os.environ.get("GITHUB_API_URL", "https://api.github.com"),
        os.environ.get("GITHUB_GRAPHQL_URL", "https://api.github.com/graphql"),
    )).run()


if __name__ == "__main__":
    main()
