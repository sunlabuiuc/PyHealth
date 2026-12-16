#!/usr/bin/env python3
"""
Record bounty statuses in bounty.yaml, for the "Bounty status" pull request.

When a bounty PR merges, .github/workflows/bounty_status.yml turns the AI
review's bounty status (or a maintainer's `/bounty` command) into a decision
and keeps every pending decision in one pull request that edits bounty.yaml.
A maintainer merging that pull request is the one manual step: the board and
the website (in its nightly sync) then update on their own.

This script applies the decisions to bounty.yaml as text, so the file's
comments and layout stay as they are. A decision is one of:

    {"id": 30, "status": "complete", "credit": [{"login": "a", "prs": [1, 2]}]}
    {"id": 30, "status": "partial", "remaining": ["item", ...]}

"complete" sets `complete: "@a (#1, #2)"`, keeping any credit the entry
already has, and drops `remaining`; "partial"
sets `complete: ~` and replaces `remaining` (on a complete entry, only when a
maintainer decided it). Decisions that change nothing are
dropped from the output list, so the pull request lists only real changes.

Usage:
    python tools/record_bounty_status.py --decisions pending.json \\
        [--bounty-file bounty.yaml] [--summary body.md]
"""
import argparse
import json
import os
import re
import sys
from pathlib import Path

# Shared on purpose: bounty.yaml has one validator, the board's loader. This
# tool re-checks its own output with it, so it can never write a file the
# board would then reject.
sys.path.insert(0, str(Path(__file__).resolve().parent))
from update_bounty_board import load_bounties  # noqa: E402

import yaml  # noqa: E402

MAX_ITEMS = 15
MAX_ITEM_CHARS = 300
ENTRY_RE = re.compile(r"^  - id:\s*(\d+)\s*$")


def format_credit(credit):
    """[{login, prs}] -> '@a (#1, #2), @b (#3)', the format bounty.yaml uses."""
    return ", ".join(
        f"@{c['login']} ({', '.join(f'#{n}' for n in sorted(c['prs']))})"
        for c in credit
    )


CREDIT_RE = re.compile(r"@([A-Za-z0-9][A-Za-z0-9-]*)(?:\s*\(([^)]*)\))?")


def merge_credit(existing, credit):
    """The entry's current `complete:` text with `credit` added.

    Credit already recorded is never dropped: people credited by hand (for
    PRs without a [BTY] tag) or by an earlier decision keep their place, and
    new PRs are added to their author's list. Parts that aren't "@a (#1)"
    (an older note such as "@a (email)") are kept as written.
    """
    parts = []  # ("raw", text) or ("login", login), in first-seen order
    prs = {}
    for m in CREDIT_RE.finditer(existing or ""):
        numbers = [int(n) for n in re.findall(r"#(\d+)", m.group(2) or "")]
        if not numbers:
            parts.append(("raw", m.group(0)))
            continue
        if m.group(1) not in prs:
            parts.append(("login", m.group(1)))
            prs[m.group(1)] = set()
        prs[m.group(1)].update(numbers)
    for c in credit:
        if c["login"] not in prs:
            parts.append(("login", c["login"]))
            prs[c["login"]] = set()
        prs[c["login"]].update(int(n) for n in c["prs"])
    return ", ".join(
        value if kind == "raw" else format_credit([{"login": value, "prs": prs[value]}])
        for kind, value in parts
    )


def current_complete(lines):
    """The `complete:` value of an entry's lines, or None."""
    for line in lines:
        if line.startswith("    complete:"):
            value = yaml.safe_load(line.split(":", 1)[1])
            return value if isinstance(value, str) else None
    return None


def clean_items(items):
    """Short, single-line, neutral to-do items: no @-mentions, no duplicates."""
    out = []
    for item in items or []:
        text = re.sub(r"\s+", " ", str(item)).strip().replace("@", "")
        if len(text) > MAX_ITEM_CHARS:
            text = text[: MAX_ITEM_CHARS - 1].rstrip() + "…"
        if text and text not in out:
            out.append(text)
    return out[:MAX_ITEMS]


def _quote(text):
    # a JSON string is a valid YAML double-quoted scalar
    return json.dumps(text, ensure_ascii=False)


def entry_span(lines, bid):
    """(start, end) line indexes of bounty `bid`'s entry; end is exclusive and
    excludes trailing blank or comment lines."""
    start = next(
        (i for i, line in enumerate(lines)
         if (m := ENTRY_RE.match(line.rstrip("\n"))) and int(m.group(1)) == bid),
        None,
    )
    if start is None:
        raise KeyError(f"bounty {bid} is not in bounty.yaml")
    end = start + 1
    while end < len(lines) and not ENTRY_RE.match(lines[end].rstrip("\n")):
        end += 1
    while end > start + 1 and (
        not lines[end - 1].strip() or lines[end - 1].lstrip().startswith("#")
    ):
        end -= 1
    return start, end


def set_status(text, decision):
    """Return bounty.yaml `text` with `decision` applied to its entry."""
    lines = text.splitlines(keepends=True)
    start, end = entry_span(lines, int(decision["id"]))
    existing = current_complete(lines[start:end])
    if decision["status"] == "partial" and existing and not decision.get("decided_by"):
        # a later PR on a finished bounty: only a maintainer's `/bounty
        # partial` reopens it, so its credit is never dropped by an AI status
        return text
    kept, skipping = [], False
    for line in lines[start:end]:
        if line.startswith("    complete:"):
            skipping = False
            continue
        if line.startswith("    remaining:"):
            skipping = True
            continue
        if skipping and (line.startswith("      ") or not line.strip()):
            continue
        skipping = False
        kept.append(line)
    if kept and not kept[-1].endswith("\n"):
        kept[-1] += "\n"
    if decision["status"] == "complete":
        kept.append(f"    complete: {_quote(merge_credit(existing, decision['credit']))}\n")
    elif decision["status"] == "partial":
        kept.append("    complete: ~\n")
        items = clean_items(decision.get("remaining"))
        if items:
            kept.append("    remaining:\n")
            kept.extend(f"      - {_quote(item)}\n" for item in items)
    else:
        raise ValueError(f"unknown status {decision['status']!r}")
    return "".join(lines[:start] + kept + lines[end:])


def entry_of(text, bid):
    data = yaml.safe_load(text) or {}
    return next((e for e in data.get("bounty") or [] if e.get("id") == bid), {})


def summarize(decisions, text):
    """Markdown list of the changes, for the pull request's description."""
    out = []
    for d in decisions:
        entry = entry_of(text, int(d["id"]))
        title = entry.get("title", "")
        source = f" (from #{d['source_pr']})" if d.get("source_pr") else ""
        by = f", {d['decided_by']}" if d.get("decided_by") else ""
        if d["status"] == "complete":
            line = f"- **BTY-{d['id']} {title}**: complete, credited to {entry.get('complete') or format_credit(d['credit'])}{source}{by}."
        else:
            items = clean_items(d.get("remaining"))
            line = f"- **BTY-{d['id']} {title}**: partial{source}{by}. Still needed:\n" + "\n".join(
                f"  - {item}" for item in items)
        if entry.get("category") == "research":
            line += "\n  - Research bounty: merge once the contributor has posted their write-up on Discord and the question's owner has signed off."
        if d.get("note"):
            line += f"\n  - {d['note']}"
        out.append(line)
    return "\n".join(out)


def apply_all(text, decisions):
    """(new text, decisions that changed something), in id order."""
    applied = []
    for d in sorted(decisions, key=lambda d: int(d["id"])):
        try:
            new = set_status(text, d)
        except KeyError as e:
            # removed from bounty.yaml while it waited: don't hold up the rest
            print(f"::warning::skipped: {e.args[0]}")
            continue
        if new != text:
            applied.append(d)
            text = new
    return text, applied


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--decisions", required=True,
                        help="JSON list of decisions; rewritten with only those that change bounty.yaml")
    parser.add_argument("--bounty-file", default=str(Path(__file__).resolve().parents[1] / "bounty.yaml"))
    parser.add_argument("--summary", help="write a Markdown list of the changes here")
    args = parser.parse_args()

    path = Path(args.bounty_file)
    decisions = json.loads(Path(args.decisions).read_text(encoding="utf-8"))
    text, applied = apply_all(path.read_text(encoding="utf-8"), decisions)
    # validate a copy first, so an invalid result never replaces bounty.yaml
    tmp = path.with_name(path.name + ".new")
    tmp.write_text(text, encoding="utf-8")
    try:
        load_bounties(tmp)  # exits if the result is invalid
    except BaseException:
        tmp.unlink()
        raise
    os.replace(tmp, path)
    Path(args.decisions).write_text(json.dumps(applied, indent=1), encoding="utf-8")
    if args.summary:
        Path(args.summary).write_text(summarize(applied, text) + "\n", encoding="utf-8")
    print(f"{len(applied)} of {len(decisions)} decisions change bounty.yaml")


if __name__ == "__main__":
    main()
