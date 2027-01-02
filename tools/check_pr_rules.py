#!/usr/bin/env python3
"""
CI gate enforcing PyHealth's PR contribution rules.

Rules enforced whenever a PR touches pyhealth/**/*.py:

    1. Lint: lines added or modified in touched pyhealth/**/*.py files must
       be free of ruff violations. Pre-existing violations elsewhere in a
       touched file are not flagged.
    2. Docstring examples: new or modified top-level public classes/
       functions in pyhealth/**/*.py must include a '>>>' usage example in
       their docstring.

Rule enforced when the PR's title claims a bounty ([BTY-<id>] or
[Bounty-<id>]), read from the PR_TITLE and PR_BODY environment variables:

    3. Bounty section: the description has a "Bounty" section that names the
       paper with a link (the same paper bounty.yaml links, when it links
       one), the official code (or "none"), the files that describe the
       method (which must exist and link the paper), what is delivered, what
       is not delivered and the deviations from the paper ("none" allowed for
       the last two). A research bounty (category "research") may give
       "Paper: none". See the "Bounty Pull Requests" section of
       docs/how_to_contribute.rst. bounty.yaml is read from <base>, so a PR
       can't change what it is checked against.

Only the PR's own changes count: diffs start from the merge base of
<base> and <head>, so a branch that is behind master is not blamed for lines
master changed since it branched off. Run it with <head> checked out.

In CI, <head> is GitHub's test merge of the PR into master (the default
checkout) and <base> its first parent, the master it merged into. That diff is
exactly the PR's changes, its line numbers match the checked-out files, and
this script is master's copy, so a PR branched before a fix here still gets it.

Usage:
    python tools/check_pr_rules.py --base <base_sha> --head <head_sha>
    python tools/check_pr_rules.py --base upstream/master --head HEAD  # local
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def sh(*args):
    return subprocess.run(
        args, cwd=REPO_ROOT, capture_output=True, text=True, check=True
    ).stdout


def changed_files(base, head):
    """Files the PR adds or modifies, compared with the merge base."""
    out = sh("git", "diff", "--name-only", "--diff-filter=ACMR", f"{base}...{head}")
    return [line.strip() for line in out.splitlines() if line.strip()]


def added_lines(base, head, path):
    """Line numbers in `path` at `head` added or modified since the merge base."""
    out = sh("git", "diff", "--unified=0", f"{base}...{head}", "--", path)
    lines = set()
    for line in out.splitlines():
        if not line.startswith("@@"):
            continue
        plus = line.split("+")[1].split(" ")[0]
        if "," in plus:
            start, count = (int(x) for x in plus.split(","))
        else:
            start, count = int(plus), 1
        lines |= set(range(start, start + count))
    return lines


def check_lint(files, base, head):
    py_files = [
        f
        for f in files
        if f.startswith("pyhealth/") and f.endswith(".py") and (REPO_ROOT / f).exists()
    ]
    if not py_files:
        return []
    result = subprocess.run(
        ["ruff", "check", "--output-format=json", *py_files],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
    )
    if not result.stdout.strip():
        return []
    problems = []
    for v in json.loads(result.stdout):
        path = Path(v["filename"]).resolve().relative_to(REPO_ROOT).as_posix()
        line = v["location"]["row"]
        if line in added_lines(base, head, path):
            problems.append(f"{path}:{line}: {v['code']} {v['message']}")
    return problems


def check_docstring_examples(files, base, head):
    problems = []
    for path in files:
        if not (path.startswith("pyhealth/") and path.endswith(".py")):
            continue
        full = REPO_ROOT / path
        if not full.exists():
            continue
        added = added_lines(base, head, path)
        if not added:
            continue
        try:
            tree = ast.parse(full.read_text())
        except SyntaxError:
            continue
        for node in ast.iter_child_nodes(tree):
            if not isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if node.name.startswith("_"):
                continue
            span = set(range(node.lineno, node.end_lineno + 1))
            if not span & added:
                continue
            doc = ast.get_docstring(node)
            if not doc or ">>>" not in doc:
                kind = "class" if isinstance(node, ast.ClassDef) else "function"
                problems.append(
                    f"{path}:{node.lineno}: public {kind} '{node.name}' is "
                    "new/modified but its docstring has no '>>>' usage example."
                )
    return problems


TITLE_TAG_RE = re.compile(r"\[\s*(?:bounty|bty)\s*-\s*(\d+)\s*\]", re.IGNORECASE)
URL_RE = re.compile(r"https?://[^\s)>\]]+")
GUIDE = "docs/how_to_contribute.rst, section 'Bounty Pull Requests'"
# label -> field; matched at the start of a line, after an optional bullet or bold
BOUNTY_FIELDS = (
    ("paper", "paper"),
    ("official code", "code"),
    ("method described in", "method"),
    ("not delivered", "not_delivered"),
    ("delivered", "delivered"),
    ("deviations from the paper", "deviations"),
)
# optional: the arXiv version of a paper published elsewhere, so the review can
# read it (the review checks that its title matches the published paper's)
OPTIONAL_FIELDS = (("arxiv version", "arxiv"),)
_FIELD_RE = re.compile(
    r"^\s*(?:[-*+]\s+)?(?:\*\*|__)?\s*("
    + "|".join(re.escape(label) for label, _ in BOUNTY_FIELDS + OPTIONAL_FIELDS)
    + r")\s*(?:\*\*|__)?\s*:\s*(?:\*\*|__)?(.*)$",
    re.IGNORECASE,
)


def paper_key(url):
    """What identifies a paper link: its arXiv id, its DOI or the bare URL."""
    url = url.strip().rstrip("/.,;")
    arxiv = re.search(r"arxiv\.org/(?:abs|pdf|html)/(\d{4}\.\d{4,5})", url, re.I)
    if arxiv:
        return f"arxiv:{arxiv.group(1)}"
    doi = re.search(r"(10\.\d{4,9}/[^\s?#]+)", url)
    if doi:
        return f"doi:{doi.group(1).lower().removesuffix('.pdf')}"
    nature = re.search(r"nature\.com/articles/([a-z0-9.-]+)", url, re.I)
    if nature:
        return f"doi:10.1038/{nature.group(1).lower().removesuffix('.pdf')}"
    return re.sub(r"^https?://(www\.)?", "", url).lower()


def parse_bounty_section(body):
    """Fields of the description's "Bounty" section, or None if it has none."""
    lines = body.replace("\r\n", "\n").split("\n")
    start = level = None
    for i, line in enumerate(lines):
        m = re.match(r"^(#{1,6})\s*bounty\b", line.strip(), re.IGNORECASE)
        if m:
            start, level = i + 1, len(m.group(1))
            break
    if start is None:
        return None
    fields, current = {}, None
    for line in lines[start:]:
        heading = re.match(r"^(#{1,6})\s", line.strip())
        if heading and len(heading.group(1)) <= level:
            break
        m = _FIELD_RE.match(line)
        if m:
            current = dict(BOUNTY_FIELDS + OPTIONAL_FIELDS)[m.group(1).lower()]
            fields[current] = m.group(2).strip()
        elif current and line.strip():
            fields[current] = (fields[current] + "\n" + line.strip()).strip()
    return fields


def bounty_entry(base, bounty_id):
    """The bounty's entry in bounty.yaml at <base>, or None."""
    import yaml  # only needed for bounty PRs

    try:
        text = sh("git", "show", f"{base}:bounty.yaml")
    except subprocess.CalledProcessError:
        return None
    for entry in (yaml.safe_load(text) or {}).get("bounty") or []:
        if isinstance(entry, dict) and entry.get("id") == bounty_id:
            return entry
    return None


def check_bounty_section(title, body, base):
    tag = TITLE_TAG_RE.search(title or "")
    if not tag:
        return []
    bounty_id = int(tag.group(1))
    entry = bounty_entry(base, bounty_id)
    if entry is None:
        return [f"the title claims bounty {bounty_id}, which bounty.yaml doesn't list."]
    fields = parse_bounty_section(body or "")
    if fields is None:
        return [
            f"the title claims bounty {bounty_id}, but the description has no '## Bounty' "
            f"section. Add one as described in {GUIDE}."
        ]
    problems = []
    missing = [label for label, key in BOUNTY_FIELDS if not fields.get(key)]
    if missing:
        problems.append(
            "the Bounty section is missing or leaves empty: "
            + ", ".join(f"'{m.capitalize()}:'" for m in missing)
            + ". Write 'none' where nothing applies."
        )

    # the first link is the paper cited; others on the line don't count
    paper_urls = URL_RE.findall(fields.get("paper", ""))[:1]
    description = str(entry.get("description", ""))
    listed = re.search(r"\[paper\]\((https?://[^)\s]+)\)", description, re.I)
    listed_arxiv = re.search(r"\[arxiv\]\((https?://[^)\s]+)\)", description, re.I)
    # the paper bounty.yaml names, as published and as its arXiv version
    listed_keys = {paper_key(m.group(1)) for m in (listed, listed_arxiv) if m}
    # a research bounty poses a question instead of a paper: "Paper: none" is fine
    research = str(entry.get("category", "")).strip().lower() == "research"
    if fields.get("paper") and not paper_urls and not research:
        problems.append("'Paper:' has no link. Give the paper's title and its arXiv, DOI or PDF link.")
    elif paper_urls and listed and not listed_keys & {paper_key(u) for u in paper_urls}:
        problems.append(
            f"'Paper:' doesn't link the paper bounty.yaml lists for bounty {bounty_id} "
            f"({listed.group(1)}). Link that paper, or ask a maintainer to correct bounty.yaml."
        )

    arxiv_urls = URL_RE.findall(fields.get("arxiv", ""))[:1]
    if fields.get("arxiv") and fields["arxiv"].strip().lower() not in ("none", "n/a"):
        listed_arxiv_keys = {k for k in listed_keys if k.startswith("arxiv:")}
        if not arxiv_urls or not paper_key(arxiv_urls[0]).startswith("arxiv:"):
            problems.append("'arXiv version:' has no arxiv.org link. Give the arXiv abs page, or 'none'.")
        elif listed_arxiv_keys and paper_key(arxiv_urls[0]) not in listed_arxiv_keys:
            problems.append(
                f"'arXiv version:' doesn't match the arXiv version bounty.yaml lists for bounty "
                f"{bounty_id}. Link that one, or ask a maintainer to correct bounty.yaml."
            )

    if fields.get("method"):
        paths = [p.strip("`'\" ,;").rstrip(".") for p in re.findall(r"[`'\"]?((?:docs|pyhealth)/[\w./-]+)", fields["method"])]
        existing = [p for p in paths if (REPO_ROOT / p).is_file()]
        if not paths:
            problems.append(
                "'Method described in:' names no file. Give the docs/ page or pyhealth/ module "
                "whose documentation describes the paper's method."
            )
        elif not existing:
            problems.append(
                "'Method described in:' names files that don't exist: " + ", ".join(paths) + "."
            )
        elif paper_urls:
            keys = {paper_key(u) for u in paper_urls + arxiv_urls} | listed_keys
            texts = [(REPO_ROOT / p).read_text(errors="replace") for p in existing]
            if not any(paper_key(u) in keys for t in texts for u in URL_RE.findall(t)):
                problems.append(
                    "none of the files in 'Method described in:' links the paper. Cite it there "
                    "with the same link as in 'Paper:'."
                )
    return [f"Bounty: {p}" for p in problems]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, help="base commit SHA")
    parser.add_argument("--head", required=True, help="head commit SHA")
    args = parser.parse_args()

    files = changed_files(args.base, args.head)
    problems = (
        check_lint(files, args.base, args.head)
        + check_docstring_examples(files, args.base, args.head)
        + check_bounty_section(
            os.environ.get("PR_TITLE"), os.environ.get("PR_BODY"), args.base
        )
    )

    if problems:
        print("PR contribution rules failed:\n")
        for p in problems:
            print(f"  - {p}")
        print(f"\n{len(problems)} issue(s) found. See CONTRIBUTING.md for details.")
        sys.exit(1)

    print("All PR contribution rules passed.")


if __name__ == "__main__":
    main()
