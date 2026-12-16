"""Check a pull request that adds bounties to bounty.yaml.

Usage (CI runs this on GitHub's test merge, whose first parent is master):
    python tools/check_bounty_additions.py --base HEAD^1 --head HEAD --author <login>

A pull request that adds no bounty id always passes. One that adds an id must:

  1. come from someone listed in .github/bounty_proposers.yml, read from the
     base commit so a pull request can't add its own author, or from the bot
     that collects the proposals they accepted (tools/accept_bounties.py);
  2. use ids above every existing one, and leave existing bounties unchanged;
  3. add the bounty as open: `complete` empty and no `remaining`;
  4. for category "clinical", link the GitHub issue that holds the brief and the
     discussion.

This only checks the form. A maintainer still reviews the pull request.
"""

import argparse
import re
import subprocess
import sys

import yaml

BOUNTIES = "bounty.yaml"
BOT = "github-actions[bot]"
PROPOSERS = ".github/bounty_proposers.yml"
ISSUE_RE = re.compile(r"https://github\.com/sunlabuiuc/PyHealth/issues/\d+\b", re.I)


def entries(text):
    """Bounties in a bounty.yaml text, keyed by id; raises ValueError if unusable."""
    data = yaml.safe_load(text) or {}
    out = {}
    for entry in data.get("bounty") or []:
        bid = entry.get("id") if isinstance(entry, dict) else None
        if not isinstance(bid, int) or isinstance(bid, bool):
            raise ValueError("every bounty needs an integer `id`")
        if bid in out:
            raise ValueError(
                f"BTY-{bid} is used twice; give the new bounty the next free id"
            )
        out[bid] = entry
    return out


def proposers(text):
    """Lowercased logins from bounty_proposers.yml (GitHub logins ignore case)."""
    data = yaml.safe_load(text) or {}
    return {str(login).lower() for login in data.get("proposers") or []}


def check(base_text, head_text, proposers_text, author):
    """Return a list of problems; empty when the pull request may go to review."""
    base = entries(base_text)
    try:
        head = entries(head_text)
    except (ValueError, yaml.YAMLError) as e:
        return [f"{BOUNTIES}: {e}"]
    added = sorted(set(head) - set(base))
    if not added:
        return []
    errors = []
    if author != BOT and author.lower() not in proposers(proposers_text):
        errors.append(
            f"{author or 'the author'} isn't listed in {PROPOSERS}. Propose the "
            "bounty in an issue instead, and a listed person will add it: "
            "https://pyhealth.readthedocs.io/en/latest/propose_a_bounty.html"
        )
    changed = sorted(b for b in base if head.get(b) != base[b])
    if changed:
        errors.append(
            "a pull request that adds bounties can't change or remove existing "
            f"ones ({', '.join(f'BTY-{b}' for b in changed)}); use a separate one"
        )
    highest = max(base, default=0)
    for bid in added:
        entry = head[bid]
        if bid <= highest:
            errors.append(f"BTY-{bid}: new ids start at {highest + 1}")
        if entry.get("complete") is not None or entry.get("remaining"):
            errors.append(
                f"BTY-{bid}: a new bounty starts open, with `complete: ~` and no "
                "`remaining`"
            )
        if entry.get("category") == "clinical" and not ISSUE_RE.search(
            str(entry.get("description") or "")
        ):
            errors.append(
                f"BTY-{bid}: a clinical bounty's description must link its GitHub "
                "issue (https://github.com/sunlabuiuc/PyHealth/issues/<number>)"
            )
    return errors


def show(ref, path):
    """Contents of `path` at `ref`, or '' if it isn't there."""
    result = subprocess.run(
        ["git", "show", f"{ref}:{path}"], capture_output=True, text=True, check=False
    )
    return result.stdout if result.returncode == 0 else ""


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--base", required=True)
    parser.add_argument("--head", required=True)
    parser.add_argument("--author", required=True, help="the PR author's login")
    args = parser.parse_args(argv)
    errors = check(
        show(args.base, BOUNTIES),
        show(args.head, BOUNTIES),
        show(args.base, PROPOSERS),
        args.author,
    )
    if errors:
        print("Bounty additions check failed:\n")
        print("\n".join(f"  - {e}" for e in errors))
        return 1
    print("Bounty additions check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
