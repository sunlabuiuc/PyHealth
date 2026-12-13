"""Tests for tools/record_bounty_status.py."""
import json
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from record_bounty_status import apply_all, clean_items, format_credit, set_status  # noqa: E402

YAML = """# header comment
bounty:
  - id: 1
    priority: 1
    category: model
    title: First
    description: "One. [paper](https://arxiv.org/abs/1)"
    complete: ~
    remaining:
      - "old item"
      - "another"

  # a comment between entries
  - id: 2
    priority: 2
    category: research
    title: Second
    description: "Two."
    complete: ~
  - id: 3
    priority: 3
    category: task
    title: Third
    description: "Three."
    complete: "@x (#5)"
"""


def entry(text, bid):
    return next(e for e in yaml.safe_load(text)["bounty"] if e["id"] == bid)


def test_complete_replaces_remaining_and_keeps_layout():
    d = {"id": 1, "status": "complete", "credit": [{"login": "a", "prs": [9, 7]}, {"login": "b", "prs": [8]}]}
    out = set_status(YAML, d)
    e = entry(out, 1)
    assert e["complete"] == "@a (#7, #9), @b (#8)"
    assert "remaining" not in e
    assert "# header comment" in out and "# a comment between entries" in out
    assert entry(out, 2) == entry(YAML, 2) and entry(out, 3) == entry(YAML, 3)


def test_partial_sets_remaining_and_cleans_items():
    d = {"id": 2, "status": "partial", "remaining": ["Add  the\nMIMIC-IV task", "ask @someone", "Add the MIMIC-IV task"]}
    e = entry(set_status(YAML, d), 2)
    assert e["complete"] is None
    assert e["remaining"] == ["Add the MIMIC-IV task", "ask someone"]


def test_partial_on_last_entry_and_on_complete_entry():
    out = set_status(YAML, {"id": 3, "status": "partial", "remaining": ['quote " and: colon']})
    e = entry(out, 3)
    assert e["complete"] is None and e["remaining"] == ['quote " and: colon']


def test_apply_all_drops_no_op_decisions():
    same = {"id": 3, "status": "complete", "credit": [{"login": "x", "prs": [5]}]}
    new = {"id": 2, "status": "partial", "remaining": ["item"]}
    out, applied = apply_all(YAML, [same, new])
    assert applied == [new]
    assert entry(out, 2)["remaining"] == ["item"]


def test_unknown_id_raises():
    try:
        set_status(YAML, {"id": 99, "status": "partial", "remaining": []})
    except KeyError:
        return
    raise AssertionError("expected KeyError")


def test_helpers():
    assert format_credit([{"login": "a", "prs": [2, 1]}]) == "@a (#1, #2)"
    assert len(clean_items(["x" * 400])[0]) == 300
    assert len(clean_items([str(i) for i in range(30)])) == 15


def test_cli_on_real_bounty_yaml(tmp_path):
    """The real file keeps every other entry unchanged and still validates."""
    path = tmp_path / "bounty.yaml"
    original = (ROOT / "bounty.yaml").read_text(encoding="utf-8")
    path.write_text(original, encoding="utf-8")
    first = yaml.safe_load(original)["bounty"]
    target = next(e for e in first if e.get("remaining"))
    decisions = tmp_path / "d.json"
    decisions.write_text(json.dumps([{"id": target["id"], "status": "complete", "source_pr": 1,
                                      "credit": [{"login": "someone", "prs": [1]}]}]))
    summary = tmp_path / "s.md"
    subprocess.run([sys.executable, str(ROOT / "tools" / "record_bounty_status.py"),
                    "--decisions", str(decisions), "--bounty-file", str(path), "--summary", str(summary)],
                   check=True, capture_output=True)
    after = yaml.safe_load(path.read_text(encoding="utf-8"))["bounty"]
    for old, new in zip(first, after):
        if old["id"] == target["id"]:
            assert new["complete"] == "@someone (#1)" and "remaining" not in new
        else:
            assert old == new
    assert f"BTY-{target['id']}" in summary.read_text()
    assert len(json.loads(decisions.read_text())) == 1
