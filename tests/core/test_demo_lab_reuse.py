# Zhaojie Chai (ZhaojieC)
"""Fast, artificial controls for the two lab views. No demo files or fitting."""

import json
from datetime import datetime, timedelta
from types import SimpleNamespace

import pytest

from examples import demo_lab_reuse as audit
from tests.core.test_lab_mapping import artifact, files, scenarios

START = datetime(2001, 1, 1)
HOUR = timedelta(hours=1)


@pytest.mark.parametrize("icu", [False, True])
def test_clocks_and_identity(icu):
    """A tied measurement, a late store and a second stay test both clocks."""
    lookup, raw, rows = {}, {}, []
    rules = {"51000": {"unit_regex": None, "lower": 0, "upper": 5}} if icu else None
    for i in (1, 0):
        start = START + i * 96 * HOUR
        end = start + (24 if icu else 48) * HOUR
        aid, sid = f"a{i}", f"s{i}" if icu else None
        lookup["p", end] = [(aid, sid, start, end + HOUR)]
        raw["p", aid] = [
            (start, start + HOUR, "51000", "1", "u"),
            (start, start + HOUR, "51000", "9", "u"),
            (start + HOUR, end + HOUR, "51000", "2", "u"),
            (end, end, "51000", "3", "u"),
        ]
        if icu:
            events = [(start + HOUR, "lab/51000", 1.0, "u")]
        else:
            events = [(start, "lab/51000", "1", "u"), (end, "lab/51000", "3", "u")]
        rows.append({"pid": "p", "end": end, "events": events, "label": -1})
    manifest, records = audit._index("demo", rows, lookup, raw, rules)
    assert manifest == audit._index("demo", rows[::-1], lookup, raw, rules)[0]
    assert len(manifest) == len(records) == 2
    for i, (_, uid, end) in enumerate(manifest):
        assert json.loads(uid) == [
            "demo",
            "p",
            f"a{i}",
            f"s{i}" if icu else None,
            end.isoformat(),
        ]
        assert set(records[uid]) == {"pid", "end", "events"}
    with pytest.raises(ValueError, match="repeated"):
        audit._index("demo", rows * 2, lookup, raw, rules)
    rows[0]["events"].append((end, "lab/51000", "4", "u"))
    with pytest.raises(ValueError, match="timeline"):
        audit._index("demo", rows, lookup, raw, rules)


@pytest.mark.parametrize("matches", [[], [1, 2]], ids=["missing", "ambiguous"])
def test_reject_identity(matches):
    """Never select a stay by position, even with an apparently valid cutoff."""
    row = {"pid": "p", "end": START}
    with pytest.raises(ValueError, match="ambiguous"):
        audit._index("demo", [row], {("p", START): matches}, {}, None)


def test_patient_panels():
    """Two windows per person must travel together in all fifteen splits."""
    manifest = [
        (str(i), f"{j}-{i}", START + j * HOUR) for j in (0, 1) for i in range(50)
    ]
    panels = list(audit._panels(manifest))
    assert len(panels) == 15
    for _, train, held in panels:
        assert not set(train).intersection(held)
        for group in (train, held):
            assert all((i + 50) % 100 in group for i in group)


def test_projection():
    """Drop values and units. Reject the wrong ID even if it is in range."""
    events = [(START, "lab/51000", "12", "u")]
    tokenizer = SimpleNamespace(event_to_id=lambda c, v: 1000)
    model = SimpleNamespace(tokenizer=tokenizer)
    assert audit._projection("CLMBR", model, events) == [
        (START, "lab/51000", None, None)
    ]
    for wrong in (1001, None, False):
        tokenizer.event_to_id = lambda c, v, n=wrong: n
        with pytest.raises(ValueError):
            audit._projection("CLMBR", model, events)
    with pytest.raises(ValueError):
        audit._expected_code("lab/051000")


def test_count_drift():
    """A missing read is a failure even if replay makes zero encoder calls."""
    model = {"unique_training_windows": 213, "modes": {}}
    for mode, (rows, calls) in zip(
        audit.ROUTES, [(713, 54), (713, 54), (213, 35), (0, 0)], strict=True
    ):
        model["modes"][mode] = {
            "reads": 713,
            "batches": 54,
            "encoder_rows": rows,
            "forward_calls": calls,
        }
    record = {
        "people": 98,
        "windows": 214,
        "events": 5381,
        "models": dict.fromkeys(audit.control.KINDS, model),
    }
    audit._verify(audit.lab.TASK.__name__, record)
    model["modes"]["replay"]["reads"] -= 1
    with pytest.raises(AssertionError):
        audit._verify(audit.lab.TASK.__name__, record)


@pytest.mark.parametrize(
    "kind,doc,kwargs", [pytest.param(k, d, kw, id=n) for n, k, d, kw in scenarios()]
)
def test_bad_mapping(tmp_path, kind, doc, kwargs):
    """A malformed local dictionary cannot stand in for an official mapping."""
    state, model, special = audit.guard.local(*files(tmp_path, kind, doc, **kwargs))
    assert state == "unavailable_invalid_or_unsupported"
    assert model is None and not special


@pytest.mark.parametrize("kind", ["CLMBR", "HFEHR"])
def test_mock_bins(tmp_path, kind):
    """The two artificial tokenizers differ at the upper endpoint."""
    state, model, _ = audit.guard.local(*files(tmp_path, kind, artifact(kind)))
    assert state == "local_file_user_attested"
    token = model.event_to_id
    assert token("lab/mock", ("1", "unit")) is not None
    for pair in (("1", "other"), ("nan", "unit"), ("3", "unit")):
        assert token("lab/mock", pair) is None
    assert (token("lab/mock", ("2", "unit")) is None) == (kind == "CLMBR")
