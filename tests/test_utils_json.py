"""Tests for the JSON helpers in :mod:`pyhealth.utils`."""

import json

import pytest

from pyhealth.utils import load_json, save_json


def test_save_and_load_json_round_trip(tmp_path):
    data = {"patient_id": 123, "codes": ["I10", "E11"], "score": 0.5}
    path = tmp_path / "result.json"

    save_json(data, path)

    assert load_json(path) == data
    assert json.loads(path.read_text(encoding="utf-8")) == data


def test_save_json_creates_parent_directories(tmp_path):
    path = tmp_path / "nested" / "deeper" / "result.json"

    save_json({"ok": True}, path)

    assert path.is_file()
    assert load_json(path) == {"ok": True}


def test_load_json_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_json(tmp_path / "missing.json")
