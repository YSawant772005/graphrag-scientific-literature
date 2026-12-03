"""Unit tests for JSON/JSONL and hashing helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from sci_graphrag.io import read_json, read_jsonl, sha256_file, sha256_ints, write_json, write_jsonl


def test_jsonl_round_trip_and_hashes(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    count = write_jsonl(path, [{"b": 2, "a": 1}, {"c": 3}])
    rows = list(read_jsonl(path))

    assert count == 2
    assert rows == [{"a": 1, "b": 2}, {"c": 3}]
    assert len(sha256_file(path)) == 64
    assert sha256_ints([1, 2, 3]) == sha256_ints([1, 2, 3])
    assert sha256_ints([1, 2, 3]) != sha256_ints([3, 2, 1])


def test_json_round_trip(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "value.json"
    write_json(path, {"z": 1, "a": [2, 3]})

    assert read_json(path) == {"a": [2, 3], "z": 1}


def test_invalid_jsonl_reports_line_number(tmp_path: Path) -> None:
    path = tmp_path / "bad.jsonl"
    path.write_text('{"ok": true}\nnot-json\n', encoding="utf-8")

    with pytest.raises(ValueError, match="line 2"):
        list(read_jsonl(path))
