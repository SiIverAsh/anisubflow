from __future__ import annotations

from pathlib import Path

import pytest

from anisubflow.models import ResilientJSONL, safe_output_path


def test_resilient_jsonl_heals_truncated_tail_and_appends_cleanly(tmp_path: Path) -> None:
    jsonl_file = tmp_path / "04_translated.jsonl"
    jsonl_file.write_text(
        '{"id": 1, "ja_raw": "おはよう", "zh": "早安"}\n'
        '{"id": 2, "ja_raw": "行くよ", "zh": "走吧"}\n'
        '{"id": 3, "ja_raw": "待って", "zh": "等一下',  # Simulated power-loss half line
        encoding="utf-8",
    )

    rows, repaired = ResilientJSONL.load(jsonl_file)
    assert repaired == 1
    assert [r["id"] for r in rows] == [1, 2]

    # Subsequent batch append must remain valid JSONL on a new line
    ResilientJSONL.append_batch(jsonl_file, [{"id": 3, "ja_raw": "待って", "zh": "等一下"}])
    rows_after, repaired_after = ResilientJSONL.load(jsonl_file)
    assert repaired_after == 0
    assert [r["id"] for r in rows_after] == [1, 2, 3]


def test_safe_output_path_never_overwrites_media_or_existing_ass(tmp_path: Path) -> None:
    raw_mkv = tmp_path / "Episode01.mkv"
    raw_mkv.write_bytes(b"fake-mkv")
    with pytest.raises(ValueError, match="protected media extension"):
        safe_output_path(raw_mkv, overwrite=True)

    existing_ass = tmp_path / "Episode01.zh-ja.ass"
    existing_ass.write_text("[Script Info]\n", encoding="utf-8")

    next_ass = safe_output_path(existing_ass, overwrite=False)
    assert next_ass.name == "Episode01.zh-ja.1.ass"
    assert safe_output_path(existing_ass, overwrite=True) == existing_ass
