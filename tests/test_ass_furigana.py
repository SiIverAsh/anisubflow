from __future__ import annotations

from pathlib import Path

import pysubs2

from anisubflow.config import PipelineConfig
from anisubflow.models import SubtitleSegment
from anisubflow.stages.s5_render_ass import (
    format_jp_with_inline_furigana,
    run_stage5_render_ass,
    split_okurigana,
)


def test_okurigana_stripping_avoids_duplicate_kana_in_furigana() -> None:
    prefix, core, reading, suffix = split_okurigana("食べる", "たべる")
    assert (prefix, core, reading, suffix) == ("", "食", "た", "べる")

    inline = format_jp_with_inline_furigana("魔法を食べるフリーレン", ruby_font_size=20)
    assert "魔法{\\fs20}(まほう){\\rJP-Sub}" in inline
    assert "食{\\fs20}(た){\\rJP-Sub}べる" in inline
    # Pure katakana name must NOT get redundant furigana parentheses
    assert "フリーレン(" not in inline


def test_render_bilingual_ass_layer_isolation_and_anti_flicker_snap(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.ass.furigana = True
    cfg.ass.furigana_mode = "inline"
    cfg.ass.snap_gap_ms = 150
    cfg.ass.min_duration_ms = 750

    segments = [
        # Ultra-short 300ms exclamation followed by 100ms micro-gap at 1100ms
        SubtitleSegment(id=1, start_ms=200, end_ms=500, ja_raw="待て！", zh="站住！"),
        SubtitleSegment(id=2, start_ms=1050, end_ms=2400, ja_raw="魔法を使うぞ", zh="我要用魔法了"),
    ]

    out_ass, snaps = run_stage5_render_ass(segments, tmp_path / "ep01.zh-ja.ass", cfg)
    assert out_ass.exists()
    assert snaps == 1  # Extended 200->950ms, leaving 100ms gap to 1050ms -> snapped to 1050ms!

    loaded = pysubs2.load(str(out_ass), encoding="utf-8")
    assert "ZH-Main" in loaded.styles
    assert "JP-Sub" in loaded.styles
    zh_events = [e for e in loaded.events if e.style == "ZH-Main"]
    jp_events = [e for e in loaded.events if e.style == "JP-Sub"]
    assert len(zh_events) == 2
    assert len(jp_events) == 2
    assert zh_events[0].layer == 1
    assert jp_events[0].layer == 0
    assert zh_events[0].end == 1050
    assert "魔法{\\fs20}(まほう)" in jp_events[1].text
