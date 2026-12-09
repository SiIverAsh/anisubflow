from __future__ import annotations

from pathlib import Path

import pysubs2
import pytest

from anisubflow.config import PipelineConfig
from anisubflow.models import Glossary, SignSegment, SubtitleSegment
from anisubflow.stages.s3b_signs import (
    compute_max_tile_diff,
    compute_max_tile_edge_density,
    is_burned_in_dialogue_duplicate,
    merge_and_filter_watermarks,
    run_stage3b_signs,
)
from anisubflow.stages.s5_render_ass import run_stage5_render_ass


def test_tile_diff_catches_small_corner_caption_and_rejects_blank_sky() -> None:
    np = pytest.importorskip("numpy")
    blank = np.full((180, 320), 28, dtype=np.uint8)
    assert compute_max_tile_edge_density(blank) == 0.0

    # Add a small high-contrast sign box only inside top-left 45x80 corner (<6% of screen)
    with_corner_sign = blank.copy()
    with_corner_sign[10:34, 12:72:3] = 240
    assert compute_max_tile_diff(blank, with_corner_sign) >= 20.0
    assert compute_max_tile_edge_density(with_corner_sign) >= 0.05


def test_watermark_and_burned_in_hardsub_suppression() -> None:
    asr = [SubtitleSegment(id=1, start_ms=3000, end_ms=5000, ja_raw="フリーレン様、もう朝ですよ")]
    # Bottom burned-in subtitle matching spoken dialogue -> suppressed
    assert is_burned_in_dialogue_duplicate(
        "フリーレン様もう朝ですよ", center_y_ratio=0.86, start_ms=3100, end_ms=4900, asr_segments=asr
    )
    # Top title card at same timestamp -> NOT suppressed
    assert not is_burned_in_dialogue_duplicate(
        "第1話「旅立ちの終わり」", center_y_ratio=0.18, start_ms=3100, end_ms=4900, asr_segments=asr
    )

    # Persistent station logo appearing 4 disjoint times across 80% of episode -> suppressed
    raw = [
        SignSegment(id=1, start_ms=1000, end_ms=3000, ja_text="テレビ東京"),
        SignSegment(id=2, start_ms=5000, end_ms=8000, ja_text="第1話「旅立ちの終わり」"),
        SignSegment(id=3, start_ms=20000, end_ms=22000, ja_text="テレビ東京"),
        SignSegment(id=4, start_ms=45000, end_ms=47000, ja_text="テレビ東京"),
        SignSegment(id=5, start_ms=80000, end_ms=82000, ja_text="テレビ東京"),
    ]
    cleaned = merge_and_filter_watermarks(raw, total_duration_ms=100_000)
    assert len(cleaned) == 1
    assert cleaned[0].ja_text == "第1話「旅立ちの終わり」"


def test_end_to_end_keyframe_signs_video_ocr_and_top_ass(tmp_path: Path) -> None:
    av = pytest.importorskip("av")
    pytest.importorskip("rapidocr")
    pil_img = pytest.importorskip("PIL.Image")
    pil_draw = pytest.importorskip("PIL.ImageDraw")
    pil_font = pytest.importorskip("PIL.ImageFont")

    font = None
    for c in (
        "C:/Windows/Fonts/YuGothB.ttc",
        "C:/Windows/Fonts/msgothic.ttc",
        "C:/Windows/Fonts/msyh.ttc",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    ):
        if Path(c).exists():
            font = pil_font.truetype(c, 42)
            break
    if font is None:
        return

    mp4_path = tmp_path / "frieren_signs_test.mp4"
    fps = 12
    total_s = 7
    w, h = 960, 540

    with av.open(str(mp4_path), "w") as out_c:
        v_s = out_c.add_stream("mpeg4", rate=fps)
        v_s.width = w
        v_s.height = h
        v_s.pix_fmt = "yuv420p"
        v_s.bit_rate = 1_800_000

        for idx in range(total_s * fps):
            t = idx / fps
            if t < 1.0:
                img = pil_img.new("RGB", (w, h), (18, 22, 32))
            elif t < 3.0:
                img = pil_img.new("RGB", (w, h), (26, 34, 56))
                d = pil_draw.Draw(img)
                d.text((180, 220), "第1話「旅立ちの終わり」", fill=(255, 255, 255), font=font)
            elif t < 4.25:
                img = pil_img.new("RGB", (w, h), (42, 58, 48))
                d = pil_draw.Draw(img)
                d.text((160, 455), "フリーレン様もう朝ですよ", fill=(255, 255, 255), font=font)
            elif t < 6.25:
                img = pil_img.new("RGB", (w, h), (34, 28, 52))
                d = pil_draw.Draw(img)
                d.text((60, 55), "王都オイサースト", fill=(255, 236, 185), font=font)
                d.rounded_rectangle((220, 180, 860, 275), radius=14, fill=(242, 248, 255))
                d.text((245, 200), "明日、カフェで待ってるね！", fill=(22, 28, 42), font=font)
            else:
                img = pil_img.new("RGB", (w, h), (15, 15, 20))

            vf = av.VideoFrame.from_image(img).reformat(format="yuv420p")
            vf.pts = idx
            for pkt in v_s.encode(vf):
                out_c.mux(pkt)
        for pkt in v_s.encode(None):
            out_c.mux(pkt)

    asr_segs = [
        SubtitleSegment(
            id=1,
            start_ms=3000,
            end_ms=4250,
            ja_raw="フリーレン様、もう朝ですよ",
            zh="芙莉莲大人 已经早上了",
        )
    ]

    cfg = PipelineConfig()
    cfg.signs.enabled = True
    cfg.ass.furigana = True
    cfg.overwrite_output = True

    signs, elapsed_s, _, _ = run_stage3b_signs(
        input_path=mp4_path,
        work_dir=tmp_path / "work",
        asr_segments=asr_segs,
        glossary=Glossary(),
        total_duration_ms=7000,
        cfg=cfg,
        dry_run_translate=True,
    )

    assert elapsed_s > 0
    # Must detect exactly the 2 true sign plateaus and suppress the burned-in bottom subtitle!
    assert len(signs) == 2
    assert "旅立ちの終わり" in signs[0].ja_text
    assert abs(signs[0].start_ms - 1000) <= 180
    assert abs(signs[0].end_ms - 3000) <= 180

    assert "オイサースト" in signs[1].ja_text
    assert "カフェ" in signs[1].ja_text
    assert abs(signs[1].start_ms - 4250) <= 180
    assert abs(signs[1].end_ms - 6250) <= 180

    out_ass, _ = run_stage5_render_ass(asr_segs, tmp_path / "ep01.zh-ja.ass", cfg, signs=signs)
    loaded = pysubs2.load(str(out_ass), encoding="utf-8")
    zh_signs = [e for e in loaded.events if e.style == "ZH-Sign"]
    jp_signs = [e for e in loaded.events if e.style == "JP-Sign"]
    assert len(zh_signs) == 2
    assert len(jp_signs) == 2
    assert zh_signs[0].layer == 3
    assert loaded.styles["ZH-Sign"].alignment == pysubs2.Alignment.TOP_CENTER
    assert "旅立{\\fs16}(たびだ){\\rJP-Sign}" in jp_signs[0].text
