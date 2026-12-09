from __future__ import annotations

import copy
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import pykakasi  # type: ignore[import-not-found]
import pysubs2  # type: ignore[import-not-found]

from anisubflow.config import ASSConfig, PipelineConfig
from anisubflow.models import SignSegment, SubtitleSegment, safe_output_path

_KANJI_RE = re.compile(r"[\u4e00-\u9fff々〆ヵヶ]")


@lru_cache(maxsize=1)
def _get_kakasi() -> Any:
    return pykakasi.kakasi()


def contains_kanji(text: str) -> bool:
    return bool(_KANJI_RE.search(text))


def split_okurigana(orig: str, hira: str) -> tuple[str, str, str, str]:
    """Split token into (prefix_kana, kanji_core, core_reading, suffix_kana) so okurigana is not duplicated.

    Example: orig='食べる', hira='たべる' -> ('', '食', 'た', 'べる').
    """
    if not orig or not hira or orig == hira or not contains_kanji(orig):
        return orig, "", "", ""

    prefix_len = 0
    max_p = min(len(orig), len(hira))
    while prefix_len < max_p and orig[prefix_len] == hira[prefix_len] and not contains_kanji(orig[prefix_len]):
        prefix_len += 1

    orig_rem = orig[prefix_len:]
    hira_rem = hira[prefix_len:]

    suffix_len = 0
    max_s = min(len(orig_rem), len(hira_rem))
    while (
        suffix_len < max_s
        and orig_rem[len(orig_rem) - 1 - suffix_len] == hira_rem[len(hira_rem) - 1 - suffix_len]
        and not contains_kanji(orig_rem[len(orig_rem) - 1 - suffix_len])
    ):
        suffix_len += 1

    core_orig = orig_rem[: len(orig_rem) - suffix_len] if suffix_len else orig_rem
    core_hira = hira_rem[: len(hira_rem) - suffix_len] if suffix_len else hira_rem
    suffix = orig_rem[len(orig_rem) - suffix_len :] if suffix_len else ""
    prefix = orig[:prefix_len]

    if not core_orig or not core_hira or not contains_kanji(core_orig):
        return orig, "", "", ""
    return prefix, core_orig, core_hira, suffix


def format_jp_with_inline_furigana(
    text: str,
    ruby_font_size: int = 20,
    reset_style: str = "JP-Sub",
) -> str:
    """Render compact okurigana-aware inline furigana: 食{\\fs20}(た){\\rJP-Sub}べる."""
    if not text.strip() or not contains_kanji(text):
        return text

    tokens = _get_kakasi().convert(text)
    parts: list[str] = []
    for idx, tok in enumerate(tokens):
        orig = str(tok.get("orig", ""))
        hira = str(tok.get("hira", ""))
        # Fix common pykakasi context blindspots in anime dialogue (honorific 様 -> さま, 今日は + clause -> きょう)
        if orig == "様" and hira == "よう" and idx > 0:
            hira = "さま"
        elif orig == "今日" and hira == "こんにち" and idx + 1 < len(tokens):
            hira = "きょう"
        prefix, core, reading, suffix = split_okurigana(orig, hira)
        if core and reading:
            parts.append(f"{prefix}{core}{{\\fs{ruby_font_size}}}({reading}){{\\r{reset_style}}}{suffix}")
        else:
            parts.append(orig)
    return "".join(parts)


def compute_ruby_positioned_events(
    text: str,
    start_ms: int,
    end_ms: int,
    ass_cfg: ASSConfig,
    jp_margin_v: int,
) -> list[pysubs2.SSAEvent]:
    """Generate floating Layer-2 JP-Ruby events above kanji stems for `--furigana-mode ruby`."""
    if not text.strip() or not contains_kanji(text):
        return []

    tokens = _get_kakasi().convert(text)
    clean_text = "".join(str(t.get("orig", "")) for t in tokens)
    char_advance = ass_cfg.font_size_jp * 0.96
    total_width = len(clean_text) * char_advance
    left_x = (ass_cfg.play_res_x - total_width) / 2.0
    ruby_y = ass_cfg.play_res_y - jp_margin_v - ass_cfg.font_size_jp - 2

    events: list[pysubs2.SSAEvent] = []
    cursor_chars = 0
    for tok in tokens:
        orig = str(tok.get("orig", ""))
        hira = str(tok.get("hira", ""))
        prefix, core, reading, _suffix = split_okurigana(orig, hira)
        if core and reading:
            core_start_idx = cursor_chars + len(prefix)
            center_x = round(left_x + (core_start_idx + len(core) / 2.0) * char_advance, 1)
            events.append(
                pysubs2.SSAEvent(
                    start=start_ms,
                    end=end_ms,
                    style="JP-Ruby",
                    layer=2,
                    text=f"{{\\an2\\pos({center_x},{ruby_y})}}{reading}",
                )
            )
        cursor_chars += len(orig)
    return events


def optimize_subtitle_timings(
    segments: list[SubtitleSegment],
    snap_gap_ms: int = 150,
    min_duration_ms: int = 750,
) -> tuple[list[SubtitleSegment], int]:
    """Eliminate micro-gap flicker (<150ms), resolve overlaps, and pad ultra-short exclamations."""
    cloned = [copy.copy(s) for s in segments]
    if not cloned:
        return cloned, 0

    snap_count = 0
    n = len(cloned)
    for i, cur in enumerate(cloned):
        nxt_start = cloned[i + 1].start_ms if i + 1 < n else None

        # 1. Resolve hard overlap with next line
        if nxt_start is not None and cur.end_ms > nxt_start:
            cur.end_ms = max(cur.start_ms + 180, nxt_start)
            snap_count += 1

        # 2. Extend ultra-short exclamations ("えっ！", "待て！") up to min_duration_ms if room exists
        dur = cur.end_ms - cur.start_ms
        if dur < min_duration_ms:
            desired_end = cur.start_ms + min_duration_ms
            if nxt_start is not None:
                desired_end = min(desired_end, max(cur.end_ms, nxt_start - 30))
            cur.end_ms = max(cur.end_ms, desired_end)

        # 3. Snap micro-gap (<snap_gap_ms) to prevent 2-4 frame subtitle blink
        if nxt_start is not None:
            gap = nxt_start - cur.end_ms
            if 0 < gap <= snap_gap_ms:
                cur.end_ms = nxt_start
                snap_count += 1

    return cloned, snap_count


def _build_fansub_styles(subs: pysubs2.SSAFile, ass_cfg: ASSConfig) -> tuple[int, int]:
    """Configure 1080p dual-border fansub styles and return (zh_margin_v, jp_margin_v)."""
    subs.info["PlayResX"] = str(ass_cfg.play_res_x)
    subs.info["PlayResY"] = str(ass_cfg.play_res_y)
    subs.info["WrapStyle"] = "0"
    subs.info["ScaledBorderAndShadow"] = "yes"
    subs.info["YCbCr Matrix"] = "TV.709"

    if ass_cfg.bilingual_order == "jp-top":
        jp_margin_v = 62
        zh_margin_v = 14
    else:
        zh_margin_v = 54
        jp_margin_v = 14

    # Primary fansub Chinese style: crisp white fill + deep navy-charcoal outline + soft drop shadow
    subs.styles["ZH-Main"] = pysubs2.SSAStyle(
        fontname=ass_cfg.font_zh,
        fontsize=ass_cfg.font_size_zh,
        primarycolor=pysubs2.Color(255, 255, 255, 0),
        secondarycolor=pysubs2.Color(255, 215, 120, 0),
        outlinecolor=pysubs2.Color(18, 26, 42, 15),
        backcolor=pysubs2.Color(0, 0, 0, 120),
        bold=True,
        outline=2.6,
        shadow=1.2,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=60,
        marginr=60,
        marginv=zh_margin_v,
    )

    # Secondary Japanese track: warm silver-white for effortless eye separation
    subs.styles["JP-Sub"] = pysubs2.SSAStyle(
        fontname=ass_cfg.font_jp,
        fontsize=ass_cfg.font_size_jp,
        primarycolor=pysubs2.Color(232, 238, 248, 12),
        outlinecolor=pysubs2.Color(16, 22, 34, 25),
        backcolor=pysubs2.Color(0, 0, 0, 130),
        bold=False,
        outline=2.0,
        shadow=0.9,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=60,
        marginr=60,
        marginv=jp_margin_v,
    )

    subs.styles["JP-Ruby"] = pysubs2.SSAStyle(
        fontname=ass_cfg.font_jp,
        fontsize=ass_cfg.font_size_ruby,
        primarycolor=pysubs2.Color(225, 235, 250, 18),
        outlinecolor=pysubs2.Color(16, 22, 34, 25),
        backcolor=pysubs2.Color(0, 0, 0, 140),
        bold=False,
        outline=1.5,
        shadow=0.5,
        alignment=pysubs2.Alignment.BOTTOM_CENTER,
        marginl=20,
        marginr=20,
        marginv=jp_margin_v,
    )

    # Top-screen annotation styles for Signs / Title Cards / Phone SMS (Alignment=8 Top-Center)
    subs.styles["ZH-Sign"] = pysubs2.SSAStyle(
        fontname=ass_cfg.font_zh,
        fontsize=ass_cfg.font_size_sign_zh,
        primarycolor=pysubs2.Color(255, 246, 224, 0),
        outlinecolor=pysubs2.Color(24, 30, 46, 12),
        backcolor=pysubs2.Color(0, 0, 0, 130),
        bold=True,
        outline=2.4,
        shadow=1.1,
        alignment=pysubs2.Alignment.TOP_CENTER,
        marginl=80,
        marginr=80,
        marginv=24,
    )
    subs.styles["JP-Sign"] = pysubs2.SSAStyle(
        fontname=ass_cfg.font_jp,
        fontsize=ass_cfg.font_size_sign_jp,
        primarycolor=pysubs2.Color(226, 236, 250, 18),
        outlinecolor=pysubs2.Color(20, 26, 40, 25),
        backcolor=pysubs2.Color(0, 0, 0, 140),
        bold=False,
        outline=1.8,
        shadow=0.8,
        alignment=pysubs2.Alignment.TOP_CENTER,
        marginl=80,
        marginr=80,
        marginv=24 + ass_cfg.font_size_sign_zh + 8,
    )
    subs.styles.pop("Default", None)
    return zh_margin_v, jp_margin_v


def run_stage5_render_ass(
    segments: list[SubtitleSegment],
    desired_ass_path: Path,
    cfg: PipelineConfig,
    signs: list[SignSegment] | None = None,
) -> tuple[Path, int]:
    """Render bilingual .zh-ja.ass (with optional furigana) safely without touching original media."""
    out_path = safe_output_path(desired_ass_path, overwrite=cfg.overwrite_output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    adjusted, snap_count = optimize_subtitle_timings(
        segments,
        snap_gap_ms=cfg.ass.snap_gap_ms,
        min_duration_ms=cfg.ass.min_duration_ms,
    )

    subs = pysubs2.SSAFile()
    subs.info["Title"] = desired_ass_path.stem
    _, jp_margin_v = _build_fansub_styles(subs, cfg.ass)

    # Layer isolation (ZH on Layer 1, JP on Layer 0, Ruby on Layer 2) prevents libass auto-collision jumps
    for seg in adjusted:
        zh_line = (seg.zh or "").strip()
        jp_line = seg.ja_text

        if zh_line:
            subs.events.append(
                pysubs2.SSAEvent(
                    start=seg.start_ms,
                    end=seg.end_ms,
                    style="ZH-Main",
                    layer=1,
                    text=zh_line,
                )
            )

        if jp_line:
            if cfg.ass.furigana and cfg.ass.furigana_mode == "inline":
                rendered_jp = format_jp_with_inline_furigana(
                    jp_line, ruby_font_size=max(16, round(cfg.ass.font_size_jp * 0.58))
                )
            else:
                rendered_jp = jp_line

            subs.events.append(
                pysubs2.SSAEvent(
                    start=seg.start_ms,
                    end=seg.end_ms,
                    style="JP-Sub",
                    layer=0,
                    text=rendered_jp,
                )
            )

            if cfg.ass.furigana and cfg.ass.furigana_mode == "ruby":
                subs.events.extend(
                    compute_ruby_positioned_events(
                        jp_line, seg.start_ms, seg.end_ms, cfg.ass, jp_margin_v
                    )
                )

    for sign in signs or []:
        zh_s = sign.zh_text.strip()
        jp_s = sign.ja_text.strip()
        if zh_s:
            subs.events.append(
                pysubs2.SSAEvent(
                    start=sign.start_ms,
                    end=sign.end_ms,
                    style="ZH-Sign",
                    layer=3,
                    text=zh_s,
                )
            )
        if jp_s and cfg.signs.bilingual_signs:
            rendered_sign_jp = (
                format_jp_with_inline_furigana(
                    jp_s,
                    ruby_font_size=max(14, round(cfg.ass.font_size_sign_jp * 0.58)),
                    reset_style="JP-Sign",
                )
                if (cfg.ass.furigana and cfg.ass.furigana_mode == "inline")
                else jp_s
            )
            subs.events.append(
                pysubs2.SSAEvent(
                    start=sign.start_ms,
                    end=sign.end_ms,
                    style="JP-Sign",
                    layer=2,
                    text=rendered_sign_jp,
                )
            )

    subs.save(str(out_path), encoding="utf-8")
    return out_path, snap_count
