from __future__ import annotations

import html
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pysubs2

from anisubflow.models import ResilientJSONL

_VTT_TIME_RE = re.compile(
    r"(?P<s>(?:\d+:)?\d{2}:\d{2}[\.,]\d{3})\s*-->\s*(?P<e>(?:\d+:)?\d{2}:\d{2}[\.,]\d{3})"
)
_TAG_RE = re.compile(r"<[^>]+>|\{\\[^}]*\}")
_NON_SPEECH_CUE_RE = re.compile(
    r"^(?:[\(\[（【].*[\)\]）】]|[♪♫♬〜～\s]+)$"
)


@dataclass(slots=True)
class TimedUtterance:
    start_ms: int
    end_ms: int
    text: str
    zh_text: str = ""


@dataclass(slots=True)
class BenchmarkReport:
    sample_name: str
    ref_lines: int
    pred_lines: int
    recall_pct: float
    precision_pct: float
    hallucination_rate_pct: float
    median_start_err_ms: float
    p90_start_err_ms: float
    median_end_err_ms: float
    p90_end_err_ms: float
    zh_non_empty_pct: float
    zh_concise_le20_pct: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _parse_ts_ms(ts: str) -> int:
    norm = ts.strip().replace(",", ".")
    parts = norm.split(":")
    if len(parts) == 3:
        h, m, s = int(parts[0]), int(parts[1]), float(parts[2])
    else:
        h, m, s = 0, int(parts[0]), float(parts[1])
    return round((h * 3600 + m * 60 + s) * 1000.0)


def _clean_caption_text(raw: str) -> str:
    txt = html.unescape(_TAG_RE.sub("", raw))
    txt = txt.replace("\\N", " ").replace("\\n", " ").strip()
    txt = re.sub(r"\s+", " ", txt)
    return txt


def _is_spoken_dialogue(text: str) -> bool:
    if not text or _NON_SPEECH_CUE_RE.match(text):
        return False
    stripped = text.strip("♪♫♬ ")
    return bool(stripped)


def _load_vtt_clean(path: Path) -> list[TimedUtterance]:
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    items: list[TimedUtterance] = []
    i = 0
    while i < len(lines):
        m = _VTT_TIME_RE.search(lines[i])
        if not m:
            i += 1
            continue
        s_ms = _parse_ts_ms(m.group("s"))
        e_ms = _parse_ts_ms(m.group("e"))
        i += 1
        buf: list[str] = []
        while i < len(lines) and lines[i].strip():
            buf.append(lines[i].strip())
            i += 1
        txt = _clean_caption_text(" ".join(buf))
        if e_ms > s_ms + 60 and _is_spoken_dialogue(txt):
            # Deduplicate YouTube rolling 2-line captions
            if items and items[-1].text == txt and abs(s_ms - items[-1].end_ms) <= 100:
                items[-1].end_ms = max(items[-1].end_ms, e_ms)
            else:
                items.append(TimedUtterance(start_ms=s_ms, end_ms=e_ms, text=txt))
        i += 1
    return items


def load_utterances(path: Path) -> list[TimedUtterance]:
    """Load utterances from .jsonl, .vtt, .srt, or bilingual .ass (deduplicating ZH/JP layers)."""
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows, _ = ResilientJSONL.load(path)
        return [
            TimedUtterance(
                start_ms=int(r["start_ms"]),
                end_ms=int(r["end_ms"]),
                text=str(r.get("ja_fixed") or r.get("ja_raw") or ""),
                zh_text=str(r.get("zh") or ""),
            )
            for r in rows
            if int(r.get("end_ms", 0)) > int(r.get("start_ms", 0))
        ]

    if suffix == ".vtt":
        return _load_vtt_clean(path)

    subs = pysubs2.load(str(path), encoding="utf-8")
    styles_present = {e.style for e in subs.events if not e.is_comment}
    if "ZH-Main" in styles_present or "JP-Sub" in styles_present:
        by_span: dict[tuple[int, int], TimedUtterance] = {}
        for ev in subs.events:
            if ev.is_comment or ev.style in ("JP-Ruby", "ZH-Sign", "JP-Sign"):
                continue
            key = (ev.start, ev.end)
            cleaned = _clean_caption_text(ev.text)
            cur = by_span.get(key)
            if cur is None:
                cur = TimedUtterance(start_ms=ev.start, end_ms=ev.end, text="")
                by_span[key] = cur
            if ev.style == "ZH-Main":
                cur.zh_text = cleaned
            else:
                cur.text = cleaned
        out = sorted(by_span.values(), key=lambda u: (u.start_ms, u.end_ms))
        return [u for u in out if u.text or u.zh_text]

    utterances: list[TimedUtterance] = []
    for ev in subs.events:
        if ev.is_comment:
            continue
        cleaned = _clean_caption_text(ev.text)
        if ev.end > ev.start and _is_spoken_dialogue(cleaned):
            utterances.append(TimedUtterance(start_ms=ev.start, end_ms=ev.end, text=cleaned))
    utterances.sort(key=lambda u: (u.start_ms, u.end_ms))
    return utterances


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, round((len(sorted_vals) - 1) * q)))
    return float(sorted_vals[idx])


def evaluate_subtitles(
    pred_path: Path,
    ref_path: Path,
    sample_name: str = "",
    collar_ms: int = 400,
) -> BenchmarkReport:
    """Evaluate predicted subtitles against human ground-truth reference."""
    preds = load_utterances(pred_path)
    refs = load_utterances(ref_path)
    name = sample_name or pred_path.stem

    if not refs:
        raise ValueError(f"Reference file contains 0 spoken utterances: {ref_path}")

    covered_refs = 0
    start_errors: list[float] = []
    end_errors: list[float] = []

    for r in refs:
        r_dur = max(1, r.end_ms - r.start_ms)
        min_ov = min(140, max(40, round(0.25 * r_dur)))
        overlapping = [
            p
            for p in preds
            if (min(p.end_ms, r.end_ms) - max(p.start_ms, r.start_ms)) >= min_ov
        ]
        if not overlapping:
            overlapping = [
                p
                for p in preds
                if r_dur < 500
                and p.end_ms > r.start_ms - 150
                and p.start_ms < r.end_ms + 150
            ]
        if overlapping:
            covered_refs += 1
            start_errors.append(float(abs(overlapping[0].start_ms - r.start_ms)))
            end_errors.append(float(abs(overlapping[-1].end_ms - r.end_ms)))

    valid_preds = 0
    for p in preds:
        p_dur = max(1, p.end_ms - p.start_ms)
        min_p_ov = min(120, max(40, round(0.2 * p_dur)))
        has_ref = any(
            (min(p.end_ms, r.end_ms) - max(p.start_ms, r.start_ms)) >= min_p_ov
            or (p_dur < 500 and p.end_ms > r.start_ms - collar_ms and p.start_ms < r.end_ms + collar_ms)
            for r in refs
        )
        if has_ref:
            valid_preds += 1

    recall = round(covered_refs * 100.0 / len(refs), 2)
    precision = round(valid_preds * 100.0 / len(preds), 2) if preds else 0.0
    halluc_rate = round(max(0.0, 100.0 - precision), 2) if preds else 0.0

    start_errors.sort()
    end_errors.sort()
    med_s = round(float(statistics.median(start_errors)), 1) if start_errors else 0.0
    p90_s = round(_percentile(start_errors, 0.90), 1)
    med_e = round(float(statistics.median(end_errors)), 1) if end_errors else 0.0
    p90_e = round(_percentile(end_errors, 0.90), 1)

    zh_present = [p for p in preds if p.zh_text.strip()]
    zh_non_empty = round(len(zh_present) * 100.0 / len(preds), 2) if preds else 0.0
    zh_concise = (
        round(sum(1 for p in zh_present if len(p.zh_text.strip()) <= 20) * 100.0 / len(zh_present), 2)
        if zh_present
        else 0.0
    )

    return BenchmarkReport(
        sample_name=name,
        ref_lines=len(refs),
        pred_lines=len(preds),
        recall_pct=recall,
        precision_pct=precision,
        hallucination_rate_pct=halluc_rate,
        median_start_err_ms=med_s,
        p90_start_err_ms=p90_s,
        median_end_err_ms=med_e,
        p90_end_err_ms=p90_e,
        zh_non_empty_pct=zh_non_empty,
        zh_concise_le20_pct=zh_concise,
    )
