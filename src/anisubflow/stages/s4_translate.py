from __future__ import annotations

import json
import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from anisubflow.config import PipelineConfig
from anisubflow.models import Glossary, ResilientJSONL, SubtitleSegment

_JSON_BLOCK_RE = re.compile(r"\{.*\}", re.DOTALL)


@dataclass(slots=True)
class TranslationStats:
    total_batches: int = 0
    completed_batches: int = 0
    repaired_jsonl_lines: int = 0
    glossary_hits: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0
    elapsed_s: float = 0.0


def format_glossary_prompt(glossary: Glossary) -> str:
    if not glossary.characters and not glossary.terms:
        return "（暂无预设词表，请根据上下文保持角色名与人称前后一致）"

    lines: list[str] = []
    if glossary.series_title_zh or glossary.series_title_ja:
        lines.append(f"作品：{glossary.series_title_ja} / {glossary.series_title_zh}")
    if glossary.characters:
        lines.append("【角色译名与口吻表（含平假名读音，用于识别并修正 ASR 同音错字）】")
        for c in glossary.characters:
            variants = f" | 可能ASR误听:{','.join(c.asr_variants)}" if c.asr_variants else ""
            gender = f" [{c.gender}]" if c.gender else ""
            note = f" — {c.style_note}" if c.style_note else ""
            lines.append(f"- {c.ja_name}（读音:{c.ja_kana}）→ {c.zh_name}{gender}{variants}{note}")
    if glossary.terms:
        lines.append("【专有名词表】")
        for t in glossary.terms:
            lines.append(f"- {t.ja}（{t.kana}）→ {t.zh}")
    return "\n".join(lines)


def count_glossary_hits(segments: list[SubtitleSegment], glossary: Glossary) -> int:
    if not glossary.characters and not glossary.terms:
        return 0
    needles = [c.zh_name for c in glossary.characters if c.zh_name] + [t.zh for t in glossary.terms if t.zh]
    if not needles:
        return 0
    hits = 0
    for seg in segments:
        hits += sum(1 for n in needles if n in seg.zh)
    return hits


def _parse_llm_json_items(raw_content: str) -> list[dict[str, Any]]:
    text = raw_content.strip()
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK_RE.search(text)
        if not m:
            raise ValueError("LLM response did not contain a JSON object")
        obj = json.loads(m.group(0))

    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("items", "translations", "lines", "data"):
            if isinstance(obj.get(key), list):
                return obj[key]
    raise ValueError("LLM JSON did not contain an `items` array")


def validate_batch_alignment(
    expected_batch: list[SubtitleSegment],
    returned_items: list[dict[str, Any]],
) -> dict[int, tuple[str, str]] | None:
    """Enforce 100% 1-to-1 ID alignment and non-empty Chinese subtitle; return None on mismatch."""
    expected_ids = {s.id for s in expected_batch}
    if len(returned_items) != len(expected_batch):
        return None

    mapped: dict[int, tuple[str, str]] = {}
    for item in returned_items:
        try:
            seg_id = int(item["id"])
        except (KeyError, TypeError, ValueError):
            return None
        if seg_id not in expected_ids or seg_id in mapped:
            return None
        zh = str(item.get("zh", "")).strip()
        if not zh:
            return None
        ja_fixed = str(item.get("ja_fixed", "")).strip()
        mapped[seg_id] = (ja_fixed, zh)

    return mapped if len(mapped) == len(expected_ids) else None


def _build_window_messages(
    glossary_block: str,
    prev_context: list[SubtitleSegment],
    current_batch: list[SubtitleSegment],
    next_preview: list[SubtitleSegment],
) -> list[dict[str, str]]:
    system_prompt = (
        "你是顶尖日本动画双语字幕组精翻与校对。请完成两步处理并返回严格 JSON：\n"
        "1. 同音错字与专名校对（ja_fixed）：对照角色与术语表的假名读音及上下文语境，将 ASR 误听的同音人名、招式专名和明显同音错字修正为正确日文写法（例如「板取雄二→虎杖悠仁」「釘崎のバラ→釘崎野薔薇」「補給呪霊→特級呪霊」「襲わた→教わった」），保留原句正常口语助词。\n"
        "2. 字幕化中文精翻（zh）：严格采用词表中的中文角色定译，结合前后文补全日语省略的主语和人称性别，消除生硬翻译腔；"
        "单句控制在 18 个汉字以内，句末不加句号和逗号（保留问号、感叹号、省略号）。\n"
        "硬性铁律：返回 JSON 格式必须为 "
        '{"items": [{"id": 整数ID, "ja_fixed": "校对后日文", "zh": "精炼中文字幕"}]}，'
        "严禁合并相邻行、严禁遗漏任何 id，返回条数必须与待译列表完全一致！"
    )

    has_speakers = any(bool(s.speaker) for s in current_batch)
    spk_note = (
        "（输入项含声纹聚类标签 `spk`，相同 `spk` 代表同一角色发声、切换 `spk` 代表换人接话，请据此推断省略的主语和对话人称，切勿将 `S1/S2` 写进译文）"
        if has_speakers
        else ""
    )
    prev_str = (
        "\n".join(
            f"[{s.id}]{f'({s.speaker})' if s.speaker else ''} JA: {s.ja_text} | ZH: {s.zh}"
            for s in prev_context
            if s.zh
        )
        or "（本集开头，无前文）"
    )
    next_str = (
        "\n".join(
            f"[{s.id}]{f'({s.speaker})' if s.speaker else ''} JA: {s.ja_raw}"
            for s in next_preview
        )
        or "（本集结尾，无后文）"
    )
    target_payload = json.dumps(
        [
            ({"id": s.id, "spk": s.speaker, "ja": s.ja_raw} if s.speaker else {"id": s.id, "ja": s.ja_raw})
            for s in current_batch
        ],
        ensure_ascii=False,
    )

    user_prompt = (
        f"{glossary_block}\n\n"
        f"【前文已译参考（只读，切勿重复输出）】\n{prev_str}\n\n"
        f"【当前待译批次（共 {len(current_batch)} 条，必须逐条按原 id 返回）{spk_note}】\n{target_payload}\n\n"
        f"【后文原文预览（只读，辅助判断倒装与未完句）】\n{next_str}"
    )
    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


class OpenAICompatibleTranslator:
    """Default LLM client supporting DeepSeek V3, OpenAI, and local SakuraLLM/vLLM endpoints."""

    def __init__(self, cfg: PipelineConfig) -> None:
        self.cfg = cfg
        self.url = f"{cfg.llm.base_url.rstrip('/')}/chat/completions"
        self._client = httpx.Client(timeout=cfg.llm.timeout_s)

    def close(self) -> None:
        self._client.close()

    def translate_messages(self, messages: list[dict[str, str]]) -> tuple[list[dict[str, Any]], int, int]:
        headers = {
            "Authorization": f"Bearer {self.cfg.llm.api_key}",
            "Content-Type": "application/json",
        }
        payload: dict[str, Any] = {
            "model": self.cfg.llm.model,
            "temperature": self.cfg.llm.temperature,
            "response_format": {"type": "json_object"},
            "messages": messages,
        }
        resp = self._client.post(self.url, headers=headers, json=payload)
        resp.raise_for_status()
        data = resp.json()
        content = data["choices"][0]["message"]["content"]
        usage = data.get("usage") or {}
        p_tok = int(usage.get("prompt_tokens", 0))
        c_tok = int(usage.get("completion_tokens", 0))
        return _parse_llm_json_items(content), p_tok, c_tok


def _translate_batch_with_fallback(
    glossary_block: str,
    prev_context: list[SubtitleSegment],
    batch: list[SubtitleSegment],
    next_preview: list[SubtitleSegment],
    call_fn: Callable[[list[dict[str, str]]], tuple[list[dict[str, Any]], int, int]],
) -> tuple[dict[int, tuple[str, str]], int, int]:
    """Attempt full batch (15); on ID alignment failure, recursively split into sub-batches of 5 -> 1."""
    p_total = 0
    c_total = 0

    for attempt in range(2):
        try:
            msgs = _build_window_messages(glossary_block, prev_context, batch, next_preview)
            items, p_tok, c_tok = call_fn(msgs)
            p_total += p_tok
            c_total += c_tok
            aligned = validate_batch_alignment(batch, items)
            if aligned is not None:
                return aligned, p_total, c_total
        except Exception:
            if len(batch) == 1 and attempt == 1:
                raise

    if len(batch) == 1:
        # Last-resort guard if model repeatedly returned malformed schema on single line
        only = batch[0]
        raise RuntimeError(f"Failed to obtain valid aligned translation for segment id={only.id}")

    sub_size = 5 if len(batch) > 5 else 1
    merged: dict[int, tuple[str, str]] = {}
    rolling_prev = list(prev_context)

    for offset in range(0, len(batch), sub_size):
        sub_batch = batch[offset : offset + sub_size]
        sub_next = batch[offset + sub_size : offset + sub_size + 3] or next_preview[:3]
        sub_aligned, sp, sc = _translate_batch_with_fallback(
            glossary_block, rolling_prev[-5:], sub_batch, sub_next, call_fn
        )
        p_total += sp
        c_total += sc
        merged.update(sub_aligned)
        for seg in sub_batch:
            ja_f, zh_t = sub_aligned[seg.id]
            copy_seg = SubtitleSegment(
                id=seg.id,
                start_ms=seg.start_ms,
                end_ms=seg.end_ms,
                ja_raw=seg.ja_raw,
                ja_fixed=ja_f or seg.ja_raw,
                zh=zh_t,
            )
            rolling_prev.append(copy_seg)

    return merged, p_total, c_total


def run_stage4_translate(
    segments: list[SubtitleSegment],
    glossary: Glossary,
    work_dir: Path,
    cfg: PipelineConfig,
    llm_caller: Callable[[list[dict[str, str]]], tuple[list[dict[str, Any]], int, int]] | None = None,
    on_batch_done: Callable[[TranslationStats, int], None] | None = None,
    dry_run: bool = False,
) -> tuple[list[SubtitleSegment], TranslationStats]:
    """Run sliding-window translation with per-batch incremental JSONL checkpointing & tail-corruption healing."""
    out_jsonl = work_dir / "04_translated.jsonl"
    existing_rows, repaired = ResilientJSONL.load(out_jsonl)
    done_by_id: dict[int, dict[str, Any]] = {}
    for row in existing_rows:
        if "id" in row and str(row.get("zh", "")).strip():
            done_by_id[int(row["id"])] = row

    for seg in segments:
        saved = done_by_id.get(seg.id)
        if saved:
            seg.ja_fixed = str(saved.get("ja_fixed", "")) or seg.ja_raw
            seg.zh = str(saved.get("zh", ""))

    batch_size = max(1, cfg.llm.batch_size)
    total_batches = math.ceil(len(segments) / batch_size) if segments else 0
    stats = TranslationStats(total_batches=total_batches, repaired_jsonl_lines=repaired)

    if not segments:
        return segments, stats

    if dry_run:
        newly_mocked: list[dict[str, Any]] = []
        for seg in segments:
            if not seg.zh:
                seg.ja_fixed = seg.ja_raw
                seg.zh = f"[待译] {seg.ja_raw}"
                newly_mocked.append(seg.to_dict())
        if newly_mocked:
            ResilientJSONL.append_batch(out_jsonl, newly_mocked)
        stats.completed_batches = total_batches
        return segments, stats

    missing_any = any(not s.zh for s in segments)
    if not missing_any:
        stats.completed_batches = total_batches
        stats.glossary_hits = count_glossary_hits(segments, glossary)
        return segments, stats

    owned_client: OpenAICompatibleTranslator | None = None
    if llm_caller is None:
        if not cfg.llm.api_key:
            raise RuntimeError(
                "Missing LLM API key. Set `DEEPSEEK_API_KEY` (or `OPENAI_API_KEY`), "
                "or pass `--dry-run-translate` to test timing & furigana ASS rendering without LLM calls."
            )
        owned_client = OpenAICompatibleTranslator(cfg)
        call_fn = owned_client.translate_messages
    else:
        call_fn = llm_caller

    glossary_block = format_glossary_prompt(glossary)
    t0 = time.perf_counter()

    try:
        for b_idx in range(total_batches):
            start_i = b_idx * batch_size
            end_i = min(len(segments), start_i + batch_size)
            batch = segments[start_i:end_i]

            if all(s.zh for s in batch):
                stats.completed_batches += 1
                continue

            prev_ctx = segments[max(0, start_i - cfg.llm.context_prev) : start_i]
            next_prv = segments[end_i : min(len(segments), end_i + cfg.llm.context_next)]

            # Only request the untranslated subset inside a partially-completed batch
            pending = [s for s in batch if not s.zh]
            aligned, p_tok, c_tok = _translate_batch_with_fallback(
                glossary_block, prev_ctx, pending, next_prv, call_fn
            )

            records_to_flush: list[dict[str, Any]] = []
            for seg in pending:
                ja_f, zh_t = aligned[seg.id]
                seg.ja_fixed = ja_f or seg.ja_raw
                seg.zh = zh_t
                records_to_flush.append(seg.to_dict())

            # Immediate batch-level flush + fsync so sudden Ctrl-C or network drop loses 0 completed batches
            ResilientJSONL.append_batch(out_jsonl, records_to_flush)

            stats.completed_batches += 1
            stats.prompt_tokens += p_tok
            stats.completion_tokens += c_tok
            stats.estimated_cost_rmb = round(
                (stats.prompt_tokens / 1_000_000.0) * cfg.llm.input_price_per_m_rmb
                + (stats.completion_tokens / 1_000_000.0) * cfg.llm.output_price_per_m_rmb,
                4,
            )
            stats.elapsed_s = time.perf_counter() - t0
            if on_batch_done is not None:
                done_lines = sum(1 for s in segments if s.zh)
                on_batch_done(stats, done_lines)
    finally:
        if owned_client is not None:
            owned_client.close()

    stats.elapsed_s = time.perf_counter() - t0
    stats.glossary_hits = count_glossary_hits(segments, glossary)
    return segments, stats
