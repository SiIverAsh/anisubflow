from __future__ import annotations

import os
import re
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import httpx

from anisubflow.config import PipelineConfig, resolve_compute_plan
from anisubflow.models import ChapterSpan, ResilientJSONL, SubtitleSegment, WordTiming

SAMPLE_RATE = 16000

# High-frequency Whisper Japanese BGM/ending hallucinations
_HALLUCINATION_PATTERNS = [
    re.compile(r"ご視聴ありがとうございま"),
    re.compile(r"チャンネル登録"),
    re.compile(r"高評価.*お願い"),
    re.compile(r"字幕制作|字幕提供|翻訳[:：]"),
    re.compile(r"subtitles?\s+by|amara\.org", re.IGNORECASE),
    re.compile(r"^(.{1,4})\1{5,}$"),  # >=6x exact short-token loop (e.g. ああああああ / んんんんんん)
]

_CLAUSE_BREAK_CHARS = frozenset("。！？!?、…")
_SENTENCE_END_CHARS = frozenset("。！？!?")


def _subtract_skip_spans(
    s_samp: int,
    e_samp: int,
    skip_spans_ms: list[tuple[int, int]] | None,
) -> list[tuple[int, int]]:
    """Subtract OP/ED intervals [op_s, op_e] from a VAD span even when VAD padding straddles boundaries."""
    if not skip_spans_ms:
        return [(s_samp, e_samp)]

    pieces = [(s_samp, e_samp)]
    for op_s_ms, op_e_ms in skip_spans_ms:
        op_s = round(op_s_ms * SAMPLE_RATE / 1000.0)
        op_e = round(op_e_ms * SAMPLE_RATE / 1000.0)
        next_pieces: list[tuple[int, int]] = []
        for a, b in pieces:
            if b <= op_s or a >= op_e:
                next_pieces.append((a, b))
            else:
                if a < op_s and (op_s - a) >= int(0.25 * SAMPLE_RATE):
                    next_pieces.append((a, op_s))
                if b > op_e and (b - op_e) >= int(0.25 * SAMPLE_RATE):
                    next_pieces.append((op_e, b))
        pieces = next_pieces
    return pieces


@dataclass(slots=True)
class MacroChunk:
    index: int
    start_sample: int
    end_sample: int

    @property
    def offset_ms(self) -> float:
        return self.start_sample * 1000.0 / SAMPLE_RATE


def is_likely_hallucination(
    text: str,
    avg_logprob: float,
    no_speech_prob: float,
    is_song: bool = False,
) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return True
    for pat in _HALLUCINATION_PATTERNS:
        if pat.search(cleaned) and (
            is_song or no_speech_prob > 0.35 or avg_logprob < -0.65 or pat == _HALLUCINATION_PATTERNS[-1]
        ):
            return True
    return bool(no_speech_prob > 0.82 and avg_logprob < -0.95)


def group_vad_into_macro_chunks(
    speech_spans: list[dict[str, int]],
    silence_merge_s: float = 1.2,
    target_chunk_s: float = 45.0,
    max_chunk_s: float = 75.0,
    skip_spans_ms: list[tuple[int, int]] | None = None,
) -> list[MacroChunk]:
    """Pack fine-grained Silero VAD intervals into 30-60s speech islands for multi-worker CPU saturation."""
    if not speech_spans:
        return []

    filtered: list[tuple[int, int]] = []
    for sp in speech_spans:
        s_samp = int(sp["start"])
        e_samp = int(sp["end"])
        if e_samp <= s_samp:
            continue
        filtered.extend(_subtract_skip_spans(s_samp, e_samp, skip_spans_ms))

    if not filtered:
        return []

    merge_gap = int(silence_merge_s * SAMPLE_RATE)
    target_len = int(target_chunk_s * SAMPLE_RATE)
    max_len = int(max_chunk_s * SAMPLE_RATE)
    soft_bridge_gap = int(3.0 * SAMPLE_RATE)

    chunks: list[MacroChunk] = []
    cur_start, cur_end = filtered[0]

    for s_samp, e_samp in filtered[1:]:
        gap = s_samp - cur_end
        proposed_len = e_samp - cur_start
        should_merge = (
            proposed_len <= max_len
            and (gap <= merge_gap or (cur_end - cur_start < target_len and gap <= soft_bridge_gap))
        )
        if should_merge:
            cur_end = max(cur_end, e_samp)
        else:
            chunks.append(MacroChunk(index=len(chunks), start_sample=cur_start, end_sample=cur_end))
            cur_start, cur_end = s_samp, e_samp

    chunks.append(MacroChunk(index=len(chunks), start_sample=cur_start, end_sample=cur_end))
    return chunks


def clamp_and_regroup_words(
    words: list[WordTiming],
    fallback_text: str,
    seg_start_ms: int,
    seg_end_ms: int,
    max_chars_ja: int = 26,
    max_duration_ms: int = 5500,
    pause_split_ms: int = 340,
) -> list[tuple[int, int, str, list[WordTiming]]]:
    """Clamp stretched leading/trailing word boundaries and split overlong segments cleanly."""
    if not words:
        txt = fallback_text.strip()
        if not txt:
            return []
        return [(seg_start_ms, max(seg_start_ms + 300, seg_end_ms), txt, [])]

    cleaned_words: list[WordTiming] = []
    for idx, w in enumerate(words):
        s, e = w.start_ms, w.end_ms
        # Fix Whisper's BGM lead-in stretch where a 1-2 char first word spans >1.2s of prior music
        if idx == 0 and len(w.word.strip()) <= 3 and (e - s) > 1100:
            s = max(seg_start_ms, e - 360)
        # Fix trailing silence tail on final short particle
        if idx == len(words) - 1 and len(w.word.strip()) <= 2 and (e - s) > 900:
            e = s + 420
        cleaned_words.append(WordTiming(word=w.word, start_ms=s, end_ms=max(s + 40, e), probability=w.probability))

    results: list[tuple[int, int, str, list[WordTiming]]] = []
    buf: list[WordTiming] = []

    def flush_buf() -> None:
        if not buf:
            return
        text = "".join(x.word for x in buf).strip()
        if text:
            results.append((buf[0].start_ms, buf[-1].end_ms, text, list(buf)))
        buf.clear()

    for i, w in enumerate(cleaned_words):
        if buf:
            prev = buf[-1]
            gap = w.start_ms - prev.end_ms
            cur_text = "".join(x.word for x in buf).strip()
            cur_dur = prev.end_ms - buf[0].start_ms
            ends_clause = bool(cur_text and cur_text[-1] in _CLAUSE_BREAK_CHARS)
            ends_sentence = bool(cur_text and cur_text[-1] in _SENTENCE_END_CHARS)
            next_token = w.word.strip()

            if (
                (ends_sentence and len(cur_text) >= 3 and next_token not in _CLAUSE_BREAK_CHARS)
                or (gap >= pause_split_ms and len(cur_text) >= 5)
                or len(cur_text) + len(next_token) > max_chars_ja
                or (cur_dur >= max_duration_ms and (gap >= 140 or ends_clause))
                or (ends_clause and len(cur_text) >= 14 and gap >= 120)
            ):
                flush_buf()
        buf.append(w)
    flush_buf()
    return results


def _load_whisper_model_resilient(
    cfg: PipelineConfig,
    device: str,
    compute_type: str,
    threads_per_worker: int,
    effective_workers: int,
):
    from faster_whisper import WhisperModel  # type: ignore[import-not-found]

    # 1. Zero-network fast path if weights already exist in local HuggingFace cache
    try:
        return WhisperModel(
            cfg.asr.model,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads_per_worker,
            num_workers=effective_workers,
            local_files_only=True,
        )
    except Exception:  # noqa: BLE001, S110
        pass

    # 2. Online download: try configured HF_ENDPOINT (hf-mirror.com) first; on 429/timeout fallback to proxy + huggingface.co
    try:
        return WhisperModel(
            cfg.asr.model,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads_per_worker,
            num_workers=effective_workers,
        )
    except Exception:  # noqa: BLE001
        if cfg.glossary.proxy:
            prev_hf = os.environ.get("HF_ENDPOINT")
            prev_https = os.environ.get("HTTPS_PROXY")
            try:
                os.environ["HF_ENDPOINT"] = "https://huggingface.co"
                os.environ["HTTPS_PROXY"] = cfg.glossary.proxy
                return WhisperModel(
                    cfg.asr.model,
                    device=device,
                    compute_type=compute_type,
                    cpu_threads=threads_per_worker,
                    num_workers=effective_workers,
                )
            finally:
                if prev_hf is None:
                    os.environ.pop("HF_ENDPOINT", None)
                else:
                    os.environ["HF_ENDPOINT"] = prev_hf
                if prev_https is None:
                    os.environ.pop("HTTPS_PROXY", None)
                else:
                    os.environ["HTTPS_PROXY"] = prev_https
        time.sleep(5)
        return WhisperModel(
            cfg.asr.model,
            device=device,
            compute_type=compute_type,
            cpu_threads=threads_per_worker,
            num_workers=effective_workers,
        )
def _in_song_chapter(start_ms: int, end_ms: int, chapters: list[ChapterSpan]) -> bool:
    mid = (start_ms + end_ms) // 2
    return any(ch.kind in ("op", "ed") and ch.start_ms <= mid <= ch.end_ms for ch in chapters)


def _transcribe_faster_whisper(
    wav_path: Path,
    cfg: PipelineConfig,
    chapters: list[ChapterSpan],
) -> list[SubtitleSegment]:
    import numpy as np  # type: ignore[import-not-found]
    from faster_whisper.vad import VadOptions, get_speech_timestamps  # type: ignore[import-not-found]

    cfg.apply_env_defaults()
    with wave.open(str(wav_path), "rb") as wf:
        pcm_bytes = wf.readframes(wf.getnframes())
    audio_f32 = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if audio_f32.size == 0:
        return []

    vad_opts = VadOptions(
        threshold=cfg.asr.vad_threshold,
        min_speech_duration_ms=cfg.asr.min_speech_duration_ms,
        min_silence_duration_ms=cfg.asr.min_silence_duration_ms,
        speech_pad_ms=cfg.asr.speech_pad_ms,
    )
    speech_ts = get_speech_timestamps(audio_f32, vad_opts, sampling_rate=SAMPLE_RATE)

    skip_spans = (
        [(ch.start_ms, ch.end_ms) for ch in chapters if ch.kind in ("op", "ed")]
        if cfg.separation.skip_op_ed
        else None
    )
    macro_chunks = group_vad_into_macro_chunks(
        speech_ts,
        silence_merge_s=cfg.asr.macro_chunk_silence_s,
        target_chunk_s=cfg.asr.macro_chunk_target_s,
        skip_spans_ms=skip_spans,
    )
    if not macro_chunks:
        return []

    device, compute_type, workers, threads_per_worker = resolve_compute_plan(
        device_pref=cfg.compute.device,
        cpu_count=cfg.compute.cpu_threads or None,
        compute_type_pref=cfg.compute.compute_type,
    )
    effective_workers = min(workers, len(macro_chunks))

    model = _load_whisper_model_resilient(
        cfg=cfg,
        device=device,
        compute_type=compute_type,
        threads_per_worker=threads_per_worker,
        effective_workers=effective_workers,
    )

    def decode_chunk(mc: MacroChunk) -> list[SubtitleSegment]:
        sub_audio = audio_f32[mc.start_sample : mc.end_sample]
        offset = mc.offset_ms
        segments_iter, _ = model.transcribe(
            sub_audio,
            language=cfg.asr.language,
            beam_size=cfg.asr.beam_size,
            word_timestamps=True,
            vad_filter=False,
            condition_on_previous_text=False,
            compression_ratio_threshold=2.2,
            no_speech_threshold=0.6,
            hallucination_silence_threshold=1.5,
        )
        out: list[SubtitleSegment] = []
        for seg in segments_iter:
            s_ms = round(offset + seg.start * 1000.0)
            e_ms = round(offset + seg.end * 1000.0)
            is_song = _in_song_chapter(s_ms, e_ms, chapters)
            avg_lp = float(getattr(seg, "avg_logprob", 0.0))
            nsp = float(getattr(seg, "no_speech_prob", 0.0))
            if is_likely_hallucination(seg.text, avg_lp, nsp, is_song=is_song):
                continue

            raw_words: list[WordTiming] = []
            for w in getattr(seg, "words", None) or []:
                raw_words.append(
                    WordTiming(
                        word=w.word,
                        start_ms=round(offset + w.start * 1000.0),
                        end_ms=round(offset + w.end * 1000.0),
                        probability=round(float(getattr(w, "probability", 1.0)), 4),
                    )
                )

            split_items = clamp_and_regroup_words(
                raw_words,
                fallback_text=seg.text,
                seg_start_ms=s_ms,
                seg_end_ms=e_ms,
                max_chars_ja=cfg.asr.max_chars_ja,
                max_duration_ms=round(cfg.asr.max_duration_s * 1000),
            )
            for sub_s, sub_e, sub_txt, sub_words in split_items:
                if not is_likely_hallucination(sub_txt, avg_lp, nsp, is_song=is_song):
                    out.append(
                        SubtitleSegment(
                            id=0,
                            start_ms=sub_s,
                            end_ms=sub_e,
                            ja_raw=sub_txt,
                            confidence=round(avg_lp, 4),
                            no_speech_prob=round(nsp, 4),
                            is_song=is_song,
                            words=sub_words,
                        )
                    )
        return out

    if effective_workers <= 1:
        chunk_outputs = [decode_chunk(mc) for mc in macro_chunks]
    else:
        with ThreadPoolExecutor(max_workers=effective_workers) as pool:
            chunk_outputs = list(pool.map(decode_chunk, macro_chunks))

    flat = [seg for group in chunk_outputs for seg in group]
    flat.sort(key=lambda s: (s.start_ms, s.end_ms))
    for idx, seg in enumerate(flat, start=1):
        seg.id = idx
    return flat


def _transcribe_openai_api(
    wav_path: Path,
    cfg: PipelineConfig,
    chapters: list[ChapterSpan],
) -> list[SubtitleSegment]:
    if not cfg.llm.api_key:
        raise RuntimeError("OpenAI-compatible ASR API requires API key in DEEPSEEK_API_KEY / OPENAI_API_KEY")
    url = f"{cfg.llm.base_url.rstrip('/')}/audio/transcriptions"
    headers = {"Authorization": f"Bearer {cfg.llm.api_key}"}
    with wav_path.open("rb") as f, httpx.Client(proxy=cfg.glossary.proxy, timeout=300.0) as client:
        resp = client.post(
            url,
            headers=headers,
            data={
                "model": cfg.asr.model,
                "language": cfg.asr.language,
                "response_format": "verbose_json",
                "timestamp_granularities[]": ["segment", "word"],
            },
            files={"file": (wav_path.name, f, "audio/wav")},
        )
        resp.raise_for_status()
        payload = resp.json()

    segments: list[SubtitleSegment] = []
    for idx, seg in enumerate(payload.get("segments", []), start=1):
        s_ms = round(float(seg.get("start", 0.0)) * 1000)
        e_ms = round(float(seg.get("end", 0.0)) * 1000)
        txt = str(seg.get("text", "")).strip()
        if not txt:
            continue
        segments.append(
            SubtitleSegment(
                id=idx,
                start_ms=s_ms,
                end_ms=e_ms,
                ja_raw=txt,
                confidence=round(float(seg.get("avg_logprob", 0.0)), 4),
                no_speech_prob=round(float(seg.get("no_speech_prob", 0.0)), 4),
                is_song=_in_song_chapter(s_ms, e_ms, chapters),
            )
        )
    return segments


def run_stage2_transcribe(
    vocals_wav: Path,
    work_dir: Path,
    cfg: PipelineConfig,
    chapters: list[ChapterSpan],
) -> tuple[list[SubtitleSegment], float, int]:
    """Run Stage 2 or load existing 02_asr.jsonl checkpoint. Returns (segments, elapsed_s, repaired_lines)."""
    asr_jsonl = work_dir / "02_asr.jsonl"
    if asr_jsonl.exists() and asr_jsonl.stat().st_size > 0:
        rows, repaired = ResilientJSONL.load(asr_jsonl)
        if rows:
            return [SubtitleSegment.from_dict(r) for r in rows], 0.0, repaired

    t0 = time.perf_counter()
    if cfg.asr.backend == "openai-api":
        segments = _transcribe_openai_api(vocals_wav, cfg, chapters)
    else:
        segments = _transcribe_faster_whisper(vocals_wav, cfg, chapters)
    elapsed_s = time.perf_counter() - t0

    ResilientJSONL.write_all(asr_jsonl, [s.to_dict() for s in segments])
    return segments, elapsed_s, 0
