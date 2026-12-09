from __future__ import annotations

from pathlib import Path

from anisubflow.config import resolve_compute_plan
from anisubflow.models import WordTiming
from anisubflow.remote.ssh_worker import parse_ssh_endpoint
from anisubflow.stages.s2_transcribe import (
    clamp_and_regroup_words,
    group_vad_into_macro_chunks,
    is_likely_hallucination,
)
from anisubflow.stages.s3_glossary import parse_anime_filename


def test_parse_anime_filename_strips_release_tags_and_season() -> None:
    raw, kw = parse_anime_filename(
        Path("[SubsPlease] Kusuriya no Hitorigoto S2 - 05 (1080p) [9A1B2C3D].mkv")
    )
    assert "Kusuriya no Hitorigoto" in raw
    assert kw == "Kusuriya no Hitorigoto"


def test_macro_chunks_skip_op_ed_and_pack_islands() -> None:
    sr = 16000
    spans = [
        {"start": 5 * sr, "end": 12 * sr},       # Pre-OP dialogue
        # VAD padding straddles OP boundaries [15s..105s] by 200ms on both ends -> must still be stripped!
        {"start": int(14.85 * sr), "end": int(105.18 * sr)},
        {"start": 110 * sr, "end": 125 * sr},    # Part A line 1
        {"start": 125 * sr + 8000, "end": 140 * sr},  # 0.5s gap -> merged with Part A line 1
    ]
    chunks = group_vad_into_macro_chunks(
        spans,
        silence_merge_s=1.2,
        target_chunk_s=45.0,
        skip_spans_ms=[(15_000, 105_000)],
    )
    assert len(chunks) == 2
    assert chunks[0].start_sample == 5 * sr
    assert chunks[1].start_sample == 110 * sr
    assert chunks[1].end_sample == 140 * sr


def test_clamp_and_regroup_fixes_bgm_lead_in_and_splits_long_line() -> None:
    words = [
        # Stretched first exclamation across 2s of BGM (0ms -> 2000ms)
        WordTiming(word="えっ", start_ms=0, end_ms=2000),
        WordTiming(word="どうしてここにいるの？", start_ms=2050, end_ms=3400),
        # 500ms pause before second sentence
        WordTiming(word="早く逃げないと危ないよ！", start_ms=3950, end_ms=5600),
    ]
    split = clamp_and_regroup_words(
        words,
        fallback_text="",
        seg_start_ms=0,
        seg_end_ms=5600,
        max_chars_ja=20,
        pause_split_ms=340,
    )
    assert len(split) == 2
    # First word start must be clamped near 2000 - 360 = 1640ms rather than 0ms
    assert split[0][0] >= 1500
    assert split[0][2] == "えっどうしてここにいるの？"
    assert split[1][2] == "早く逃げないと危ないよ！"


def test_hallucination_guard_filters_ending_boilerplate_and_loops() -> None:
    assert is_likely_hallucination("ご視聴ありがとうございました", avg_logprob=-0.8, no_speech_prob=0.6)
    assert is_likely_hallucination("あああああああ", avg_logprob=-0.3, no_speech_prob=0.1)
    assert not is_likely_hallucination("ありがとう、助かったよ", avg_logprob=-0.2, no_speech_prob=0.05)


def test_compute_plan_24_core_and_ssh_endpoint_parser() -> None:
    device, ctype, workers, threads = resolve_compute_plan(device_pref="cpu", cpu_count=24)
    assert (device, ctype, workers, threads) == ("cpu", "int8", 2, 8)

    host, port = parse_ssh_endpoint("ssh -CAXY demo.user@gate.example.com -p 2202")
    assert host == "demo.user@gate.example.com"
    assert port == 2202
    assert parse_ssh_endpoint("ssh://worker@10.0.0.5:2222") == ("worker@10.0.0.5", 2222)
