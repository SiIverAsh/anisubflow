#!/usr/bin/env python3
"""M1.5 Ground-Truth AB Benchmark: Naive Whisper+LLM vs anisub-flow full pipeline."""

from __future__ import annotations

import asyncio
import json
import math
import os
import struct
import subprocess
import time
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import edge_tts  # type: ignore[import-not-found]
import httpx
from faster_whisper import WhisperModel  # type: ignore[import-not-found]

from anisubflow.config import PipelineConfig
from anisubflow.eval import evaluate_subtitles
from anisubflow.models import SubtitleSegment
from anisubflow.pipeline import run_pipeline
from anisubflow.stages.s5_render_ass import run_stage5_render_ass

SR = 16000


@dataclass(slots=True)
class ScriptLine:
    voice: str
    rate: str
    gap_before_ms: int
    ja: str
    expected_terms: list[str]


FRIEREN_INTRO: list[ScriptLine] = [
    ScriptLine("ja-JP-NanamiNeural", "+8%", 600, "フリーレン様、もう朝ですよ。早く起きてください。", ["芙莉莲"]),
    ScriptLine("ja-JP-NanamiNeural", "-8%", 450, "うーん、あと五分だけ寝かせてよ、フェルン。", ["菲伦"]),
    ScriptLine("ja-JP-KeitaNeural", "+10%", 380, "おい二人とも、ヒンメルの銅像の前で待ち合わせだろ！", ["辛美尔"]),
    ScriptLine("ja-JP-NanamiNeural", "+5%", 110, "シュタルク様、朝から声が大きすぎます。", ["修塔尔克"]),
]

FRIEREN_PART_A: list[ScriptLine] = [
    ScriptLine("ja-JP-NanamiNeural", "-5%", 700, "昔、ハイターとアイゼンも同じことを言ってたな。", ["海塔", "艾森"]),
    ScriptLine("ja-JP-NanamiNeural", "+12%", 300, "えっ！", []),
    ScriptLine("ja-JP-KeitaNeural", "+10%", 95, "本当かよ、あの二人も寝坊してたのか？", []),
    ScriptLine("ja-JP-NanamiNeural", "-4%", 420, "うん、でも魔王を倒す旅は楽しかったよ。", []),
    ScriptLine("ja-JP-NanamiNeural", "+6%", 360, "今日はゼーリエ様に教わった魔法の訓練をしましょう。", ["赛丽艾"]),
    ScriptLine("ja-JP-KeitaNeural", "+12%", 280, "待て！俺はまだ朝飯を食べてないぞ！", []),
    ScriptLine("ja-JP-NanamiNeural", "+5%", 120, "自業自得です。昨日の夜更かしのせいでしょう。", []),
    ScriptLine("ja-JP-NanamiNeural", "-5%", 450, "じゃあ、パン屋に寄ってから北側諸国へ向かおうか。", []),
]

JJK_BATTLE: list[ScriptLine] = [
    ScriptLine("ja-JP-KeitaNeural", "+15%", 700, "虎杖悠仁、伏黒恵、特級呪霊が来るぞ！下がれ！", ["虎杖悠仁", "伏黑惠"]),
    ScriptLine("ja-JP-NanamiNeural", "+14%", 260, "釘崎野薔薇もこっちよ！油断しないで！", ["钉崎野蔷薇"]),
    ScriptLine("ja-JP-KeitaNeural", "+18%", 120, "くそっ、速すぎる！これが両面宿儺の指の力か！", ["宿傩"]),
    ScriptLine("ja-JP-KeitaNeural", "+5%", 420, "大丈夫、僕最強だから。五条悟に任せておけ。", ["五条悟"]),
    ScriptLine("ja-JP-KeitaNeural", "+16%", 320, "領域展開、無量空処！", ["领域展开", "无量空处"]),
    ScriptLine("ja-JP-NanamiNeural", "+12%", 450, "すごい、一瞬で呪霊の動きが完全に止まったわ！", []),
    ScriptLine("ja-JP-KeitaNeural", "+10%", 350, "今のうちに祓うぞ、全力で行け！", []),
]


def _fetch_real_op_pcm16k(
    slug: str,
    duration_s: int,
    work_dir: Path,
    with_vocals: bool = True,
) -> tuple[bytes, str]:
    """Download real anime OP audio from AnimeThemes API; fallback to dense polyphonic synth if CDN blocked."""
    target_samples = duration_s * SR
    if with_vocals:
        try:
            url = f"https://api.animethemes.moe/anime/{slug}?include=animethemes.animethemeentries.videos"
            with httpx.Client(timeout=15.0, follow_redirects=True) as client:
                r = client.get(url, headers={"User-Agent": "anisubflow-m15-bench/0.1"})
                r.raise_for_status()
                anime = r.json()["anime"]
                video_link = ""
                for th in anime.get("animethemes", []):
                    if str(th.get("type", "")).upper() == "OP" or not video_link:
                        for ent in th.get("animethemeentries", []):
                            for v in ent.get("videos", []):
                                if v.get("link"):
                                    video_link = str(v["link"])
                                    break
                            if video_link:
                                break
                if video_link:
                    webm_path = work_dir / f"{slug}_op.webm"
                    wav_path = work_dir / f"{slug}_op16k.wav"
                    with client.stream("GET", video_link, timeout=30.0) as resp:
                        resp.raise_for_status()
                        with webm_path.open("wb") as f:
                            for chunk in resp.iter_bytes(chunk_size=65536):
                                f.write(chunk)
                                if webm_path.stat().st_size >= 6_500_000:
                                    break
                    subprocess.run(
                        [
                            "ffmpeg", "-nostdin", "-y", "-i", str(webm_path),
                            "-t", str(duration_s), "-vn", "-ac", "1", "-ar", str(SR),
                            "-c:a", "pcm_s16le", str(wav_path),
                        ],
                        check=True,
                        capture_output=True,
                    )
                    with wave.open(str(wav_path), "rb") as wf:
                        raw = wf.readframes(wf.getnframes())
                    if len(raw) >= SR * 10 * 2:
                        needed = target_samples * 2
                        if len(raw) < needed:
                            raw = (raw * ((needed // len(raw)) + 1))[:needed]
                        else:
                            raw = raw[:needed]
                        return raw, f"animethemes:{video_link}"
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] AnimeThemes fetch fallback ({slug}): {exc}")

    # Deterministic vocal-lyric + energetic chord synthesis fallback when CDN blocks datacenter IPs
    vocal_loop = b""
    if with_vocals:
        lyric_line = ScriptLine(
            "ja-JP-NanamiNeural",
            "-10%",
            0,
            "果てない旅路の向こうへ、千年の記憶を抱きしめて、消えない光を追いかけよう。ラララ、風に乗せて歌おう。",
            [],
        )
        vocal_bytes = _tts_to_pcm16k(lyric_line, work_dir, 999)
        vocal_loop = (vocal_bytes * ((target_samples * 2 // max(2, len(vocal_bytes))) + 2))[
            : target_samples * 2
        ]

    samples = bytearray(target_samples * 2)
    for i in range(target_samples):
        t = i / SR
        v_s16 = struct.unpack_from("<h", vocal_loop, i * 2)[0] if vocal_loop else 0
        beat_env = 1.0 + 0.35 * abs(math.sin(2 * math.pi * 2.4 * t))
        chord = (
            0.22 * math.sin(2 * math.pi * 220 * t)
            + 0.18 * math.sin(2 * math.pi * 329.6 * t)
            + 0.15 * math.sin(2 * math.pi * 440 * (1.0 + 0.02 * math.sin(6 * t)) * t)
        ) * 14000 * beat_env
        mixed = max(-32767, min(32767, int(v_s16 * 0.75 + chord)))
        struct.pack_into("<h", samples, i * 2, mixed)
    return bytes(samples), ("vocal_op_chord_mix" if with_vocals else "instrumental_battle_bgm")


def _tts_to_pcm16k(line: ScriptLine, tmp_dir: Path, idx: int) -> bytes:
    mp3 = tmp_dir / f"tts_{idx}.mp3"
    wav = tmp_dir / f"tts_{idx}.wav"
    try:
        comm = edge_tts.Communicate(line.ja, voice=line.voice, rate=line.rate)
        asyncio.run(comm.save(str(mp3)))
    except Exception:  # noqa: BLE001
        from gtts import gTTS  # type: ignore[import-not-found]

        gTTS(text=line.ja, lang="ja").save(str(mp3))
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y", "-i", str(mp3),
            "-af", "silenceremove=start_periods=1:start_threshold=-45dB:stop_periods=-1:stop_threshold=-45dB",
            "-ac", "1", "-ar", str(SR), "-c:a", "pcm_s16le", str(wav),
        ],
        check=True,
        capture_output=True,
    )
    with wave.open(str(wav), "rb") as wf:
        return wf.readframes(wf.getnframes())


def _mix_bgm_under_pcm(voice_pcm: bytes, bgm_pcm: bytes, bgm_gain: float = 0.28) -> bytes:
    n = len(voice_pcm) // 2
    if not bgm_pcm:
        return voice_pcm
    bgm_loop = (bgm_pcm * ((len(voice_pcm) // len(bgm_pcm)) + 2))[: len(voice_pcm)]
    out = bytearray(len(voice_pcm))
    for i in range(n):
        v = struct.unpack_from("<h", voice_pcm, i * 2)[0]
        b = struct.unpack_from("<h", bgm_loop, i * 2)[0]
        mixed = max(-32767, min(32767, int(v + b * bgm_gain)))
        struct.pack_into("<h", out, i * 2, mixed)
    return bytes(out)


def _fmt_vtt_ts(ms: int) -> str:
    h = ms // 3_600_000
    rem = ms % 3_600_000
    m = rem // 60_000
    s = (rem % 60_000) / 1000.0
    return f"{h:02d}:{m:02d}:{s:06.3f}"


def _mux_mkv_with_chapters(
    pcm_bytes: bytes,
    out_mkv: Path,
    chapters: list[tuple[str, int, int]],
) -> None:
    wav_tmp = out_mkv.with_suffix(".tmp.wav")
    meta_tmp = out_mkv.with_suffix(".ffmeta")
    with wave.open(str(wav_tmp), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm_bytes)

    meta_lines = [";FFMETADATA1"]
    for title, s_ms, e_ms in chapters:
        meta_lines.extend(
            [
                "[CHAPTER]",
                "TIMEBASE=1/1000",
                f"START={s_ms}",
                f"END={e_ms}",
                f"title={title}",
            ]
        )
    meta_tmp.write_text("\n".join(meta_lines) + "\n", encoding="utf-8")

    dur_s = len(pcm_bytes) / 2.0 / SR
    subprocess.run(
        [
            "ffmpeg", "-nostdin", "-y",
            "-f", "lavfi", "-i", f"color=c=black:s=640x360:r=15:d={dur_s:.2f}",
            "-i", str(wav_tmp),
            "-i", str(meta_tmp),
            "-map_metadata", "2",
            "-map_chapters", "2",
            "-c:v", "libx264", "-preset", "ultrafast", "-tune", "stillimage",
            "-c:a", "aac", "-b:a", "128k",
            "-shortest", str(out_mkv),
        ],
        check=True,
        capture_output=True,
    )
    wav_tmp.unlink(missing_ok=True)
    meta_tmp.unlink(missing_ok=True)


def build_frieren_episode(root: Path) -> tuple[Path, Path, list[tuple[int, list[str]]], str]:
    tmp = root / "build_frieren"
    tmp.mkdir(parents=True, exist_ok=True)
    timeline = bytearray()
    gt_cues: list[tuple[int, int, str]] = []
    term_checks: list[tuple[int, list[str]]] = []

    idx = 0
    for line in FRIEREN_INTRO:
        timeline.extend(b"\x00\x00" * int(line.gap_before_ms * SR / 1000))
        s_ms = round((len(timeline) // 2) * 1000 / SR)
        pcm = _tts_to_pcm16k(line, tmp, idx)
        timeline.extend(pcm)
        e_ms = round((len(timeline) // 2) * 1000 / SR)
        gt_cues.append((s_ms, e_ms, line.ja))
        if line.expected_terms:
            term_checks.append((s_ms, line.expected_terms))
        idx += 1

    timeline.extend(b"\x00\x00" * int(0.8 * SR))
    op_start_ms = round((len(timeline) // 2) * 1000 / SR)
    op_pcm, op_src = _fetch_real_op_pcm16k("sousou_no_frieren", duration_s=35, work_dir=tmp)
    timeline.extend(op_pcm)
    op_end_ms = round((len(timeline) // 2) * 1000 / SR)
    timeline.extend(b"\x00\x00" * int(0.8 * SR))

    for line in FRIEREN_PART_A:
        timeline.extend(b"\x00\x00" * int(line.gap_before_ms * SR / 1000))
        s_ms = round((len(timeline) // 2) * 1000 / SR)
        pcm = _tts_to_pcm16k(line, tmp, idx)
        timeline.extend(pcm)
        e_ms = round((len(timeline) // 2) * 1000 / SR)
        gt_cues.append((s_ms, e_ms, line.ja))
        if line.expected_terms:
            term_checks.append((s_ms, line.expected_terms))
        idx += 1

    timeline.extend(b"\x00\x00" * SR)
    total_ms = round((len(timeline) // 2) * 1000 / SR)

    mkv_path = root / "[SubsPlease] Sousou no Frieren - 01 (1080p).mkv"
    chapters = [
        ("Intro", 0, op_start_ms),
        ("OP", op_start_ms, op_end_ms),
        ("Part A", op_end_ms, total_ms),
    ]
    _mux_mkv_with_chapters(bytes(timeline), mkv_path, chapters)

    vtt_path = root / "ref_frieren.vtt"
    vtt_lines = ["WEBVTT", ""]
    for s_ms, e_ms, txt in gt_cues:
        vtt_lines.append(f"{_fmt_vtt_ts(s_ms)} --> {_fmt_vtt_ts(e_ms)}")
        vtt_lines.append(txt)
        vtt_lines.append("")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    return mkv_path, vtt_path, term_checks, op_src


def build_jjk_battle_episode(root: Path) -> tuple[Path, Path, list[tuple[int, list[str]]], str]:
    tmp = root / "build_jjk"
    tmp.mkdir(parents=True, exist_ok=True)
    bgm_pcm, bgm_src = _fetch_real_op_pcm16k(
        "jujutsu_kaisen", duration_s=35, work_dir=tmp, with_vocals=False
    )

    voice_track = bytearray()
    gt_cues: list[tuple[int, int, str]] = []
    term_checks: list[tuple[int, list[str]]] = []

    for idx, line in enumerate(JJK_BATTLE):
        voice_track.extend(b"\x00\x00" * int(line.gap_before_ms * SR / 1000))
        s_ms = round((len(voice_track) // 2) * 1000 / SR)
        pcm = _tts_to_pcm16k(line, tmp, idx)
        voice_track.extend(pcm)
        e_ms = round((len(voice_track) // 2) * 1000 / SR)
        gt_cues.append((s_ms, e_ms, line.ja))
        if line.expected_terms:
            term_checks.append((s_ms, line.expected_terms))

    # Mix continuous battle BGM (-12 dB) under dialogue + 18s loud BGM outro tail (classic Whisper hallucination trap)
    mixed_dialogue = _mix_bgm_under_pcm(bytes(voice_track), bgm_pcm, bgm_gain=0.22)
    outro_bgm = _mix_bgm_under_pcm(b"\x00\x00" * (18 * SR), bgm_pcm, bgm_gain=0.65)
    full_pcm = mixed_dialogue + outro_bgm
    total_ms = round((len(full_pcm) // 2) * 1000 / SR)

    mkv_path = root / "[SubsPlease] Jujutsu Kaisen - 01 (1080p).mkv"
    _mux_mkv_with_chapters(full_pcm, mkv_path, [("Part A", 0, total_ms)])

    vtt_path = root / "ref_jjk.vtt"
    vtt_lines = ["WEBVTT", ""]
    for s_ms, e_ms, txt in gt_cues:
        vtt_lines.append(f"{_fmt_vtt_ts(s_ms)} --> {_fmt_vtt_ts(e_ms)}")
        vtt_lines.append(txt)
        vtt_lines.append("")
    vtt_path.write_text("\n".join(vtt_lines), encoding="utf-8")
    return mkv_path, vtt_path, term_checks, bgm_src


def run_naive_baseline(
    mkv_path: Path,
    out_ass: Path,
    model_name: str,
    api_key: str,
    base_url: str,
) -> tuple[Path, float]:
    """Arm A: Naive Whisper (no OP skip, condition_on_previous_text=True, no word clamp) + zero-glossary translation."""
    wav_tmp = out_ass.with_suffix(".naive.wav")
    subprocess.run(
        ["ffmpeg", "-nostdin", "-y", "-i", str(mkv_path), "-vn", "-ac", "1", "-ar", str(SR), str(wav_tmp)],
        check=True,
        capture_output=True,
    )
    import numpy as np  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    with wave.open(str(wav_tmp), "rb") as wf:
        audio_f32 = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0
    model = WhisperModel(model_name, device="cpu", compute_type="int8")
    segs_iter, _ = model.transcribe(
        audio_f32,
        language="ja",
        condition_on_previous_text=True,
        vad_filter=False,
        word_timestamps=False,
    )
    raw_segs: list[SubtitleSegment] = []
    for idx, s in enumerate(segs_iter, start=1):
        txt = s.text.strip()
        if txt:
            raw_segs.append(
                SubtitleSegment(
                    id=idx,
                    start_ms=round(s.start * 1000),
                    end_ms=round(s.end * 1000),
                    ja_raw=txt,
                )
            )
    asr_s = time.perf_counter() - t0
    wav_tmp.unlink(missing_ok=True)

    # Single-pass naive literal translation without character glossary or context window
    if raw_segs and api_key:
        prompt_items = [{"id": s.id, "ja": s.ja_raw} for s in raw_segs]
        with httpx.Client(timeout=90.0) as client:
            resp = client.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json={
                    "model": "deepseek-chat",
                    "temperature": 0.3,
                    "response_format": {"type": "json_object"},
                    "messages": [
                        {
                            "role": "system",
                            "content": 'Translate each Japanese line to Chinese. Return JSON {"items":[{"id":1,"zh":"..."}]}.',
                        },
                        {"role": "user", "content": json.dumps(prompt_items, ensure_ascii=False)},
                    ],
                },
            )
            resp.raise_for_status()
            items = json.loads(resp.json()["choices"][0]["message"]["content"]).get("items", [])
            zh_map = {int(x["id"]): str(x.get("zh", "")) for x in items if "id" in x}
            for s in raw_segs:
                s.zh = zh_map.get(s.id, s.ja_raw)

    cfg = PipelineConfig()
    cfg.ass.snap_gap_ms = 0
    cfg.ass.min_duration_ms = 0
    cfg.overwrite_output = True
    rendered, _ = run_stage5_render_ass(raw_segs, out_ass, cfg)
    return rendered, asr_s


def score_term_accuracy(ass_path: Path, term_checks: list[tuple[int, list[str]]]) -> tuple[int, int, float]:
    from anisubflow.eval import load_utterances

    utts = load_utterances(ass_path)
    total = 0
    matched = 0
    for approx_start_ms, terms in term_checks:
        window_zh = " ".join(
            u.zh_text for u in utts if abs(u.start_ms - approx_start_ms) <= 3500
        )
        for t in terms:
            total += 1
            if t in window_zh:
                matched += 1
    pct = round(matched * 100.0 / total, 1) if total else 100.0
    return matched, total, pct


def main() -> int:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("DEEPSEEK_API_KEY is required for M1.5 live translation benchmark")

    out_root = Path(os.environ.get("M15_OUT_DIR", "/tmp/m15_bench_out"))
    out_root.mkdir(parents=True, exist_ok=True)
    model_name = os.environ.get("M15_ASR_MODEL", "deepdml/faster-whisper-large-v3-turbo-ct2")

    frieren_mkv, frieren_ref, frieren_terms, frieren_op_src = build_frieren_episode(out_root)
    jjk_mkv, jjk_ref, jjk_terms, jjk_bgm_src = build_jjk_battle_episode(out_root)

    results: dict[str, Any] = {
        "model": model_name,
        "audio_sources": {"frieren_op": frieren_op_src, "jjk_bgm": jjk_bgm_src},
        "samples": {},
    }

    for key, mkv, ref_vtt, t_checks in [
        ("frieren_dialogue_op", frieren_mkv, frieren_ref, frieren_terms),
        ("jjk_battle_bgm", jjk_mkv, jjk_ref, jjk_terms),
    ]:
        # 1. Run Naive Baseline
        naive_ass, naive_asr_s = run_naive_baseline(
            mkv, out_root / f"{key}_naive.ass", model_name, api_key, "https://api.deepseek.com/v1"
        )
        naive_eval = evaluate_subtitles(naive_ass, ref_vtt, sample_name=f"{key}_naive")
        n_hit, n_tot, n_term_pct = score_term_accuracy(naive_ass, t_checks)

        # 2. Run anisub-flow M1.5 Pipeline
        cfg = PipelineConfig()
        cfg.asr.model = model_name
        cfg.separation.skip_op_ed = True
        cfg.ass.furigana = True
        cfg.llm.api_key = api_key
        cfg.overwrite_output = True
        cfg.work_dir = out_root / f"work_{key}"
        flow_ass = out_root / f"{key}_anisubflow.zh-ja.ass"

        manifest = run_pipeline(mkv, cfg, output_ass=flow_ass)
        flow_eval = evaluate_subtitles(flow_ass, ref_vtt, sample_name=f"{key}_anisubflow")
        f_hit, f_tot, f_term_pct = score_term_accuracy(flow_ass, t_checks)

        # Sample 5 side-by-side lines for qualitative inspection
        from anisubflow.eval import load_utterances

        flow_utts = load_utterances(flow_ass)[:6]
        naive_utts = load_utterances(naive_ass)[:6]

        results["samples"][key] = {
            "audio_duration_s": round(manifest.audio_duration_ms / 1000.0, 1),
            "naive_baseline": {
                **naive_eval.to_dict(),
                "term_accuracy_pct": n_term_pct,
                "term_hits": f"{n_hit}/{n_tot}",
                "asr_elapsed_s": round(naive_asr_s, 2),
                "preview": [{"ja": u.text, "zh": u.zh_text} for u in naive_utts[:4]],
            },
            "anisubflow_m15": {
                **flow_eval.to_dict(),
                "term_accuracy_pct": f_term_pct,
                "term_hits": f"{f_hit}/{f_tot}",
                "asr_elapsed_s": manifest.asr_elapsed_s,
                "translate_elapsed_s": manifest.translate_elapsed_s,
                "prompt_tokens": manifest.prompt_tokens,
                "completion_tokens": manifest.completion_tokens,
                "actual_cost_rmb": manifest.estimated_cost_rmb,
                "snap_adjustments": manifest.snap_adjustments,
                "glossary_hits": manifest.glossary_hits,
                "preview": [{"ja": u.text, "zh": u.zh_text} for u in flow_utts[:4]],
            },
        }

    summary_json = out_root / "m15_benchmark_summary.json"
    summary_json.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=== M1.5 BENCHMARK SUMMARY ===")
    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
