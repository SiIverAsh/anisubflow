from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from unittest.mock import patch

import pytest

from anisubflow.config import PipelineConfig
from anisubflow.models import PipelineManifest, SubtitleSegment
from anisubflow.stages.s2b_diarize import run_stage2b_diarize
from anisubflow.watch import DirectoryWatcher, is_incomplete_download


def _synth_voice_tone(f0_hz: float, formant_hz: float, dur_s: float = 1.2, sr: int = 16000) -> bytes:
    n = int(dur_s * sr)
    buf = bytearray(n * 2)
    for i in range(n):
        t = i / sr
        # Harmonic glottal pulse + formant resonance envelope
        sig = (
            0.45 * math.sin(2 * math.pi * f0_hz * t)
            + 0.25 * math.sin(2 * math.pi * 2 * f0_hz * t)
            + 0.30 * math.sin(2 * math.pi * formant_hz * t)
        )
        s16 = max(-32767, min(32767, int(sig * 14000)))
        struct.pack_into("<h", buf, i * 2, s16)
    return bytes(buf)


def test_speaker_diarization_separates_alternating_speakers_and_guards_monologue(
    tmp_path: Path,
) -> None:
    pytest.importorskip("numpy")
    sr = 16000
    # Alternating Female (265 Hz, higher formant) vs Male (115 Hz, lower formant): A -> B -> A -> B
    c_f1 = _synth_voice_tone(265.0, 2100.0, 1.2, sr)
    c_m1 = _synth_voice_tone(115.0, 950.0, 1.2, sr)
    c_f2 = _synth_voice_tone(270.0, 2150.0, 1.2, sr)
    c_m2 = _synth_voice_tone(112.0, 920.0, 1.2, sr)
    gap = b"\x00\x00" * int(0.3 * sr)

    wav_path = tmp_path / "dialog.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(c_f1 + gap + c_m1 + gap + c_f2 + gap + c_m2)

    segs = [
        SubtitleSegment(id=1, start_ms=0, end_ms=1200, ja_raw="早起きしてよ"),
        SubtitleSegment(id=2, start_ms=1500, end_ms=2700, ja_raw="まだ眠いぞ"),
        SubtitleSegment(id=3, start_ms=3000, end_ms=4200, ja_raw="もう時間よ"),
        SubtitleSegment(id=4, start_ms=4500, end_ms=5700, ja_raw="わかった行くよ"),
    ]
    cfg = PipelineConfig()
    cfg.diarize.enabled = True

    out_segs, _, spk_count = run_stage2b_diarize(wav_path, tmp_path, segs, cfg)
    assert spk_count == 2
    assert [s.speaker for s in out_segs] == ["S1", "S2", "S1", "S2"]

    # Monologue check: 3 lines from the exact same voice must remain a single speaker S1
    mono_wav = tmp_path / "mono.wav"
    with wave.open(str(mono_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(c_f1 + gap + c_f2 + gap + c_f1)
    mono_segs = [
        SubtitleSegment(id=1, start_ms=0, end_ms=1200, ja_raw="一人の旅"),
        SubtitleSegment(id=2, start_ms=1500, end_ms=2700, ja_raw="静かな森"),
        SubtitleSegment(id=3, start_ms=3000, end_ms=4200, ja_raw="懐かしい魔法"),
    ]
    mono_out, _, mono_cnt = run_stage2b_diarize(mono_wav, tmp_path, mono_segs, cfg)
    assert mono_cnt == 1
    assert [s.speaker for s in mono_out] == ["S1", "S1", "S1"]


def test_directory_watcher_skips_incomplete_and_separates_duplicates_from_failures(
    tmp_path: Path,
) -> None:
    # 1. Incomplete qBittorrent / aria2 files must never be queued
    qb_part = tmp_path / "Ep00.mkv.!qB"
    qb_part.write_bytes(b"partial")
    assert is_incomplete_download(qb_part)

    locked_vid = tmp_path / "Ep01_downloading.mkv"
    locked_vid.write_bytes(b"growing")
    (tmp_path / "Ep01_downloading.mkv.aria2").write_bytes(b"ctrl")
    assert is_incomplete_download(locked_vid)

    # 2. Ep02 already has external .chs.ass -> counted as duplicate, NOT failure, NOT re-run
    ep2 = tmp_path / "Ep02.mkv"
    ep2.write_bytes(b"ep2-video-bytes")
    (tmp_path / "Ep02.chs.ass").write_text("[Script Info]\nTitle: Existing\n", encoding="utf-8")

    # 3. Ep03 is a fresh ready episode -> processed once, then marked duplicate on 2nd scan!
    ep3 = tmp_path / "Ep03.mkv"
    ep3.write_bytes(b"ep3-fresh-video-bytes")

    cfg = PipelineConfig()
    watcher = DirectoryWatcher(watch_dir=tmp_path, cfg=cfg, settle_seconds=0.05)

    def fake_run_pipeline(input_path: Path, cfg: PipelineConfig, **kwargs):
        out_ass = input_path.with_name(f"{input_path.stem}.zh-ja.ass")
        out_ass.write_text("[Script Info]\nTitle: Generated\n", encoding="utf-8")
        return PipelineManifest(
            input_file=str(input_path),
            media_fingerprint="fp_ep3",
            current_stage="s5_done",
            total_lines=24,
            translated_lines=24,
            signs_count=2,
            estimated_cost_rmb=0.08,
            output_ass=str(out_ass),
        )

    with patch("anisubflow.watch.run_pipeline", side_effect=fake_run_pipeline) as mocked:
        s1 = watcher.scan_and_process_once(wait_for_settle_in_once_mode=True)
        assert s1.processed_ok == 1
        assert s1.duplicates_skipped == 1  # Ep02 skipped via existing .chs.ass
        assert s1.failures == 0
        assert mocked.call_count == 1

        # Second scan: Ep03 is now ALSO skipped as duplicate (0 new calls!)
        s2 = watcher.scan_and_process_once(wait_for_settle_in_once_mode=True)
        assert s2.processed_ok == 0
        assert s2.duplicates_skipped == 2
        assert s2.failures == 0
        assert mocked.call_count == 1
