from __future__ import annotations

import json
import re
import shutil
import subprocess
import wave
from pathlib import Path

from anisubflow.config import PipelineConfig, resolve_compute_plan
from anisubflow.models import ChapterSpan

TARGET_SR = 16000

_OP_RE = re.compile(r"(?:\bop\b|ncop|opening|オープニング|主題歌)", re.IGNORECASE)
_ED_RE = re.compile(r"(?:\bed\b|nced|ending|エンディング)", re.IGNORECASE)
_PREVIEW_RE = re.compile(r"(?:preview|次回予告|予告|next\s*episode)", re.IGNORECASE)


def classify_chapter_title(title: str) -> str:
    t = title.strip()
    if _OP_RE.search(t):
        return "op"
    if _ED_RE.search(t):
        return "ed"
    if _PREVIEW_RE.search(t):
        return "preview"
    return "normal"


def _pick_japanese_audio_stream_ffprobe(input_path: Path) -> int:
    """Return 0-based audio stream index preferring Japanese original track in multi-audio MKVs."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return 0
    proc = subprocess.run(
        [
            ffprobe,
            "-v",
            "quiet",
            "-print_format",
            "json",
            "-select_streams",
            "a",
            "-show_entries",
            "stream=index:stream_tags=language,title",
            str(input_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return 0
    try:
        streams = json.loads(proc.stdout).get("streams", [])
    except json.JSONDecodeError:
        return 0

    for idx, s in enumerate(streams):
        tags = s.get("tags") or {}
        lang = str(tags.get("language", "")).lower()
        title = str(tags.get("title", "")).lower()
        if lang in ("jpn", "ja", "ja-jp") or "japanese" in title or "日本語" in title or "日語" in title:
            return idx
    return 0


def extract_chapters(input_path: Path) -> list[ChapterSpan]:
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [ffprobe, "-v", "quiet", "-print_format", "json", "-show_chapters", str(input_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            try:
                raw_chapters = json.loads(proc.stdout).get("chapters", [])
                spans: list[ChapterSpan] = []
                for ch in raw_chapters:
                    start_ms = round(float(ch.get("start_time", 0.0)) * 1000)
                    end_ms = round(float(ch.get("end_time", 0.0)) * 1000)
                    title = str((ch.get("tags") or {}).get("title", "")).strip()
                    if end_ms > start_ms:
                        spans.append(
                            ChapterSpan(
                                title=title,
                                start_ms=start_ms,
                                end_ms=end_ms,
                                kind=classify_chapter_title(title),
                            )
                        )
                return spans
            except (ValueError, KeyError, json.JSONDecodeError):
                pass
    return []


def get_wav_info(wav_path: Path) -> tuple[int, int]:
    """Return (num_samples, duration_ms) for a 16kHz mono PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        frames = wf.getnframes()
        rate = wf.getframerate()
    return frames, round(frames * 1000.0 / max(1, rate))


def extract_audio_16k_wav(input_path: Path, out_wav: Path) -> int:
    """Extract 16kHz mono s16le WAV preserving exact timeline duration. Returns duration_ms."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        a_idx = _pick_japanese_audio_stream_ffprobe(input_path)
        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-y",
                "-i",
                str(input_path),
                "-map",
                f"0:a:{a_idx}",
                "-vn",
                "-ac",
                "1",
                "-ar",
                str(TARGET_SR),
                "-c:a",
                "pcm_s16le",
                str(out_wav),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode == 0 and out_wav.exists():
            _, duration_ms = get_wav_info(out_wav)
            return duration_ms

    # Fallback: PyAV in-process C library (works on Windows without external ffmpeg.exe)
    import av  # type: ignore[import-not-found]

    with av.open(str(input_path)) as container:
        audio_streams = list(container.streams.audio)
        if not audio_streams:
            raise RuntimeError(f"No audio stream found in {input_path}")

        chosen = audio_streams[0]
        for s in audio_streams:
            lang = str((s.metadata or {}).get("language", "")).lower()
            if lang in ("jpn", "ja"):
                chosen = s
                break

        resampler = av.AudioResampler(format="s16", layout="mono", rate=TARGET_SR)
        total_samples = 0
        with wave.open(str(out_wav), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(TARGET_SR)
            for frame in container.decode(chosen):
                for out_frame in resampler.resample(frame):
                    pcm_bytes = bytes(out_frame.planes[0])
                    # plane[0] may contain padding beyond samples * 2 bytes; slice exact byte count
                    valid_bytes = out_frame.samples * 2
                    wf.writeframes(pcm_bytes[:valid_bytes])
                    total_samples += out_frame.samples
            for out_frame in resampler.resample(None):
                valid_bytes = out_frame.samples * 2
                wf.writeframes(bytes(out_frame.planes[0])[:valid_bytes])
                total_samples += out_frame.samples

    return round(total_samples * 1000.0 / TARGET_SR)


def compress_wav_to_flac(in_wav: Path, out_flac: Path) -> Path:
    """Losslessly compress 16kHz mono WAV into compact FLAC (~8 MB / 24 min) for SSH transfer."""
    out_flac.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        proc = subprocess.run(
            [ffmpeg, "-nostdin", "-y", "-i", str(in_wav), "-c:a", "flac", str(out_flac)],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and out_flac.exists():
            return out_flac

    import av  # type: ignore[import-not-found]

    with av.open(str(in_wav)) as src, av.open(str(out_flac), "w") as dst:
        in_stream = src.streams.audio[0]
        out_stream = dst.add_stream("flac", rate=TARGET_SR, layout="mono")
        for frame in src.decode(in_stream):
            for pkt in out_stream.encode(frame):
                dst.mux(pkt)
        for pkt in out_stream.encode(None):
            dst.mux(pkt)
    return out_flac


def _align_wav_exact_samples(candidate_audio: Path, out_wav: Path, target_samples: int) -> None:
    """Resample candidate vocals to 16kHz mono s16le and lock sample count to target_samples."""
    tmp_wav = out_wav.with_suffix(".raw16k.wav")
    extract_audio_16k_wav(candidate_audio, tmp_wav)
    with wave.open(str(tmp_wav), "rb") as rf:
        raw_bytes = rf.readframes(rf.getnframes())
    tmp_wav.unlink(missing_ok=True)

    target_bytes = target_samples * 2
    if len(raw_bytes) > target_bytes:
        aligned = raw_bytes[:target_bytes]
    elif len(raw_bytes) < target_bytes:
        aligned = raw_bytes + b"\x00" * (target_bytes - len(raw_bytes))
    else:
        aligned = raw_bytes

    with wave.open(str(out_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(TARGET_SR)
        wf.writeframes(aligned)


def run_stage1_preprocess(
    input_path: Path,
    work_dir: Path,
    cfg: PipelineConfig,
) -> tuple[Path, int, list[ChapterSpan]]:
    """Run Stage 1: extract equal-length 16kHz WAV, read chapters, and optionally separate vocals."""
    raw_wav = work_dir / "01_audio_16k.wav"
    vocals_wav = work_dir / "01_vocals_16k.wav"

    if raw_wav.exists() and raw_wav.stat().st_size > 44:
        raw_samples, duration_ms = get_wav_info(raw_wav)
    else:
        duration_ms = extract_audio_16k_wav(input_path, raw_wav)
        raw_samples, _ = get_wav_info(raw_wav)

    chapters = extract_chapters(input_path)
    mode = cfg.separation.mode.lower()
    if mode == "off":
        return raw_wav, duration_ms, chapters

    if vocals_wav.exists() and vocals_wav.stat().st_size > 44:
        v_samples, _ = get_wav_info(vocals_wav)
        if v_samples == raw_samples:
            return vocals_wav, duration_ms, chapters

    try:
        from audio_separator.separator import Separator  # type: ignore[import-not-found]
    except ImportError:
        if mode == "auto":
            return raw_wav, duration_ms, chapters
        raise RuntimeError(
            "Vocal separation requested, but `audio-separator` is not installed. "
            "Install optional extras `uv sync --extra sep` or pass `--no-separation`."
        )

    device, _, _, _ = resolve_compute_plan(cfg.compute.device, cfg.compute.cpu_threads or None)
    if mode in ("auto", "mdx-onnx"):
        model_filename = (
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
            if (mode == "auto" and device == "cuda")
            else "UVR-MDX-NET-Voc_FT.onnx"
        )
    elif mode == "roformer":
        model_filename = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    else:
        model_filename = "htdemucs_ft.yaml"

    sep_out_dir = work_dir / "sep_tmp"
    sep_out_dir.mkdir(parents=True, exist_ok=True)
    sep = Separator(output_dir=str(sep_out_dir), output_single_stem="Vocals")
    sep.load_model(model_filename=model_filename)
    produced = sep.separate(str(raw_wav))
    if not produced:
        return raw_wav, duration_ms, chapters

    produced_path = Path(produced[0])
    if not produced_path.is_absolute():
        produced_path = sep_out_dir / produced_path
    _align_wav_exact_samples(produced_path, vocals_wav, raw_samples)
    shutil.rmtree(sep_out_dir, ignore_errors=True)
    return vocals_wav, duration_ms, chapters
