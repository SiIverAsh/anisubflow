from __future__ import annotations

import math
import time
import wave
from pathlib import Path
from typing import Any

from anisubflow.config import PipelineConfig
from anisubflow.models import ResilientJSONL, SubtitleSegment

SAMPLE_RATE = 16000
N_FFT = 512
FRAME_LEN = 400  # 25 ms
HOP_LEN = 160    # 10 ms
N_MELS = 24
N_MFCC = 16


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _build_mel_dct_matrices(np: Any) -> tuple[Any, Any]:
    n_bins = N_FFT // 2 + 1
    mel_min = _hz_to_mel(80.0)
    mel_max = _hz_to_mel(7600.0)
    mel_pts = np.linspace(mel_min, mel_max, N_MELS + 2)
    hz_pts = np.array([_mel_to_hz(float(m)) for m in mel_pts])
    bin_pts = np.floor((N_FFT + 1) * hz_pts / SAMPLE_RATE).astype(int)

    fb = np.zeros((N_MELS, n_bins), dtype=np.float32)
    for m in range(1, N_MELS + 1):
        left, center, right = int(bin_pts[m - 1]), int(bin_pts[m]), int(bin_pts[m + 1])
        if center <= left:
            center = left + 1
        if right <= center:
            right = center + 1
        for k in range(left, min(center, n_bins)):
            fb[m - 1, k] = (k - left) / (center - left)
        for k in range(center, min(right, n_bins)):
            fb[m - 1, k] = (right - k) / (right - center)

    # Type-II DCT matrix for c1..c16 (skipping c0 overall loudness)
    dct = np.zeros((N_MFCC, N_MELS), dtype=np.float32)
    n_idx = np.arange(N_MELS, dtype=np.float32)
    for k in range(1, N_MFCC + 1):
        dct[k - 1] = np.cos(math.pi * k * (2.0 * n_idx + 1.0) / (2.0 * N_MELS))
    return fb, dct


def _extract_voiced_speaker_vector(
    clip: Any,
    mel_fb: Any,
    dct_mat: Any,
    np: Any,
) -> tuple[Any | None, float | None]:
    """Extract (26-dim vocal-tract + pitch vector, median_log_f0) from 16kHz float32 speech clip."""
    if clip.size < FRAME_LEN + HOP_LEN:
        return None, None

    # Pre-emphasis filter removes recording gain tilt and highlights vocal-tract formants
    emph = np.empty_like(clip)
    emph[0] = clip[0]
    emph[1:] = clip[1:] - 0.97 * clip[:-1]

    n_frames = 1 + (emph.size - FRAME_LEN) // HOP_LEN
    strides = (emph.strides[0] * HOP_LEN, emph.strides[0])
    frames_raw = np.lib.stride_tricks.as_strided(clip, shape=(n_frames, FRAME_LEN), strides=strides)
    frames_emp = np.lib.stride_tricks.as_strided(emph, shape=(n_frames, FRAME_LEN), strides=strides)

    rms = np.sqrt(np.mean(frames_raw * frames_raw, axis=1) + 1e-10)
    max_rms = float(rms.max())
    if max_rms < 0.005:
        return None, None

    voiced_mask = rms >= max(0.005, 0.22 * float(np.median(rms)))
    if int(voiced_mask.sum()) < 2:
        voiced_mask = rms >= 0.5 * max_rms
    v_emp = frames_emp[voiced_mask]
    v_raw = frames_raw[voiced_mask]

    window = np.hanning(FRAME_LEN).astype(np.float32)
    mag = np.abs(np.fft.rfft(v_emp * window, n=N_FFT, axis=1))
    spec = mag ** 2
    mel_e = np.maximum(spec @ mel_fb.T, 1e-8)
    mfcc = np.log(mel_e) @ dct_mat.T  # shape (V, 16)

    mfcc_mean = mfcc.mean(axis=0)
    # Spectral centroid in log-Hz captures bright vs dark voice actor vocal timbre
    freqs = np.linspace(0.0, SAMPLE_RATE / 2.0, N_FFT // 2 + 1, dtype=np.float32)
    centroid_hz = float(np.sum(mag.mean(axis=0) * freqs) / max(float(mag.mean(axis=0).sum()), 1e-6))
    log_centroid = math.log(max(200.0, centroid_hz) / 1600.0)

    # Autocorrelation F0 estimation over [65 Hz .. 480 Hz] -> lag [33 .. 246] at 16 kHz
    f0_vals: list[float] = []
    min_lag, max_lag = 33, 246
    for row in v_raw[:: max(1, len(v_raw) // 24)]:
        centered = row - row.mean()
        energy = float(np.dot(centered, centered))
        if energy < 1e-6:
            continue
        corr = np.correlate(centered, centered, mode="full")[FRAME_LEN - 1 :]
        sub = corr[min_lag : max_lag + 1] / energy
        peak_i = int(np.argmax(sub))
        peak_val = float(sub[peak_i])
        if peak_val >= 0.30:
            lag = min_lag + peak_i
            # Guard against 2nd-harmonic octave doubling on shouted male anime lines
            if lag * 2 <= max_lag and float(sub[lag * 2 - min_lag]) >= 0.72 * peak_val:
                lag *= 2
            f0_vals.append(math.log(SAMPLE_RATE / float(lag)))

    if f0_vals:
        f0_arr = np.array(f0_vals, dtype=np.float32)
        f0_med = float(np.median(f0_arr))
        f0_iqr = float(np.percentile(f0_arr, 75) - np.percentile(f0_arr, 25))
    else:
        f0_med = math.log(180.0)
        f0_iqr = 0.05

    vec = np.concatenate(
        [mfcc_mean, np.array([log_centroid, f0_med, f0_iqr], dtype=np.float32)]
    )
    return vec, (f0_med if f0_vals else None)


def cluster_speaker_embeddings(
    vectors: list[Any],
    f0_logs: list[float | None],
    max_speakers: int = 6,
    cosine_threshold: float = 0.72,
) -> list[int]:
    """Agglomerative average-linkage clustering suppressing vowel c1..c3 variance (monologue-safe)."""
    import numpy as np  # type: ignore[import-not-found]

    n = len(vectors)
    if n <= 1:
        return [0] * n

    mat = np.stack(vectors, axis=0).astype(np.float32)
    # Downweight c1..c3 (vowel articulation) and emphasize c4..c16 (speaker vocal-tract geometry)
    cep = mat[:, :16].copy()
    cep[:, :3] *= 0.22
    cep_unit = cep / np.maximum(np.linalg.norm(cep, axis=1, keepdims=True), 1e-6)

    log_centroid = mat[:, 16:17] * 0.55
    ref_log_f0 = math.log(175.0)
    pitch_scaled = ((mat[:, 17:18] - ref_log_f0) / 0.32) * 0.85

    feat = np.concatenate([cep_unit, log_centroid, pitch_scaled], axis=1)

    diffs = feat[:, None, :] - feat[None, :, :]
    dist_mat = np.sqrt(np.sum(diffs * diffs, axis=-1) + 1e-12)

    clusters: list[list[int]] = [[i] for i in range(n)]
    # Same voice actor across different vowels typically <0.75; distinct speakers >0.95
    merge_cutoff = max(0.45, cosine_threshold * 1.45)

    def avg_dist(c_a: list[int], c_b: list[int]) -> float:
        sub = dist_mat[np.ix_(c_a, c_b)]
        return float(sub.mean())

    while len(clusters) > 1:
        best_d = 999.0
        best_pair = (0, 1)
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                d = avg_dist(clusters[i], clusters[j])
                if d < best_d:
                    best_d = d
                    best_pair = (i, j)

        if best_d > merge_cutoff and len(clusters) <= max_speakers:
            break

        i, j = best_pair
        clusters[i].extend(clusters[j])
        clusters.pop(j)

    # Number speakers S1, S2, ... deterministically in order of first appearance
    raw_labels = [0] * n
    for c_idx, members in enumerate(clusters):
        for m in members:
            raw_labels[m] = c_idx

    remap: dict[int, int] = {}
    ordered_labels: list[int] = []
    for lbl in raw_labels:
        if lbl not in remap:
            remap[lbl] = len(remap)
        ordered_labels.append(remap[lbl])
    return ordered_labels


def run_stage2b_diarize(
    vocals_wav: Path,
    work_dir: Path,
    segments: list[SubtitleSegment],
    cfg: PipelineConfig,
) -> tuple[list[SubtitleSegment], float, int]:
    """Assign speaker cluster tags (`S1`, `S2`, ...) to ASR segments on CPU in <1s."""
    if not cfg.diarize.enabled or not segments or not vocals_wav.exists():
        return segments, 0.0, 0

    import numpy as np  # type: ignore[import-not-found]

    t0 = time.perf_counter()
    with wave.open(str(vocals_wav), "rb") as wf:
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32768.0

    mel_fb, dct_mat = _build_mel_dct_matrices(np)
    valid_indices: list[int] = []
    vectors: list[Any] = []
    f0_logs: list[float | None] = []

    for idx, seg in enumerate(segments):
        if seg.is_song:
            continue
        s_samp = max(0, int(seg.start_ms * SAMPLE_RATE / 1000))
        e_samp = min(pcm.size, int(seg.end_ms * SAMPLE_RATE / 1000))
        vec, f0_med = _extract_voiced_speaker_vector(pcm[s_samp:e_samp], mel_fb, dct_mat, np)
        if vec is not None:
            valid_indices.append(idx)
            vectors.append(vec)
            f0_logs.append(f0_med)

    if not vectors:
        return segments, round(time.perf_counter() - t0, 3), 0

    labels = cluster_speaker_embeddings(
        vectors,
        f0_logs,
        max_speakers=cfg.diarize.max_speakers,
        cosine_threshold=cfg.diarize.cosine_threshold,
    )
    for seg_idx, lbl in zip(valid_indices, labels):
        segments[seg_idx].speaker = f"S{lbl + 1}"

    # Short exclamations (<350ms) inherit nearest neighbor speaker if unassigned
    last_spk = "S1"
    for seg in segments:
        if seg.speaker:
            last_spk = seg.speaker
        elif not seg.is_song:
            seg.speaker = last_spk

    speaker_count = len({s.speaker for s in segments if s.speaker})
    asr_jsonl = work_dir / "02_asr.jsonl"
    ResilientJSONL.write_all(asr_jsonl, [s.to_dict() for s in segments])
    return segments, round(time.perf_counter() - t0, 3), speaker_count
