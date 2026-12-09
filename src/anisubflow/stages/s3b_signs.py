from __future__ import annotations

import difflib
import json
import logging
import re
import shutil
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

from anisubflow.config import PipelineConfig
from anisubflow.models import Glossary, ResilientJSONL, SignSegment, SubtitleSegment
from anisubflow.stages.s4_translate import (
    OpenAICompatibleTranslator,
    format_glossary_prompt,
)

THUMB_W = 320
THUMB_H = 180
GRID_ROWS = 4
GRID_COLS = 8

_JA_CHAR_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u4e00-\u9fff]")
_PUNCT_STRIP_RE = re.compile(r"[\s\W_]+", re.UNICODE)
_VIDEO_EXTS = frozenset({".mkv", ".mp4", ".webm", ".avi", ".mov", ".ts", ".m2ts", ".flv"})


@dataclass(slots=True)
class VisualPlateau:
    start_ms: int
    end_ms: int
    rep_ms: int
    rep_thumb: Any  # uint8 ndarray (180, 320)


def has_video_track(input_path: Path) -> bool:
    if input_path.suffix.lower() not in _VIDEO_EXTS:
        return False
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "quiet",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "csv=p=0",
                str(input_path),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return "video" in proc.stdout.lower()

    try:
        import av  # type: ignore[import-not-found]

        with av.open(str(input_path)) as c:
            return len(c.streams.video) > 0
    except Exception:  # noqa: BLE001
        return False


def compute_max_tile_diff(frame_a: Any, frame_b: Any) -> float:
    """Compute max mean L1 pixel diff across an 8x4 tile grid (catches small corner captions & SMS)."""
    import numpy as np  # type: ignore[import-not-found]

    diff = np.abs(frame_a.astype(np.int16) - frame_b.astype(np.int16))
    row_h = THUMB_H // GRID_ROWS
    col_w = THUMB_W // GRID_COLS
    trimmed = diff[: row_h * GRID_ROWS, : col_w * GRID_COLS]
    tiles = trimmed.reshape(GRID_ROWS, row_h, GRID_COLS, col_w).mean(axis=(1, 3))
    return float(tiles.max())


def compute_max_tile_edge_density(gray_frame: Any) -> float:
    """Compute max stroke-gradient density across 8x4 tiles to reject blank/solid/sky shots in <0.2ms."""
    import numpy as np  # type: ignore[import-not-found]

    f = gray_frame.astype(np.int16)
    gx = np.abs(f[1:-1, 2:] - f[1:-1, :-2])
    gy = np.abs(f[2:, 1:-1] - f[:-2, 1:-1])
    edges = (gx + gy) > 52  # shape (178, 318)
    # Pad back to (180, 320) for clean 4x8 tiling
    padded = np.zeros((THUMB_H, THUMB_W), dtype=np.float32)
    padded[1:-1, 1:-1] = edges.astype(np.float32)
    row_h = THUMB_H // GRID_ROWS
    col_w = THUMB_W // GRID_COLS
    tiles = padded.reshape(GRID_ROWS, row_h, GRID_COLS, col_w).mean(axis=(1, 3))
    return float(tiles.max())


def _sample_gray_thumbnails(
    video_path: Path,
    fps: float,
    start_s: float | None = None,
    duration_s: float | None = None,
) -> list[tuple[int, Any]]:
    """Decode (timestamp_ms, gray_180x320_ndarray) at target fps via FFmpeg or PyAV."""
    import numpy as np  # type: ignore[import-not-found]

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        cmd = [ffmpeg, "-nostdin", "-v", "quiet"]
        if start_s is not None and start_s > 0:
            cmd.extend(["-ss", f"{start_s:.3f}"])
        cmd.extend(["-i", str(video_path)])
        if duration_s is not None and duration_s > 0:
            cmd.extend(["-t", f"{duration_s:.3f}"])
        cmd.extend(
            [
                "-vf",
                f"fps={fps:.4f},scale={THUMB_W}:{THUMB_H}",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "gray",
                "-",
            ]
        )
        proc = subprocess.run(cmd, capture_output=True, check=False)
        if proc.returncode == 0 and proc.stdout:
            frame_bytes = THUMB_W * THUMB_H
            n_frames = len(proc.stdout) // frame_bytes
            base_ms = round((start_s or 0.0) * 1000.0)
            step_ms = 1000.0 / fps
            out: list[tuple[int, Any]] = []
            for idx in range(n_frames):
                chunk = proc.stdout[idx * frame_bytes : (idx + 1) * frame_bytes]
                arr = np.frombuffer(chunk, dtype=np.uint8).reshape((THUMB_H, THUMB_W)).copy()
                t_ms = base_ms + round(idx * step_ms)
                out.append((t_ms, arr))
            return out

    import av  # type: ignore[import-not-found]

    step_ms = 1000.0 / fps
    start_ms = round((start_s or 0.0) * 1000.0)
    end_ms = start_ms + round(duration_s * 1000.0) if duration_s is not None else None
    results: list[tuple[int, Any]] = []
    next_due_ms = float(start_ms)

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return []
        v_stream = container.streams.video[0]
        if start_s is not None and start_s > 0.5 and v_stream.time_base:
            seek_pts = int(start_s / float(v_stream.time_base))
            container.seek(seek_pts, stream=v_stream, backward=True, any_frame=False)

        for frame in container.decode(v_stream):
            if frame.time is None:
                continue
            t_ms = round(float(frame.time) * 1000.0)
            if t_ms + 20 < start_ms:
                continue
            if end_ms is not None and t_ms > end_ms:
                break
            if t_ms + 10 >= next_due_ms:
                gray = frame.reformat(width=THUMB_W, height=THUMB_H, format="gray").to_ndarray()
                results.append((t_ms, gray.copy()))
                while next_due_ms <= t_ms + 10:
                    next_due_ms += step_ms
    return results


def _extract_rgb_frame_at_ms(video_path: Path, target_ms: int, max_width: int = 1280) -> Any | None:
    """Decode one crisp RGB frame at target_ms for ONNX OCR."""
    import numpy as np  # type: ignore[import-not-found]

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        from io import BytesIO

        from PIL import Image  # type: ignore[import-not-found]

        proc = subprocess.run(
            [
                ffmpeg,
                "-nostdin",
                "-v",
                "quiet",
                "-ss",
                f"{target_ms / 1000.0:.3f}",
                "-i",
                str(video_path),
                "-frames:v",
                "1",
                "-vf",
                f"scale='min({max_width},iw)':-2",
                "-f",
                "image2pipe",
                "-vcodec",
                "png",
                "-",
            ],
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout:
            return np.array(Image.open(BytesIO(proc.stdout)).convert("RGB"))

    import av  # type: ignore[import-not-found]

    with av.open(str(video_path)) as container:
        if not container.streams.video:
            return None
        v_stream = container.streams.video[0]
        target_s = target_ms / 1000.0
        if target_s > 0.5 and v_stream.time_base:
            container.seek(int(target_s / float(v_stream.time_base)), stream=v_stream, backward=True)

        best_frame = None
        for frame in container.decode(v_stream):
            if frame.time is None:
                continue
            f_ms = round(float(frame.time) * 1000.0)
            best_frame = frame
            if f_ms >= target_ms - 45:
                break
        if best_frame is None:
            return None
        w = best_frame.width
        h = best_frame.height
        if w > max_width:
            new_h = max(2, (round(h * max_width / w) // 2) * 2)
            best_frame = best_frame.reformat(width=max_width, height=new_h, format="rgb24")
            return best_frame.to_ndarray()
        return best_frame.to_ndarray(format="rgb24")


def detect_visual_plateaus(
    video_path: Path,
    sample_fps: float = 2.0,
    tile_diff_threshold: float = 18.0,
    min_hold_ms: int = 600,
    edge_density_min: float = 0.012,
    refine_boundaries: bool = True,
) -> list[VisualPlateau]:
    """L1 Funnel: group frames into stable visual plateaus and refine transition onset/offset to ~80ms."""
    samples = _sample_gray_thumbnails(video_path, fps=sample_fps)
    if not samples:
        return []

    step_ms = round(1000.0 / sample_fps)
    raw_groups: list[list[tuple[int, Any]]] = [[samples[0]]]

    for item in samples[1:]:
        prev_thumb = raw_groups[-1][-1][1]
        if compute_max_tile_diff(item[1], prev_thumb) >= tile_diff_threshold:
            raw_groups.append([item])
        else:
            raw_groups[-1].append(item)

    plateaus: list[VisualPlateau] = []
    fine_fps = 12.5  # 80ms step for boundary snap

    for g_idx, grp in enumerate(raw_groups):
        s_ms = grp[0][0]
        e_ms = grp[-1][0] + step_ms
        if (e_ms - s_ms) < min_hold_ms:
            continue

        mid_item = grp[len(grp) // 2]
        if compute_max_tile_edge_density(mid_item[1]) < edge_density_min:
            continue

        if refine_boundaries and step_ms > 120:
            # Refine onset in [prev_group_last_ms, s_ms]
            if g_idx > 0:
                win_start_s = max(0.0, (s_ms - step_ms) / 1000.0)
                fine_head = _sample_gray_thumbnails(
                    video_path, fps=fine_fps, start_s=win_start_s, duration_s=(step_ms + 100) / 1000.0
                )
                for f_ms, f_arr in fine_head:
                    if compute_max_tile_diff(f_arr, mid_item[1]) < tile_diff_threshold * 1.15:
                        s_ms = min(s_ms, f_ms)
                        break

            # Refine offset in [grp[-1][0], grp[-1][0] + step_ms]
            if g_idx + 1 < len(raw_groups):
                win_end_s = max(0.0, grp[-1][0] / 1000.0)
                fine_tail = _sample_gray_thumbnails(
                    video_path, fps=fine_fps, start_s=win_end_s, duration_s=(step_ms + 100) / 1000.0
                )
                last_match_ms = grp[-1][0]
                for f_ms, f_arr in fine_tail:
                    if compute_max_tile_diff(f_arr, mid_item[1]) < tile_diff_threshold * 1.15:
                        last_match_ms = max(last_match_ms, f_ms + 80)
                e_ms = last_match_ms

        if (e_ms - s_ms) >= min_hold_ms:
            plateaus.append(
                VisualPlateau(
                    start_ms=s_ms,
                    end_ms=e_ms,
                    rep_ms=(s_ms + e_ms) // 2,
                    rep_thumb=mid_item[1],
                )
            )
    return plateaus


@lru_cache(maxsize=1)
def _get_rapidocr_engine() -> Any:
    logging.getLogger("RapidOCR").setLevel(logging.WARNING)
    from rapidocr import EngineType, ModelType, OCRVersion, RapidOCR  # type: ignore[import-not-found]

    return RapidOCR(
        params={
            "Det.engine_type": EngineType.ONNXRUNTIME,
            "Cls.engine_type": EngineType.ONNXRUNTIME,
            "Rec.engine_type": EngineType.ONNXRUNTIME,
            "Rec.ocr_version": OCRVersion.PPOCRV6,
            "Rec.model_type": ModelType.SMALL,
        }
    )


def _norm_text(txt: str) -> str:
    return _PUNCT_STRIP_RE.sub("", txt).lower()


def _text_similarity(a: str, b: str) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    return difflib.SequenceMatcher(None, na, nb).ratio()


def is_burned_in_dialogue_duplicate(
    sign_text: str,
    center_y_ratio: float,
    start_ms: int,
    end_ms: int,
    asr_segments: list[SubtitleSegment],
) -> bool:
    """Suppress bottom-zone burned-in subtitles that duplicate spoken ASR dialogue."""
    if center_y_ratio < 0.74:
        return False
    norm_sign = _norm_text(sign_text)
    if not norm_sign:
        return True

    for seg in asr_segments:
        if seg.end_ms >= start_ms - 400 and seg.start_ms <= end_ms + 400:
            norm_asr = _norm_text(seg.ja_text)
            if not norm_asr:
                continue
            if norm_sign in norm_asr or norm_asr in norm_sign:
                return True
            if difflib.SequenceMatcher(None, norm_sign, norm_asr).ratio() >= 0.52:
                return True
    return False


def _detect_signs_on_frame(
    rgb_frame: Any,
    start_ms: int,
    end_ms: int,
    asr_segments: list[SubtitleSegment],
    min_score: float,
    ocr_fn: Callable[[Any], list[tuple[list[list[float]], str, float]]] | None = None,
) -> tuple[str, float]:
    """Run ONNX OCR on one candidate plateau frame; return (joined_ja_sign_text, avg_score)."""
    frame_h = int(rgb_frame.shape[0])
    if ocr_fn is not None:
        detections = ocr_fn(rgb_frame)
    else:
        out = _get_rapidocr_engine()(rgb_frame)
        boxes = out.boxes if out.boxes is not None else []
        txts = out.txts or []
        scores = out.scores or []
        detections = list(zip(boxes, txts, scores))

    kept: list[tuple[float, str, float]] = []
    for box, raw_txt, score in detections:
        txt = str(raw_txt).strip()
        sc = float(score)
        if sc < min_score or not txt or not _JA_CHAR_RE.search(txt):
            continue
        ys = [ float(pt[1]) for pt in box ]
        cy_ratio = (sum(ys) / max(1, len(ys))) / max(1, frame_h)
        if is_burned_in_dialogue_duplicate(txt, cy_ratio, start_ms, end_ms, asr_segments):
            continue
        kept.append((min(ys), txt, sc))

    if not kept:
        return "", 0.0
    kept.sort(key=lambda x: x[0])
    joined = " / ".join(x[1] for x in kept)
    avg_sc = round(sum(x[2] for x in kept) / len(kept), 4)
    return joined, avg_sc


def merge_and_filter_watermarks(
    raw_signs: list[SignSegment],
    total_duration_ms: int,
) -> list[SignSegment]:
    """Merge consecutive identical sign plateaus and suppress persistent TV station watermarks."""
    if not raw_signs:
        return []

    merged: list[SignSegment] = [raw_signs[0]]
    for cur in raw_signs[1:]:
        prev = merged[-1]
        if (cur.start_ms - prev.end_ms) <= 450 and _text_similarity(prev.ja_text, cur.ja_text) >= 0.80:
            prev.end_ms = max(prev.end_ms, cur.end_ms)
            if len(cur.ja_text) > len(prev.ja_text):
                prev.ja_text = cur.ja_text
        else:
            merged.append(cur)

    # Suppress persistent station logos appearing >=4 disjoint times spanning >30% of video
    counts: dict[str, list[SignSegment]] = {}
    for s in merged:
        key = _norm_text(s.ja_text)
        counts.setdefault(key, []).append(s)

    watermark_keys = {
        k
        for k, occ in counts.items()
        if len(occ) >= 4
        and total_duration_ms > 0
        and (occ[-1].end_ms - occ[0].start_ms) >= 0.30 * total_duration_ms
    }

    cleaned = [s for s in merged if _norm_text(s.ja_text) not in watermark_keys]
    for idx, s in enumerate(cleaned, start=1):
        s.id = idx
    return cleaned


def _translate_signs_batch(
    signs: list[SignSegment],
    glossary: Glossary,
    cfg: PipelineConfig,
    dry_run: bool = False,
) -> tuple[int, int]:
    """Translate detected screen signs in batches of 15 with episode glossary injected."""
    pending = [s for s in signs if not s.zh_text.strip()]
    if not pending:
        return 0, 0

    if dry_run or not cfg.llm.api_key:
        for s in pending:
            s.zh_text = f"【{s.ja_text}】"
        return 0, 0

    glossary_block = format_glossary_prompt(glossary)
    system_prompt = (
        "你是日本动画字幕组画面字（标题卡/地名标牌/手机短信/黑板文字）精翻专家。"
        "请参照本集角色与专名术语表，将画面日文简洁准确地译为中文（如标题卡保留「第X话 …」格调，短信保持自然口语，地名采用词表定译）。"
        '严格返回 JSON：{"items": [{"id": 整数ID, "zh": "中文画面字译文"}]}，条数与 id 必须完全对应！'
    )

    client = OpenAICompatibleTranslator(cfg)
    p_tok_all = 0
    c_tok_all = 0
    try:
        for offset in range(0, len(pending), 15):
            chunk = pending[offset : offset + 15]
            payload = json.dumps([{"id": s.id, "ja": s.ja_text} for s in chunk], ensure_ascii=False)
            msgs = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"{glossary_block}\n\n【待译画面硬字】\n{payload}"},
            ]
            items, p_tok, c_tok = client.translate_messages(msgs)
            p_tok_all += p_tok
            c_tok_all += c_tok
            zh_by_id = {
                int(it["id"]): str(it.get("zh", "")).strip()
                for it in items
                if "id" in it and str(it.get("zh", "")).strip()
            }
            for s in chunk:
                s.zh_text = zh_by_id.get(s.id) or s.ja_text
    finally:
        client.close()

    return p_tok_all, c_tok_all


def run_stage3b_signs(
    input_path: Path,
    work_dir: Path,
    asr_segments: list[SubtitleSegment],
    glossary: Glossary,
    total_duration_ms: int,
    cfg: PipelineConfig,
    dry_run_translate: bool = False,
    ocr_fn: Callable[[Any], list[tuple[list[list[float]], str, float]]] | None = None,
) -> tuple[list[SignSegment], float, int, int]:
    """Run keyframe plateau detection + ONNX Japanese OCR + batch sign translation with JSONL checkpoint."""
    if not cfg.signs.enabled or not has_video_track(input_path):
        return [], 0.0, 0, 0

    signs_jsonl = work_dir / "03b_signs.jsonl"
    if signs_jsonl.exists() and signs_jsonl.stat().st_size > 0:
        rows, _ = ResilientJSONL.load(signs_jsonl)
        loaded = [SignSegment.from_dict(r) for r in rows]
        if loaded and all(s.zh_text.strip() for s in loaded):
            return loaded, 0.0, 0, 0

    t0 = time.perf_counter()
    plateaus = detect_visual_plateaus(
        input_path,
        sample_fps=cfg.signs.sample_fps,
        tile_diff_threshold=cfg.signs.tile_diff_threshold,
        min_hold_ms=cfg.signs.min_hold_ms,
        edge_density_min=cfg.signs.edge_density_min,
        refine_boundaries=cfg.signs.refine_boundaries,
    )

    raw_signs: list[SignSegment] = []
    for idx, pl in enumerate(plateaus, start=1):
        rgb = _extract_rgb_frame_at_ms(input_path, pl.rep_ms)
        if rgb is None:
            continue
        ja_txt, avg_sc = _detect_signs_on_frame(
            rgb,
            start_ms=pl.start_ms,
            end_ms=pl.end_ms,
            asr_segments=asr_segments,
            min_score=cfg.signs.ocr_min_score,
            ocr_fn=ocr_fn,
        )
        if ja_txt:
            raw_signs.append(
                SignSegment(
                    id=idx,
                    start_ms=pl.start_ms,
                    end_ms=pl.end_ms,
                    ja_text=ja_txt,
                    confidence=avg_sc,
                )
            )

    signs = merge_and_filter_watermarks(raw_signs, total_duration_ms=total_duration_ms)
    p_tok, c_tok = _translate_signs_batch(signs, glossary, cfg, dry_run=dry_run_translate)
    ResilientJSONL.write_all(signs_jsonl, [s.to_dict() for s in signs])
    elapsed_s = time.perf_counter() - t0
    return signs, round(elapsed_s, 2), p_tok, c_tok
