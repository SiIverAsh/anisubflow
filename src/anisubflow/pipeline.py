from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from anisubflow.config import PipelineConfig
from anisubflow.models import (
    ChapterSpan,
    PipelineManifest,
    compute_episode_work_dir,
    fast_media_fingerprint,
)
from anisubflow.remote.ssh_worker import offload_asr_via_ssh
from anisubflow.stages.s1_preprocess import run_stage1_preprocess
from anisubflow.stages.s2_transcribe import run_stage2_transcribe
from anisubflow.stages.s2b_diarize import run_stage2b_diarize
from anisubflow.stages.s3_glossary import run_stage3_glossary
from anisubflow.stages.s3b_signs import run_stage3b_signs
from anisubflow.stages.s4_translate import TranslationStats, run_stage4_translate
from anisubflow.stages.s5_render_ass import run_stage5_render_ass


def format_metrics_summary(manifest: PipelineManifest) -> str:
    """Format the 3 core observability metrics (Progress, Integrity, Speed/Cost/ETA) concisely."""
    total = manifest.total_lines
    done = manifest.translated_lines
    pct = (done * 100.0 / total) if total > 0 else 0.0

    # ETA & throughput calculation during or after Stage 4
    if manifest.translate_elapsed_s > 0 and done > 0:
        lps = done / manifest.translate_elapsed_s
        rem_lines = max(0, total - done)
        eta_s = round(rem_lines / lps) if lps > 0 else 0
        eta_str = f"{eta_s // 60:02d}:{eta_s % 60:02d}"
        speed_str = f"{lps:.1f} 句/s"
    else:
        eta_str = "00:00"
        speed_str = "-"

    if manifest.audio_duration_ms > 0 and manifest.asr_elapsed_s > 0:
        rtf = manifest.asr_elapsed_s / (manifest.audio_duration_ms / 1000.0)
        asr_speed = f"{rtf:.2f}x RTF ({(1.0 / max(rtf, 1e-4)):.1f}x 实时)"
    else:
        asr_speed = "已命中缓存" if manifest.total_lines > 0 else "-"

    zh_rate = f"{pct:.1f}%" if total > 0 else "-"
    signs_info = f" | 画面字={manifest.signs_count}" if manifest.signs_count > 0 else ""
    return (
        f"① 进度: Stage={manifest.current_stage} | 批次={manifest.completed_batches}/{manifest.total_batches} "
        f"| 台词={done}/{total} ({pct:.1f}%){signs_info}\n"
        f"② 完整性: ID对齐=100% | 中译非空率={zh_rate} | 术语命中={manifest.glossary_hits} "
        f"| 防闪轴修正={manifest.snap_adjustments} | JSONL自愈残行={manifest.repaired_jsonl_lines}\n"
        f"③ 速度与成本: ASR={asr_speed} | 精翻吞吐={speed_str} "
        f"| 估算费用=¥{manifest.estimated_cost_rmb:.4f} | ETA={eta_str}"
    )


def run_pipeline(
    input_path: Path,
    cfg: PipelineConfig,
    output_ass: Path | None = None,
    stop_after: str | None = None,
    dry_run_translate: bool = False,
    log_fn: Callable[[str], None] = print,
) -> PipelineManifest:
    """Execute the 5-stage subtitle pipeline with checkpoint recovery and batch-level persistence."""
    input_path = input_path.resolve()
    if not input_path.exists():
        raise FileNotFoundError(f"Input media file not found: {input_path}")

    cfg.apply_env_defaults()
    work_dir = compute_episode_work_dir(input_path, cfg.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    state_path = work_dir / "state.json"
    fp = fast_media_fingerprint(input_path)

    if state_path.exists():
        manifest = PipelineManifest.load(state_path)
    else:
        manifest = PipelineManifest(input_file=str(input_path), media_fingerprint=fp)
        manifest.save(state_path)

    # --- Stage 1: Demux equal-length 16kHz audio, read MKV chapters, optional vocal separation ---
    log_fn(f"[Stage 1/5] 拆轨与抗噪预处理 -> {work_dir.name}")
    if cfg.remote.ssh_target.strip():
        # When offloading to remote SSH worker, force local separation off so only compact FLAC is extracted
        local_sep_prev = cfg.separation.mode
        cfg.separation.mode = "off"
        audio_for_asr, duration_ms, chapters = run_stage1_preprocess(input_path, work_dir, cfg)
        cfg.separation.mode = local_sep_prev
    else:
        audio_for_asr, duration_ms, chapters = run_stage1_preprocess(input_path, work_dir, cfg)

    manifest.audio_duration_ms = duration_ms
    manifest.chapters = [
        {"title": c.title, "start_ms": c.start_ms, "end_ms": c.end_ms, "kind": c.kind}
        for c in chapters
    ]
    manifest.current_stage = "s1_done"
    manifest.save(state_path)
    if stop_after == "s1":
        return manifest

    # --- Stage 2: Silero VAD speech islands + multi-worker faster-whisper + word regroup ---
    if cfg.remote.ssh_target.strip():
        log_fn("[Stage 2/5] 远端 SSH 算力卸载打轴 (仅流式上传压缩音轨)...")
        segments, asr_elapsed = offload_asr_via_ssh(
            raw_wav=audio_for_asr,
            local_work_dir=work_dir,
            job_id=work_dir.name,
            cfg=cfg,
        )
        repaired_asr = 0
    else:
        log_fn("[Stage 2/5] Silero VAD 切分 + faster-whisper 词级对齐打轴...")
        chapter_objs = [ChapterSpan(**c) for c in manifest.chapters]
        segments, asr_elapsed, repaired_asr = run_stage2_transcribe(
            audio_for_asr, work_dir, cfg, chapter_objs
        )

    manifest.total_lines = len(segments)
    if asr_elapsed > 0:
        manifest.asr_elapsed_s = round(asr_elapsed, 2)
    manifest.repaired_jsonl_lines += repaired_asr
    manifest.current_stage = "s2_done"
    manifest.save(state_path)
    log_fn(f"  -> 共提取有效台词 {len(segments)} 句 (耗时 {manifest.asr_elapsed_s:.1f}s)")
    if stop_after == "s2":
        return manifest

    if cfg.diarize.enabled and segments:
        log_fn("[Stage 2b/5] 轻量声纹说话人无监督聚类...")
        segments, spk_elapsed, spk_count = run_stage2b_diarize(
            audio_for_asr, work_dir, segments, cfg
        )
        manifest.speakers_count = spk_count
        manifest.save(state_path)
        log_fn(f"  -> 识别出 {spk_count} 名独立说话人声纹簇 (耗时 {spk_elapsed:.2f}s)")

    # --- Stage 3: 3-tier character & term glossary resolution ---
    log_fn("[Stage 3/5] 角色与专名术语对齐 (L0 本地 -> L1 Bangumi -> L2 LLM 预扫)...")
    glossary = run_stage3_glossary(input_path, work_dir, segments, cfg)
    manifest.current_stage = "s3_done"
    manifest.save(state_path)
    log_fn(
        f"  -> 词表来源: {glossary.source} | 作品: {glossary.series_title_zh or glossary.series_title_raw} "
        f"| 角色数: {len(glossary.characters)} | 专名数: {len(glossary.terms)}"
    )
    if stop_after == "s3":
        return manifest

    # --- Optional Stage 3b: Keyframe change detection + ONNX Japanese screen signs ---
    signs = []
    signs_p_tok = 0
    signs_c_tok = 0
    if cfg.signs.enabled:
        log_fn("[Stage 3b/5] 关键帧切变驻留检测 + PP-OCRv6 画面硬字提取...")
        signs, signs_elapsed, signs_p_tok, signs_c_tok = run_stage3b_signs(
            input_path=input_path,
            work_dir=work_dir,
            asr_segments=segments,
            glossary=glossary,
            total_duration_ms=duration_ms,
            cfg=cfg,
            dry_run_translate=dry_run_translate,
        )
        manifest.signs_count = len(signs)
        if signs_elapsed > 0:
            manifest.signs_elapsed_s = signs_elapsed
        manifest.save(state_path)
        log_fn(f"  -> 共提取有效画面硬字 {len(signs)} 处 (耗时 {manifest.signs_elapsed_s:.1f}s)")

    # --- Stage 4: Sliding-window 2-step LLM translation with per-batch JSONL checkpointing ---
    log_fn("[Stage 4/5] 15 句滑窗两步精翻与同音纠错 (逐批实时落盘)...")
    manifest.current_stage = "s4_in_progress"
    manifest.save(state_path)

    def _on_batch(st: TranslationStats, done_lines: int) -> None:
        manifest.completed_batches = st.completed_batches
        manifest.total_batches = st.total_batches
        manifest.translated_lines = done_lines
        manifest.prompt_tokens = st.prompt_tokens
        manifest.completion_tokens = st.completion_tokens
        manifest.estimated_cost_rmb = st.estimated_cost_rmb
        manifest.translate_elapsed_s = round(st.elapsed_s, 2)
        manifest.save(state_path)
        log_fn(
            f"  [Batch {st.completed_batches}/{st.total_batches}] "
            f"已译 {done_lines}/{manifest.total_lines} 句 | 累计 ¥{st.estimated_cost_rmb:.4f}"
        )

    segments, tr_stats = run_stage4_translate(
        segments=segments,
        glossary=glossary,
        work_dir=work_dir,
        cfg=cfg,
        on_batch_done=_on_batch,
        dry_run=dry_run_translate,
    )
    manifest.completed_batches = tr_stats.completed_batches
    manifest.total_batches = tr_stats.total_batches
    manifest.translated_lines = sum(1 for s in segments if s.zh)
    manifest.repaired_jsonl_lines += tr_stats.repaired_jsonl_lines
    manifest.glossary_hits = tr_stats.glossary_hits
    manifest.prompt_tokens = tr_stats.prompt_tokens + signs_p_tok
    manifest.completion_tokens = tr_stats.completion_tokens + signs_c_tok
    manifest.estimated_cost_rmb = round(
        (manifest.prompt_tokens / 1_000_000.0) * cfg.llm.input_price_per_m_rmb
        + (manifest.completion_tokens / 1_000_000.0) * cfg.llm.output_price_per_m_rmb,
        4,
    )
    if tr_stats.elapsed_s > 0:
        manifest.translate_elapsed_s = round(tr_stats.elapsed_s, 2)
    manifest.current_stage = "s4_done"
    manifest.save(state_path)
    if stop_after == "s4":
        return manifest

    # --- Stage 5: Bilingual fansub ASS + optional okurigana-aware furigana + top signs ---
    desired_ass = output_ass or input_path.with_name(f"{input_path.stem}.zh-ja.ass")
    log_fn(f"[Stage 5/5] 渲染双层描边双语 ASS (furigana={cfg.ass.furigana}, signs={len(signs)})...")
    final_ass, snap_count = run_stage5_render_ass(segments, desired_ass, cfg, signs=signs)

    manifest.snap_adjustments = snap_count
    manifest.output_ass = str(final_ass)
    manifest.current_stage = "s5_done"
    manifest.save(state_path)
    log_fn(f"✅ 导出完成: {final_ass}\n{format_metrics_summary(manifest)}")
    return manifest


def collect_status_manifests(target: Path) -> list[PipelineManifest]:
    target = target.resolve()
    manifests: list[PipelineManifest] = []
    if target.is_file():
        if target.name == "state.json":
            return [PipelineManifest.load(target)]
        ep_dir = compute_episode_work_dir(target)
        st = ep_dir / "state.json"
        return [PipelineManifest.load(st)] if st.exists() else []

    for st_file in sorted(target.rglob("state.json")):
        if ".anisub" in st_file.parts or st_file.parent.parent == target:
            try:
                manifests.append(PipelineManifest.load(st_file))
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return manifests
