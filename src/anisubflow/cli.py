from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from anisubflow.config import PipelineConfig
from anisubflow.eval import evaluate_subtitles
from anisubflow.pipeline import collect_status_manifests, run_pipeline
from anisubflow.stages.s3_glossary import fetch_bangumi_glossary, parse_anime_filename


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="anisub",
        description="anisub-flow: 生肉番剧全自动双语 ASS 字幕与角色术语对齐管线",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # --- `anisub run` ---
    p_run = sub.add_parser("run", help="执行五阶段番剧双语字幕生成管线（自动断点续跑）")
    p_run.add_argument("input", type=Path, help="输入生肉视频 (.mkv/.mp4) 或音频文件路径")
    p_run.add_argument("-o", "--output", type=Path, default=None, help="指定输出 .ass 路径")
    p_run.add_argument("--config", type=Path, default=None, help="可选 TOML 配置文件路径")
    p_run.add_argument("--work-dir", type=Path, default=None, help="自定义断点缓存根目录 (默认 .anisub/)")
    p_run.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="推理设备")
    p_run.add_argument("--cpu-threads", type=int, default=0, help="CPU 总线程数 (0=自动吃满全核)")
    p_run.add_argument("--model", default=None, help="Whisper 模型名或本地路径")
    p_run.add_argument(
        "--separation",
        choices=["off", "auto", "mdx-onnx", "htdemucs", "roformer"],
        default="off",
        help="人声分离档位 (默认 off 秒级直通；BGM 激烈番推荐 mdx-onnx / htdemucs / roformer)",
    )
    p_run.add_argument("--no-separation", action="store_true", help="显式关闭人声分离")
    p_run.add_argument("--skip-op-ed", action="store_true", help="跳过章节标记为 OP/ED 的区间")
    p_run.add_argument("--bgm-id", type=int, default=None, help="手动指定 Bangumi 条目 Subject ID")
    p_run.add_argument("--proxy", default=None, help="HTTP/SOCKS5 代理地址 (用于访问 api.bgm.tv)")
    p_run.add_argument("--furigana", action="store_true", help="开启日文汉字振假名注音")
    p_run.add_argument(
        "--furigana-mode",
        choices=["inline", "ruby"],
        default="inline",
        help="振假名排版模式: inline (高兼容行内小字) | ruby (悬浮顶注)",
    )
    p_run.add_argument("--signs", action="store_true", help="开启关键帧切变检测 + ONNX 日语画面硬字顶部轴")
    p_run.add_argument("--no-bilingual-signs", action="store_true", help="顶部画面字仅输出中文译文")
    p_run.add_argument("--diarize", action="store_true", help="开启轻量声纹聚类标记说话人切换 (S1/S2)")
    p_run.add_argument("--remote", default=None, help="远端 SSH 算力节点 (仅上传 ~8MB 压缩音轨跑 Stage 1-2)")
    p_run.add_argument("--remote-port", type=int, default=None, help="远端 SSH 端口")
    p_run.add_argument(
        "--stop-after",
        choices=["s1", "s2", "s3", "s4"],
        default=None,
        help="运行完指定阶段后停机（便于分阶段调试或远端卸载）",
    )
    p_run.add_argument("--dry-run-translate", action="store_true", help="跳过真实 LLM 请求，生成占位中文验收时间轴与振假名")
    p_run.add_argument("--overwrite", action="store_true", help="允许覆盖同名已有 .ass 字幕（绝不覆盖原视频）")

    # --- `anisub status` ---
    p_st = sub.add_parser("status", help="查看单集或追番目录的三大核心指标（进度、完整性、速度与ETA）")
    p_st.add_argument("target", type=Path, nargs="?", default=Path("."), help="视频文件或目录路径")

    # --- `anisub glossary` ---
    p_gl = sub.add_parser("glossary", help="单独测试文件名解析与 Bangumi 角色词表拉取")
    p_gl.add_argument("target", help="番剧文件名或搜索关键词")
    p_gl.add_argument("--bgm-id", type=int, default=None, help="指定 Bangumi Subject ID")
    p_gl.add_argument("--proxy", default=None, help="HTTP/SOCKS5 代理地址")
    p_gl.add_argument("-o", "--output", type=Path, default=None, help="保存词表 JSON 路径")

    # --- `anisub benchmark` ---
    p_bm = sub.add_parser("benchmark", help="对照人工 Ground-Truth 字幕计算召回率、准确率与起止毫秒偏差")
    p_bm.add_argument("pred", type=Path, help="预测产出的 .ass / .jsonl / .srt 字幕路径")
    p_bm.add_argument("ref", type=Path, help="人工参考 .vtt / .srt / .ass 字幕路径")
    p_bm.add_argument("--name", default="", help="样本显示名称")
    p_bm.add_argument("--json", action="store_true", help="以 JSON 格式输出指标")

    # --- `anisub watch` ---
    p_wt = sub.add_parser("watch", help="监听 Ani-RSS / qBittorrent 追番目录自动生成外挂双语 .ass")
    p_wt.add_argument("dir", type=Path, help="要监听的追番下载目录路径")
    p_wt.add_argument("--once", action="store_true", help="单次扫描并处理完当前已就绪新番后退出（适合下载完成回调钩子）")
    p_wt.add_argument("--interval", type=float, default=15.0, help="常驻轮询间隔秒数 (默认 15s)")
    p_wt.add_argument("--settle-seconds", type=float, default=10.0, help="文件大小稳定静默秒数，防半截抢跑 (默认 10s)")
    p_wt.add_argument("--max-retries", type=int, default=3, help="单集断网报错最大重试次数 (默认 3)")
    p_wt.add_argument("--model", default=None, help="Whisper 模型名或路径")
    p_wt.add_argument("--furigana", action="store_true", help="开启日文汉字振假名注音")
    p_wt.add_argument("--signs", action="store_true", help="开启关键帧画面硬字顶部注释轴")
    p_wt.add_argument("--diarize", action="store_true", help="开启轻量声纹说话人聚类")
    p_wt.add_argument("--skip-op-ed", action="store_true", help="跳过章节标记为 OP/ED 的区间")
    p_wt.add_argument("--remote", default=None, help="远端 SSH 算力卸载节点")
    p_wt.add_argument("--remote-port", type=int, default=None, help="远端 SSH 端口")
    p_wt.add_argument("--dry-run-translate", action="store_true", help="跳过真实 LLM 请求，生成占位中文用于联调验收")
    p_wt.add_argument("--overwrite", action="store_true", help="即使已有外挂字幕也重新生成")

    return parser


def _cmd_run(args: argparse.Namespace) -> int:
    cfg = PipelineConfig.from_toml(args.config) if args.config else PipelineConfig()
    cfg.compute.device = args.device
    if args.cpu_threads > 0:
        cfg.compute.cpu_threads = args.cpu_threads
    if args.model:
        cfg.asr.model = args.model
    cfg.separation.mode = "off" if args.no_separation else args.separation
    cfg.separation.skip_op_ed = bool(args.skip_op_ed)
    if args.bgm_id is not None:
        cfg.glossary.bgm_subject_id = args.bgm_id
    if args.proxy:
        cfg.glossary.proxy = args.proxy
    cfg.ass.furigana = bool(args.furigana)
    cfg.ass.furigana_mode = args.furigana_mode
    cfg.signs.enabled = bool(args.signs)
    cfg.signs.bilingual_signs = not bool(args.no_bilingual_signs)
    cfg.diarize.enabled = bool(args.diarize)
    if args.remote:
        cfg.remote.ssh_target = args.remote
    if args.remote_port is not None:
        cfg.remote.ssh_port = args.remote_port
    cfg.work_dir = args.work_dir
    cfg.overwrite_output = bool(args.overwrite)

    run_pipeline(
        input_path=args.input,
        cfg=cfg,
        output_ass=args.output,
        stop_after=args.stop_after,
        dry_run_translate=bool(args.dry_run_translate),
    )
    return 0


def _cmd_status(args: argparse.Namespace) -> int:
    manifests = collect_status_manifests(args.target)
    if not manifests:
        print("未发现任何 .anisub 断点任务记录。")
        return 0

    header = (
        f"{'文件':<34} | {'阶段':<13} | {'批次':<9} | {'台词进度':<14} "
        f"| {'术语/闪轴':<9} | {'费用(¥)':<8} | {'更新时间'}"
    )
    print(header)
    print("-" * len(header))
    for m in manifests:
        name = Path(m.input_file).name[:34]
        pct = f"{(m.translated_lines * 100.0 / m.total_lines):.0f}%" if m.total_lines else "0%"
        prog = f"{m.translated_lines}/{m.total_lines} ({pct})"
        bat = f"{m.completed_batches}/{m.total_batches}"
        qual = f"{m.glossary_hits}/{m.snap_adjustments}"
        print(
            f"{name:<34} | {m.current_stage:<13} | {bat:<9} | {prog:<14} "
            f"| {qual:<9} | {m.estimated_cost_rmb:<8.4f} | {m.updated_at}"
        )
    return 0


def _cmd_glossary(args: argparse.Namespace) -> int:
    cfg = PipelineConfig()
    if args.bgm_id is not None:
        cfg.glossary.bgm_subject_id = args.bgm_id
    if args.proxy:
        cfg.glossary.proxy = args.proxy
    cfg.apply_env_defaults()

    raw_title, search_kw = parse_anime_filename(Path(args.target))
    glossary = fetch_bangumi_glossary(search_kw, cfg, raw_title=raw_title)
    if glossary is None:
        print(f"未在 Bangumi 检索到「{search_kw}」（可检查网络代理或传入 --bgm-id）。", file=sys.stderr)
        return 1

    if args.output:
        glossary.save(args.output)
        print(f"词表已保存至: {args.output}")
    else:
        print(json.dumps(glossary.to_dict(), ensure_ascii=False, indent=2))
    return 0


def _cmd_watch(args: argparse.Namespace) -> int:
    from anisubflow.watch import DirectoryWatcher

    cfg = PipelineConfig()
    if args.model:
        cfg.asr.model = args.model
    cfg.ass.furigana = bool(args.furigana)
    cfg.signs.enabled = bool(args.signs)
    cfg.diarize.enabled = bool(args.diarize)
    cfg.separation.skip_op_ed = bool(args.skip_op_ed)
    if args.remote:
        cfg.remote.ssh_target = args.remote
    if args.remote_port is not None:
        cfg.remote.ssh_port = args.remote_port
    cfg.overwrite_output = bool(args.overwrite)

    watcher = DirectoryWatcher(
        watch_dir=args.dir,
        cfg=cfg,
        settle_seconds=args.settle_seconds,
        max_retries=args.max_retries,
        dry_run_translate=bool(args.dry_run_translate),
    )
    if args.once:
        watcher.scan_and_process_once(wait_for_settle_in_once_mode=True)
    else:
        watcher.serve(poll_interval_s=args.interval)
    return 0


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "status":
        return _cmd_status(args)
    if args.command == "glossary":
        return _cmd_glossary(args)
    if args.command == "benchmark":
        rep = evaluate_subtitles(args.pred, args.ref, sample_name=args.name)
        if args.json:
            print(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(
                f"[{rep.sample_name}] Ref={rep.ref_lines} | Pred={rep.pred_lines} "
                f"| Recall={rep.recall_pct}% | Precision={rep.precision_pct}% "
                f"| MedΔStart={rep.median_start_err_ms}ms | MedΔEnd={rep.median_end_err_ms}ms "
                f"| ZH≤20字={rep.zh_concise_le20_pct}%"
            )
        return 0
    if args.command == "watch":
        return _cmd_watch(args)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
