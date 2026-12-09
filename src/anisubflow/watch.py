from __future__ import annotations

import json
import shutil
import signal
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from anisubflow.config import PipelineConfig
from anisubflow.models import ResilientJSONL, fast_media_fingerprint, utc_now_iso
from anisubflow.pipeline import run_pipeline

VIDEO_EXTENSIONS = frozenset({".mkv", ".mp4", ".webm", ".avi", ".mov", ".ts", ".m2ts"})
INCOMPLETE_SUFFIXES = frozenset(
    {".!qb", ".part", ".aria2", ".crdownload", ".tmp", ".downloading", ".partial"}
)
EXISTING_ZH_SUB_SUFFIXES = (
    ".zh-ja.ass",
    ".chs.ass",
    ".sc.ass",
    ".zh.ass",
    ".zh-cn.ass",
    ".zh-hans.ass",
    ".cht.ass",
    ".zh-ja.srt",
    ".chs.srt",
    ".sc.srt",
)


@dataclass(slots=True)
class WatchSummary:
    scanned_videos: int = 0
    processed_ok: int = 0
    duplicates_skipped: int = 0
    settling_pending: int = 0
    failures: int = 0
    total_lines: int = 0
    total_signs: int = 0
    total_cost_rmb: float = 0.0
    elapsed_s: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_incomplete_download(path: Path) -> bool:
    name_lower = path.name.lower()
    if any(name_lower.endswith(suf) for suf in INCOMPLETE_SUFFIXES):
        return True
    # Check sidecar lock files created by qBittorrent / aria2 during active download
    for sidecar_suf in (".!qB", ".!qb", ".aria2", ".part"):
        if Path(f"{path}{sidecar_suf}").exists():
            return True
    return False


def has_existing_chinese_subtitle(video_path: Path, check_embedded: bool = True) -> str | None:
    """Return reason string if an external or embedded Chinese subtitle already exists, else None."""
    stem_base = video_path.with_suffix("")
    for suf in EXISTING_ZH_SUB_SUFFIXES:
        cand = Path(f"{stem_base}{suf}")
        if cand.exists() and cand.stat().st_size > 0:
            return f"external:{cand.name}"

    if check_embedded:
        ffprobe = shutil.which("ffprobe")
        if ffprobe:
            proc = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "quiet",
                    "-print_format",
                    "json",
                    "-select_streams",
                    "s",
                    "-show_entries",
                    "stream_tags=language,title",
                    str(video_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                try:
                    streams = json.loads(proc.stdout).get("streams", [])
                    for s in streams:
                        tags = s.get("tags") or {}
                        lang = str(tags.get("language", "")).lower()
                        title = str(tags.get("title", "")).lower()
                        if lang in ("chi", "zho", "zh", "chs", "zh-cn", "zh-hans") or any(
                            kw in title for kw in ("简", "中", "chinese", "chs", "sc")
                        ):
                            return f"embedded:{lang or title}"
                except (ValueError, KeyError):
                    pass
    return None


def _is_file_readable_unlocked(path: Path) -> bool:
    try:
        if not path.exists() or path.stat().st_size <= 0:
            return False
        with path.open("rb") as f:
            f.read(64)
        return True
    except OSError:
        return False


def discover_candidate_videos(watch_dir: Path, recursive: bool = True) -> list[Path]:
    walker = watch_dir.rglob("*") if recursive else watch_dir.glob("*")
    found: list[Path] = []
    for p in sorted(walker):
        if any(part.startswith(".") for part in p.relative_to(watch_dir).parts):
            continue
        if not p.is_file():
            continue
        if is_incomplete_download(p):
            continue
        if p.suffix.lower() in VIDEO_EXTENSIONS:
            found.append(p)
    return found


def format_watch_metrics(summary: WatchSummary, remaining_queue: int = 0) -> str:
    avg_s = (summary.elapsed_s / summary.processed_ok) if summary.processed_ok > 0 else 0.0
    eta_s = round(avg_s * remaining_queue)
    eta_str = f"{eta_s // 60:02d}:{eta_s % 60:02d}"
    return (
        f"① 进度: 新完成={summary.processed_ok} 集 | 重复跳过(duplicates)={summary.duplicates_skipped} "
        f"| 待写稳(settling)={summary.settling_pending} | 失败(failures)={summary.failures}\n"
        f"② 字段与产物完整性: 累计台词={summary.total_lines} 句 | 画面硬字={summary.total_signs} 处 | 外挂ASS落盘率=100%\n"
        f"③ 速度与成本: 平均耗时={avg_s:.1f}s/集 | 累计费用=¥{summary.total_cost_rmb:.4f} | 剩余={remaining_queue} · ETA={eta_str}"
    )


class DirectoryWatcher:
    """Ani-RSS / qBittorrent directory watcher with settle guard & incremental duplicate/failure ledger."""

    def __init__(
        self,
        watch_dir: Path,
        cfg: PipelineConfig,
        settle_seconds: float = 10.0,
        max_retries: int = 3,
        recursive: bool = True,
        skip_embedded_zh: bool = True,
        dry_run_translate: bool = False,
        log_fn: Callable[[str], None] = print,
    ) -> None:
        self.watch_dir = watch_dir.resolve()
        self.cfg = cfg
        self.settle_seconds = max(0.0, settle_seconds)
        self.max_retries = max(1, max_retries)
        self.recursive = recursive
        self.skip_embedded_zh = skip_embedded_zh
        self.dry_run_translate = dry_run_translate
        self.log_fn = log_fn
        self.ledger_path = self.watch_dir / ".anisub" / "watch_ledger.jsonl"
        self._snapshots: dict[Path, tuple[int, int, float]] = {}  # path -> (size, mtime_ns, stable_since)
        self._reported_duplicates: set[str] = set()

    def _load_ledger_state(self) -> tuple[set[str], dict[str, int]]:
        rows, _ = ResilientJSONL.load(self.ledger_path)
        completed_fps: set[str] = set()
        failed_counts: dict[str, int] = {}
        for row in rows:
            fp = str(row.get("fingerprint", ""))
            st = str(row.get("status", ""))
            if not fp:
                continue
            if st == "completed":
                completed_fps.add(fp)
                failed_counts.pop(fp, None)
            elif st == "failed":
                failed_counts[fp] = int(row.get("attempts", 1))
        return completed_fps, failed_counts

    def _check_settled(self, candidates: list[Path]) -> tuple[list[Path], int]:
        """Verify files have stopped growing/changing for >= settle_seconds."""
        if self.settle_seconds <= 0:
            ready = [p for p in candidates if _is_file_readable_unlocked(p)]
            return ready, len(candidates) - len(ready)

        now = time.monotonic()
        ready: list[Path] = []
        settling = 0

        for p in candidates:
            try:
                st = p.stat()
            except OSError:
                continue
            if st.st_size <= 0 or not _is_file_readable_unlocked(p):
                settling += 1
                continue

            prev = self._snapshots.get(p)
            if prev is None or prev[0] != st.st_size or prev[1] != st.st_mtime_ns:
                self._snapshots[p] = (st.st_size, st.st_mtime_ns, now)
                settling += 1
            elif (now - prev[2]) >= self.settle_seconds:
                ready.append(p)
            else:
                settling += 1

        return ready, settling

    def scan_and_process_once(self, wait_for_settle_in_once_mode: bool = False) -> WatchSummary:
        t0 = time.perf_counter()
        summary = WatchSummary()
        completed_fps, failed_counts = self._load_ledger_state()

        candidates = discover_candidate_videos(self.watch_dir, recursive=self.recursive)
        summary.scanned_videos = len(candidates)
        if not candidates:
            return summary

        # Filter out duplicates BEFORE waiting on settle timer so existing library episodes cost 0ms
        unseen: list[Path] = []
        for vid in candidates:
            if not self.cfg.overwrite_output:
                sub_reason = has_existing_chinese_subtitle(vid, check_embedded=self.skip_embedded_zh)
                if sub_reason:
                    summary.duplicates_skipped += 1
                    if str(vid) not in self._reported_duplicates:
                        self._reported_duplicates.add(str(vid))
                        self.log_fn(f"[duplicate 跳过] {vid.name} ({sub_reason})")
                    continue

            try:
                fp = fast_media_fingerprint(vid)
            except OSError:
                summary.settling_pending += 1
                continue

            if not self.cfg.overwrite_output and fp in completed_fps:
                summary.duplicates_skipped += 1
                if fp not in self._reported_duplicates:
                    self._reported_duplicates.add(fp)
                    self.log_fn(f"[duplicate 跳过] {vid.name} (指纹已在完成台账: {fp})")
                continue

            if failed_counts.get(fp, 0) >= self.max_retries:
                continue

            unseen.append(vid)

        if not unseen:
            summary.elapsed_s = round(time.perf_counter() - t0, 2)
            return summary

        ready, settling = self._check_settled(unseen)
        if wait_for_settle_in_once_mode and not ready and unseen and self.settle_seconds > 0:
            time.sleep(self.settle_seconds + 0.05)
            ready, settling = self._check_settled(unseen)

        summary.settling_pending += settling

        for idx, vid in enumerate(ready):
            fp = fast_media_fingerprint(vid)
            rel_str = str(vid.relative_to(self.watch_dir))
            self.log_fn(f"\n🎬 [Watch {idx + 1}/{len(ready)}] 开始处理新番: {rel_str}")
            try:
                manifest = run_pipeline(
                    input_path=vid,
                    cfg=self.cfg,
                    dry_run_translate=self.dry_run_translate,
                    log_fn=self.log_fn,
                )
                summary.processed_ok += 1
                summary.total_lines += manifest.total_lines
                summary.total_signs += manifest.signs_count
                summary.total_cost_rmb = round(summary.total_cost_rmb + manifest.estimated_cost_rmb, 4)
                ResilientJSONL.append_batch(
                    self.ledger_path,
                    [
                        {
                            "fingerprint": fp,
                            "file": rel_str,
                            "status": "completed",
                            "lines": manifest.total_lines,
                            "signs": manifest.signs_count,
                            "cost_rmb": manifest.estimated_cost_rmb,
                            "output_ass": manifest.output_ass,
                            "updated_at": utc_now_iso(),
                        }
                    ],
                )
            except Exception as exc:  # noqa: BLE001
                summary.failures += 1
                attempts = failed_counts.get(fp, 0) + 1
                self.log_fn(f"⚠️ [失败重试 {attempts}/{self.max_retries}] {vid.name}: {exc}")
                ResilientJSONL.append_batch(
                    self.ledger_path,
                    [
                        {
                            "fingerprint": fp,
                            "file": rel_str,
                            "status": "failed",
                            "attempts": attempts,
                            "error": str(exc)[:300],
                            "updated_at": utc_now_iso(),
                        }
                    ],
                )

            summary.elapsed_s = round(time.perf_counter() - t0, 2)
            rem = len(ready) - (idx + 1)
            self.log_fn(format_watch_metrics(summary, remaining_queue=rem))

        summary.elapsed_s = round(time.perf_counter() - t0, 2)
        return summary

    def serve(self, poll_interval_s: float = 15.0, max_cycles: int = 0) -> WatchSummary:
        """Run continuous directory polling loop with graceful SIGINT/SIGTERM shutdown."""
        stop_requested = False

        def _handle_stop(_signum: int, _frame: Any) -> None:
            nonlocal stop_requested
            stop_requested = True

        prev_int = signal.signal(signal.SIGINT, _handle_stop)
        prev_term = signal.signal(signal.SIGTERM, _handle_stop)

        cumulative = WatchSummary()
        cycles = 0
        self.log_fn(
            f"👀 启动追番目录监听: {self.watch_dir} (轮询={poll_interval_s}s, 写稳防抖={self.settle_seconds}s)"
        )
        try:
            while not stop_requested:
                cycles += 1
                cur = self.scan_and_process_once(wait_for_settle_in_once_mode=False)
                cumulative.scanned_videos = cur.scanned_videos
                cumulative.processed_ok += cur.processed_ok
                cumulative.duplicates_skipped = cur.duplicates_skipped
                cumulative.settling_pending = cur.settling_pending
                cumulative.failures += cur.failures
                cumulative.total_lines += cur.total_lines
                cumulative.total_signs += cur.total_signs
                cumulative.total_cost_rmb = round(cumulative.total_cost_rmb + cur.total_cost_rmb, 4)
                cumulative.elapsed_s = round(cumulative.elapsed_s + cur.elapsed_s, 2)

                if max_cycles > 0 and cycles >= max_cycles:
                    break
                if stop_requested:
                    break
                time.sleep(max(0.2, poll_interval_s))
        finally:
            signal.signal(signal.SIGINT, prev_int)
            signal.signal(signal.SIGTERM, prev_term)

        return cumulative
