from __future__ import annotations

import shlex
import subprocess
import time
from pathlib import Path
from urllib.parse import urlparse

from anisubflow.config import PipelineConfig
from anisubflow.models import Glossary, ResilientJSONL, SubtitleSegment
from anisubflow.stages.s1_preprocess import compress_wav_to_flac


def parse_ssh_endpoint(ssh_target: str, default_port: int = 22) -> tuple[str, int]:
    """Parse `user@host`, `ssh://user@host:2202`, or `-p 2202 user@host` safely without leaking secrets."""
    raw = ssh_target.strip()
    if not raw:
        raise ValueError("Empty SSH target")
    if raw.startswith("ssh://"):
        parsed = urlparse(raw)
        user_host = f"{parsed.username}@{parsed.hostname}" if parsed.username else str(parsed.hostname)
        return user_host, parsed.port or default_port

    tokens = shlex.split(raw)
    port = default_port
    destination = ""
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        if tok == "ssh":
            i += 1
            continue
        if tok == "-p" and i + 1 < len(tokens):
            port = int(tokens[i + 1])
            i += 2
            continue
        if tok.startswith("-"):
            i += 1
            continue
        destination = tok
        i += 1
    if not destination:
        raise ValueError("Could not parse SSH destination host from remote specification")
    return destination, port


def _ssh_base_cmd(destination: str, port: int) -> list[str]:
    return [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=6",
        "-o",
        "ServerAliveInterval=15",
        "-o",
        "ServerAliveCountMax=6",
        "-p",
        str(port),
        destination,
    ]


def offload_asr_via_ssh(
    raw_wav: Path,
    local_work_dir: Path,
    job_id: str,
    cfg: PipelineConfig,
) -> tuple[list[SubtitleSegment], float]:
    """Stream compact 16kHz FLAC (~8 MB/ep) over SSH stdin, run Stage 1-2 on remote 24c/GPU worker, pull 02_asr.jsonl."""
    asr_jsonl = local_work_dir / "02_asr.jsonl"
    if asr_jsonl.exists() and asr_jsonl.stat().st_size > 0:
        rows, _ = ResilientJSONL.load(asr_jsonl)
        if rows:
            return [SubtitleSegment.from_dict(r) for r in rows], 0.0

    destination, port = parse_ssh_endpoint(cfg.remote.ssh_target, cfg.remote.ssh_port)
    flac_path = local_work_dir / "01_audio_16k.flac"
    if not flac_path.exists():
        compress_wav_to_flac(raw_wav, flac_path)

    remote_job_dir = f"{cfg.remote.remote_work_root.rstrip('/')}/{shlex.quote(job_id)}"
    remote_audio = f"{remote_job_dir}/01_audio_16k.flac"

    t0 = time.perf_counter()
    # 1. Stream compact FLAC over pure SSH stdin (works across bastion/jump hosts where sftp/scp is disabled)
    with flac_path.open("rb") as f_in:
        up = subprocess.run(
            [*_ssh_base_cmd(destination, port), f"mkdir -p {remote_job_dir} && cat > {remote_audio}"],
            stdin=f_in,
            capture_output=True,
            check=False,
        )
    if up.returncode != 0:
        err = up.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"Failed streaming audio to remote worker (exit {up.returncode}): {err}")

    # 2. Execute remote Stage 1-2 (`--stop-after s2`) and stream back 02_asr.jsonl via stdout marker
    sep_flag = "--no-separation" if cfg.separation.mode == "off" else f"--separation {shlex.quote(cfg.separation.mode)}"
    remote_cmd = (
        "export PATH=$HOME/.local/bin:/usr/local/bin:$HOME/anisubflow/.venv/bin:$PATH && "
        "export HF_HUB_DISABLE_XET=1 && "
        f"export HF_ENDPOINT={shlex.quote(cfg.compute.hf_endpoint)} && "
        f"{cfg.remote.remote_python} run {remote_audio} "
        f"--work-dir {remote_job_dir}/work "
        f"--model {shlex.quote(cfg.asr.model)} "
        f"{sep_flag} --stop-after s2 >/dev/null && "
        f"cat {remote_job_dir}/work/*/02_asr.jsonl"
    )
    run_proc = subprocess.run(
        [*_ssh_base_cmd(destination, port), remote_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if run_proc.returncode != 0:
        raise RuntimeError(
            f"Remote worker ASR execution failed (exit {run_proc.returncode}): {run_proc.stderr.strip()}"
        )

    asr_jsonl.write_text(run_proc.stdout, encoding="utf-8")
    rows, _ = ResilientJSONL.load(asr_jsonl)
    elapsed_s = time.perf_counter() - t0
    return [SubtitleSegment.from_dict(r) for r in rows], elapsed_s


def offload_glossary_via_ssh(filename_or_title: str, cfg: PipelineConfig) -> Glossary | None:
    """Fallback when local host has no proxy to api.bgm.tv but remote worker does."""
    if not cfg.remote.ssh_target.strip():
        return None
    destination, port = parse_ssh_endpoint(cfg.remote.ssh_target, cfg.remote.ssh_port)
    bgm_arg = f"--bgm-id {int(cfg.glossary.bgm_subject_id)} " if cfg.glossary.bgm_subject_id else ""
    remote_cmd = (
        "export PATH=$HOME/.local/bin:/usr/local/bin:$HOME/anisubflow/.venv/bin:$PATH && "
        f"{cfg.remote.remote_python} glossary {bgm_arg}{shlex.quote(filename_or_title)}"
    )
    proc = subprocess.run(
        [*_ssh_base_cmd(destination, port), remote_cmd],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    import json

    return Glossary.from_dict(json.loads(proc.stdout))
