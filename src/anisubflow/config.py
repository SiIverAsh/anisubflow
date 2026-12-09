from __future__ import annotations

import os
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path


def detect_cuda_available() -> bool:
    try:
        import ctranslate2  # type: ignore[import-not-found]

        if ctranslate2.get_cuda_device_count() > 0:
            return True
    except (ImportError, RuntimeError, AttributeError, OSError):
        pass
    try:
        import torch  # type: ignore[import-not-found]

        return bool(torch.cuda.is_available())
    except (ImportError, RuntimeError, AttributeError, OSError):
        return False


def resolve_compute_plan(
    device_pref: str = "auto",
    cpu_count: int | None = None,
    compute_type_pref: str = "auto",
) -> tuple[str, str, int, int]:
    """Return (device, compute_type, asr_workers, threads_per_worker)."""
    cores = max(1, cpu_count or os.cpu_count() or 4)
    if device_pref == "auto":
        device = "cuda" if detect_cuda_available() else "cpu"
    else:
        device = device_pref

    if compute_type_pref != "auto":
        compute_type = compute_type_pref
    else:
        compute_type = "float16" if device == "cuda" else "int8"

    if device == "cuda":
        return device, compute_type, 1, min(8, cores)

    if cores >= 16:
        workers = 2
        threads_per_worker = min(8, cores // 2)
    else:
        workers = 1
        threads_per_worker = min(8, max(1, cores))
    return device, compute_type, workers, threads_per_worker


def detect_proxy(explicit_proxy: str | None = None) -> str | None:
    if explicit_proxy:
        return explicit_proxy.strip()
    for env_key in ("ANISUB_PROXY", "HTTPS_PROXY", "https_proxy", "ALL_PROXY", "HTTP_PROXY", "http_proxy"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    sys_proxies = urllib.request.getproxies()
    for scheme in ("https", "http", "all"):
        if sys_proxies.get(scheme):
            return sys_proxies[scheme]
    # Fast localhost proxy auto-discovery (Clash / Mihomo / v2rayN default HTTP ports)
    import socket

    for port in (7890, 7897, 10809):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.settimeout(0.05)
            if sock.connect_ex(("127.0.0.1", port)) == 0:
                return f"http://127.0.0.1:{port}"
    return None


@dataclass(slots=True)
class ComputeConfig:
    device: str = "auto"
    compute_type: str = "auto"
    cpu_threads: int = 0  # 0 = auto-detect all cores
    hf_endpoint: str = field(
        default_factory=lambda: os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    )


@dataclass(slots=True)
class SeparationConfig:
    mode: str = "off"  # off | auto | mdx-onnx | htdemucs | roformer
    skip_op_ed: bool = False


@dataclass(slots=True)
class ASRConfig:
    backend: str = "faster-whisper"  # faster-whisper | openai-api
    model: str = "deepdml/faster-whisper-large-v3-turbo-ct2"
    language: str = "ja"
    vad_threshold: float = 0.45
    min_speech_duration_ms: int = 180
    min_silence_duration_ms: int = 300
    speech_pad_ms: int = 140
    macro_chunk_silence_s: float = 1.2
    macro_chunk_target_s: float = 45.0
    max_chars_ja: int = 26
    max_duration_s: float = 5.5
    beam_size: int = 5


@dataclass(slots=True)
class GlossaryConfig:
    bgm_base_url: str = "https://api.bgm.tv"
    bgm_subject_id: int | None = None
    proxy: str | None = None
    enable_llm_fallback: bool = True
    reuse_series_glossary: bool = True


@dataclass(slots=True)
class LLMConfig:
    api_key: str = field(
        default_factory=lambda: os.environ.get("DEEPSEEK_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or ""
    )
    base_url: str = field(
        default_factory=lambda: os.environ.get("ANISUB_LLM_BASE_URL", "https://api.deepseek.com/v1")
    )
    model: str = field(
        default_factory=lambda: os.environ.get("ANISUB_LLM_MODEL", "deepseek-chat")
    )
    batch_size: int = 15
    context_prev: int = 5
    context_next: int = 3
    temperature: float = 0.2
    timeout_s: float = 60.0
    input_price_per_m_rmb: float = 2.0
    output_price_per_m_rmb: float = 8.0


@dataclass(slots=True)
class ASSConfig:
    furigana: bool = False
    furigana_mode: str = "inline"  # inline | ruby
    bilingual_order: str = "zh-top"  # zh-top | jp-top
    font_zh: str = "Source Han Sans SC"
    font_jp: str = "Source Han Sans JP"
    font_size_zh: int = 58
    font_size_jp: int = 34
    font_size_ruby: int = 19
    font_size_sign_zh: int = 46
    font_size_sign_jp: int = 28
    play_res_x: int = 1920
    play_res_y: int = 1080
    snap_gap_ms: int = 150
    min_duration_ms: int = 750


@dataclass(slots=True)
class DiarizeConfig:
    enabled: bool = False
    max_speakers: int = 6
    cosine_threshold: float = 0.72
    onnx_model_path: str = ""


@dataclass(slots=True)
class SignsConfig:
    enabled: bool = False
    sample_fps: float = 2.0
    tile_diff_threshold: float = 18.0
    min_hold_ms: int = 600
    edge_density_min: float = 0.012
    ocr_min_score: float = 0.78
    refine_boundaries: bool = True
    bilingual_signs: bool = True


@dataclass(slots=True)
class RemoteConfig:
    ssh_target: str = field(default_factory=lambda: os.environ.get("ANISUB_REMOTE_SSH", ""))
    ssh_port: int = field(
        default_factory=lambda: int(os.environ.get("ANISUB_REMOTE_PORT", "22"))
    )
    remote_work_root: str = "/tmp/anisubflow_worker"
    remote_python: str = "anisub"


@dataclass(slots=True)
class PipelineConfig:
    compute: ComputeConfig = field(default_factory=ComputeConfig)
    separation: SeparationConfig = field(default_factory=SeparationConfig)
    asr: ASRConfig = field(default_factory=ASRConfig)
    diarize: DiarizeConfig = field(default_factory=DiarizeConfig)
    glossary: GlossaryConfig = field(default_factory=GlossaryConfig)
    llm: LLMConfig = field(default_factory=LLMConfig)
    ass: ASSConfig = field(default_factory=ASSConfig)
    signs: SignsConfig = field(default_factory=SignsConfig)
    remote: RemoteConfig = field(default_factory=RemoteConfig)
    overwrite_output: bool = False
    work_dir: Path | None = None

    def apply_env_defaults(self) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        if self.compute.hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", self.compute.hf_endpoint)
        if not self.glossary.proxy:
            self.glossary.proxy = detect_proxy()

    @classmethod
    def from_toml(cls, path: Path) -> PipelineConfig:
        cfg = cls()
        raw = tomllib.loads(path.read_text(encoding="utf-8"))
        for section_name in (
            "compute",
            "separation",
            "asr",
            "diarize",
            "glossary",
            "llm",
            "ass",
            "signs",
            "remote",
        ):
            sub = getattr(cfg, section_name)
            for k, v in raw.get(section_name, {}).items():
                if hasattr(sub, k):
                    setattr(sub, k, v)
        return cfg
