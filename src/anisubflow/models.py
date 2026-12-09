from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROTECTED_MEDIA_EXTENSIONS = frozenset(
    {
        ".mkv",
        ".mp4",
        ".avi",
        ".mov",
        ".webm",
        ".ts",
        ".m2ts",
        ".flv",
        ".wav",
        ".flac",
        ".mp3",
        ".ogg",
        ".m4a",
        ".opus",
    }
)


def utc_now_iso() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def fast_media_fingerprint(path: Path) -> str:
    """Compute fast deterministic 8-char hex fingerprint using size + head/tail 64KiB."""
    st = path.stat()
    hasher = hashlib.sha256()
    hasher.update(f"{st.st_size}:".encode())
    chunk_size = 65536
    with path.open("rb") as f:
        hasher.update(f.read(chunk_size))
        if st.st_size > chunk_size * 2:
            f.seek(max(0, st.st_size - chunk_size))
            hasher.update(f.read(chunk_size))
    return hasher.hexdigest()[:8]


def compute_episode_work_dir(input_path: Path, custom_root: Path | None = None) -> Path:
    fp = fast_media_fingerprint(input_path)
    safe_stem = re.sub(r"[^\w\-.]+", "_", input_path.stem).strip("_")[:48] or "episode"
    base = custom_root if custom_root is not None else (input_path.parent / ".anisub")
    return base / f"{safe_stem}_{fp}"


def safe_output_path(desired_path: Path, overwrite: bool = False) -> Path:
    """Ensure raw video/audio is never overwritten; avoid clobbering existing subtitle unless overwrite=True."""
    ext = desired_path.suffix.lower()
    if ext in PROTECTED_MEDIA_EXTENSIONS:
        raise ValueError(f"Refusing to write output onto protected media extension: {desired_path}")
    if overwrite or not desired_path.exists():
        return desired_path

    # Preserve compound suffixes such as .zh-ja.ass -> .zh-ja.1.ass
    name = desired_path.name
    if name.endswith(".zh-ja.ass"):
        prefix = name[: -len(".zh-ja.ass")]
        suffix = ".zh-ja"
        ext_part = ".ass"
    else:
        prefix = desired_path.stem
        suffix = ""
        ext_part = desired_path.suffix

    idx = 1
    while True:
        candidate = desired_path.with_name(f"{prefix}{suffix}.{idx}{ext_part}")
        if not candidate.exists():
            return candidate
        idx += 1


@dataclass(slots=True)
class ChapterSpan:
    title: str
    start_ms: int
    end_ms: int
    kind: str = "normal"  # normal | op | ed | preview


@dataclass(slots=True)
class WordTiming:
    word: str
    start_ms: int
    end_ms: int
    probability: float = 1.0


@dataclass(slots=True)
class SubtitleSegment:
    id: int
    start_ms: int
    end_ms: int
    ja_raw: str
    ja_fixed: str = ""
    zh: str = ""
    speaker: str = ""
    confidence: float = 0.0
    no_speech_prob: float = 0.0
    is_song: bool = False
    words: list[WordTiming] = field(default_factory=list)

    @property
    def ja_text(self) -> str:
        return self.ja_fixed.strip() or self.ja_raw.strip()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SubtitleSegment:
        words = [WordTiming(**w) for w in raw.get("words", [])]
        return cls(
            id=int(raw["id"]),
            start_ms=int(raw["start_ms"]),
            end_ms=int(raw["end_ms"]),
            ja_raw=str(raw.get("ja_raw", "")),
            ja_fixed=str(raw.get("ja_fixed", "")),
            zh=str(raw.get("zh", "")),
            speaker=str(raw.get("speaker", "")),
            confidence=float(raw.get("confidence", 0.0)),
            no_speech_prob=float(raw.get("no_speech_prob", 0.0)),
            is_song=bool(raw.get("is_song", False)),
            words=words,
        )


@dataclass(slots=True)
class SignSegment:
    id: int
    start_ms: int
    end_ms: int
    ja_text: str
    zh_text: str = ""
    confidence: float = 1.0
    region: str = "top"  # top | center

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> SignSegment:
        return cls(
            id=int(raw["id"]),
            start_ms=int(raw["start_ms"]),
            end_ms=int(raw["end_ms"]),
            ja_text=str(raw.get("ja_text", "")),
            zh_text=str(raw.get("zh_text", "")),
            confidence=float(raw.get("confidence", 1.0)),
            region=str(raw.get("region", "top")),
        )


@dataclass(slots=True)
class CharacterEntry:
    ja_name: str
    zh_name: str
    ja_kana: str = ""
    gender: str = ""
    style_note: str = ""
    asr_variants: list[str] = field(default_factory=list)


@dataclass(slots=True)
class TermEntry:
    ja: str
    zh: str
    kana: str = ""
    note: str = ""


@dataclass(slots=True)
class Glossary:
    series_title_raw: str = ""
    series_title_ja: str = ""
    series_title_zh: str = ""
    bangumi_subject_id: int | None = None
    source: str = "empty"  # local | bangumi | llm_fallback | empty
    characters: list[CharacterEntry] = field(default_factory=list)
    terms: list[TermEntry] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> Glossary:
        return cls(
            series_title_raw=str(raw.get("series_title_raw", "")),
            series_title_ja=str(raw.get("series_title_ja", "")),
            series_title_zh=str(raw.get("series_title_zh", "")),
            bangumi_subject_id=raw.get("bangumi_subject_id"),
            source=str(raw.get("source", "empty")),
            characters=[CharacterEntry(**c) for c in raw.get("characters", [])],
            terms=[TermEntry(**t) for t in raw.get("terms", [])],
        )

    def save(self, path: Path) -> None:
        atomic_write_json(path, self.to_dict())

    @classmethod
    def load(cls, path: Path) -> Glossary:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


@dataclass(slots=True)
class PipelineManifest:
    input_file: str
    media_fingerprint: str
    audio_duration_ms: int = 0
    current_stage: str = "init"  # init | s1_done | s2_done | s3_done | s4_in_progress | s4_done | s5_done
    total_lines: int = 0
    translated_lines: int = 0
    completed_batches: int = 0
    total_batches: int = 0
    repaired_jsonl_lines: int = 0
    glossary_hits: int = 0
    signs_count: int = 0
    speakers_count: int = 0
    snap_adjustments: int = 0
    asr_elapsed_s: float = 0.0
    signs_elapsed_s: float = 0.0
    translate_elapsed_s: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_rmb: float = 0.0
    output_ass: str = ""
    updated_at: str = field(default_factory=utc_now_iso)
    chapters: list[dict[str, Any]] = field(default_factory=list)

    def save(self, path: Path) -> None:
        self.updated_at = utc_now_iso()
        atomic_write_json(path, asdict(self))

    @classmethod
    def load(cls, path: Path) -> PipelineManifest:
        raw = json.loads(path.read_text(encoding="utf-8"))
        valid_keys = {f for f in cls.__dataclass_fields__}
        filtered = {k: v for k, v in raw.items() if k in valid_keys}
        return cls(**filtered)


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, path)


class ResilientJSONL:
    """Incremental JSONL store with automatic tail-corruption repair on interrupted runs."""

    @staticmethod
    def load(path: Path) -> tuple[list[dict[str, Any]], int]:
        if not path.exists():
            return [], 0

        raw_text = path.read_text(encoding="utf-8", errors="replace")
        lines = raw_text.splitlines()
        valid: list[dict[str, Any]] = []
        corrupt_count = 0

        for line in lines:
            stripped = line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                if isinstance(obj, dict):
                    valid.append(obj)
                else:
                    corrupt_count += 1
            except json.JSONDecodeError:
                corrupt_count += 1

        if corrupt_count > 0:
            # Self-heal file in place via atomic rewrite so subsequent appends remain valid JSONL
            tmp_path = path.with_suffix(path.suffix + ".heal.tmp")
            with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
                for item in valid:
                    f.write(json.dumps(item, ensure_ascii=False) + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, path)

        return valid, corrupt_count

    @staticmethod
    def append_batch(path: Path, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8", newline="\n") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())

    @staticmethod
    def write_all(path: Path, records: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(path.suffix + ".tmp")
        with tmp_path.open("w", encoding="utf-8", newline="\n") as f:
            for item in records:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
