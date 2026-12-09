from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

import anitopy  # type: ignore[import-not-found]
import httpx
import pykakasi  # type: ignore[import-not-found]

from anisubflow.config import PipelineConfig
from anisubflow.models import CharacterEntry, Glossary, SubtitleSegment, TermEntry

BGM_USER_AGENT = "SiIverAsh/anisubflow/0.1.0 (https://github.com/SiIverAsh/anisubflow)"

_SEASON_STRIP_RE = re.compile(
    r"(?:\bS\d+\b|\bSeason\s*\d+|\b\d+(?:st|nd|rd|th)\s+Season\b|第[一二三四五六七八九十\d]+[期季部])",
    re.IGNORECASE,
)
_CJK_OR_KANA_RE = re.compile(r"[\u3040-\u30ff\u4e00-\u9fff]")


def _resolve_romaji_to_native_ja(keyword: str, client: httpx.Client) -> str | None:
    """Resolve ASCII/Romaji anime release title (e.g. `Sousou no Frieren`) to native Japanese via AniList."""
    if not keyword or _CJK_OR_KANA_RE.search(keyword):
        return None
    query = (
        "query ($s: String) { "
        "Media(search: $s, type: ANIME, sort: [SEARCH_MATCH, POPULARITY_DESC]) "
        "{ title { native romaji english } } }"
    )
    try:
        resp = client.post(
            "https://graphql.anilist.co",
            json={"query": query, "variables": {"s": keyword}},
            timeout=10.0,
        )
        if resp.status_code == 200:
            native = ((resp.json().get("data") or {}).get("Media") or {}).get("title") or {}
            ja = str(native.get("native") or "").strip()
            if ja:
                return _SEASON_STRIP_RE.sub("", ja).strip() or ja
    except (httpx.HTTPError, ValueError, KeyError):
        return None
    return None


@lru_cache(maxsize=1)
def _get_kakasi() -> Any:
    return pykakasi.kakasi()


def to_hiragana(text: str) -> str:
    cleaned = re.sub(r"\s+", "", text.strip())
    if not cleaned:
        return ""
    tokens = _get_kakasi().convert(cleaned)
    return "".join(tok.get("hira", tok.get("orig", "")) for tok in tokens)


def parse_anime_filename(input_path: Path) -> tuple[str, str]:
    """Return (raw_parsed_title, cleaned_search_keyword) from an anime video/audio filename."""
    stem = input_path.name
    for suffix in (".zh-ja.ass", ".ass", ".mkv", ".mp4", ".wav", ".flac"):
        if stem.lower().endswith(suffix):
            stem = stem[: -len(suffix)]
            break
    parsed = anitopy.parse(stem) or {}
    raw_title = str(parsed.get("anime_title") or stem).strip()
    raw_title = re.sub(r"[_\.]+", " ", raw_title).strip(" -_[]()")
    search_kw = _SEASON_STRIP_RE.sub("", raw_title).strip(" -_~:")
    return raw_title, (search_kw or raw_title)


def _extract_infobox_info(infobox: Any) -> tuple[str, str, list[str]]:
    """Extract (zh_name, kana_or_reading, aliases) from Bangumi character infobox."""
    zh_name = ""
    kana = ""
    aliases: list[str] = []
    if not isinstance(infobox, list):
        return zh_name, kana, aliases

    for item in infobox:
        if not isinstance(item, dict):
            continue
        key = str(item.get("key", "")).strip()
        val = item.get("value")
        if key in ("简体中文名", "中文名") and isinstance(val, str) and val.strip():
            zh_name = val.strip()
        elif key == "别名":
            entries = val if isinstance(val, list) else [{"v": val}]
            for sub in entries:
                if not isinstance(sub, dict):
                    continue
                sub_k = str(sub.get("k", "")).strip()
                sub_v = str(sub.get("v", "")).strip()
                if not sub_v:
                    continue
                if sub_k in ("纯假名", "平假名", "かな", "読み") and not kana:
                    kana = sub_v
                else:
                    aliases.append(sub_v)
    return zh_name, kana, aliases[:4]


def fetch_bangumi_glossary(
    search_keyword: str,
    cfg: PipelineConfig,
    raw_title: str = "",
) -> Glossary | None:
    """Query Bangumi API v0 for anime subject and main/supporting character glossary."""
    base = cfg.glossary.bgm_base_url.rstrip("/")
    headers = {"User-Agent": BGM_USER_AGENT, "Accept": "application/json"}

    limits = httpx.Limits(max_connections=4, max_keepalive_connections=4)
    transport = httpx.HTTPTransport(retries=2, proxy=cfg.glossary.proxy)
    with httpx.Client(
        transport=transport,
        limits=limits,
        headers=headers,
        timeout=15.0,
        follow_redirects=True,
        trust_env=True,
    ) as client:
        subject_id = cfg.glossary.bgm_subject_id
        subject_data: dict[str, Any] = {}

        if subject_id is None:
            if not search_keyword:
                return None
            native_ja = _resolve_romaji_to_native_ja(search_keyword, client)
            effective_kw = native_ja or search_keyword
            resp = client.post(
                f"{base}/v0/search/subjects",
                params={"limit": 5},
                json={"keyword": effective_kw, "sort": "match", "filter": {"type": [2]}},
            )
            resp.raise_for_status()
            candidates = resp.json().get("data") or []
            if not candidates and effective_kw != search_keyword:
                resp = client.post(
                    f"{base}/v0/search/subjects",
                    params={"limit": 5},
                    json={"keyword": search_keyword, "sort": "match", "filter": {"type": [2]}},
                )
                resp.raise_for_status()
                candidates = resp.json().get("data") or []
            if not candidates:
                return None
            subject_data = candidates[0]
            subject_id = int(subject_data["id"])
        else:
            s_resp = client.get(f"{base}/v0/subjects/{subject_id}")
            s_resp.raise_for_status()
            subject_data = s_resp.json()

        chars_resp = client.get(f"{base}/v0/subjects/{subject_id}/characters")
        chars_resp.raise_for_status()
        rel_chars = chars_resp.json()
        if not isinstance(rel_chars, list):
            rel_chars = []

        # Prioritize 主角 & 配角, cap at 28 to cover full-season supporting cast (e.g. Serie in Frieren)
        prioritized = sorted(
            rel_chars,
            key=lambda c: 0 if str(c.get("relation", "")) == "主角" else (1 if str(c.get("relation", "")) == "配角" else 2),
        )[:28]

        def fetch_detail(rel_item: dict[str, Any]) -> CharacterEntry | None:
            cid = rel_item.get("id")
            ja_name = str(rel_item.get("name", "")).strip()
            if not ja_name:
                return None
            relation = str(rel_item.get("relation", "")).strip()
            detail: dict[str, Any] = {}
            if cid is not None:
                for _attempt in range(2):
                    try:
                        d_resp = client.get(f"{base}/v0/characters/{cid}")
                        if d_resp.status_code == 200:
                            detail = d_resp.json()
                            break
                    except (httpx.HTTPError, ValueError):
                        detail = {}

            zh_name, infobox_kana, aliases = _extract_infobox_info(detail.get("infobox"))
            gender = str(detail.get("gender") or "").strip()
            summary_first_line = str(detail.get("summary") or "").strip().splitlines()[0:1]
            short_note = summary_first_line[0][:60] if summary_first_line else ""
            style_parts = [p for p in (relation, short_note) if p]

            return CharacterEntry(
                ja_name=ja_name,
                zh_name=zh_name or ja_name,
                ja_kana=infobox_kana or to_hiragana(ja_name),
                gender=gender,
                style_note="；".join(style_parts),
                asr_variants=aliases,
            )

        with ThreadPoolExecutor(max_workers=2) as pool:
            entries = [e for e in pool.map(fetch_detail, prioritized) if e is not None]

    return Glossary(
        series_title_raw=raw_title or search_keyword,
        series_title_ja=str(subject_data.get("name", "")),
        series_title_zh=str(subject_data.get("name_cn", "")),
        bangumi_subject_id=subject_id,
        source="bangumi",
        characters=entries,
        terms=[],
    )


def build_llm_fallback_glossary(
    raw_title: str,
    segments: list[SubtitleSegment],
    cfg: PipelineConfig,
) -> Glossary | None:
    """Zero-proxy fallback: pre-scan episode transcript + anime title with DeepSeek to synthesize glossary."""
    if not cfg.llm.api_key or not segments:
        return None

    # Sample up to 80 informative lines (preferring lines with katakana or kanji names)
    katakana_re = re.compile(r"[ァ-ヴー]{2,}")
    scored = sorted(
        segments,
        key=lambda s: (1 if katakana_re.search(s.ja_raw) else 0, len(s.ja_raw)),
        reverse=True,
    )[:80]
    scored.sort(key=lambda s: s.id)
    sample_text = "\n".join(f"[{s.id}] {s.ja_raw}" for s in scored)

    system_prompt = (
        "你是资深日本动画本地化总监。请根据给定的番剧文件名线索和本集日文台词抽样，"
        "识别该番剧的官方中文译名、本集登场的主要角色译名与性别口吻设定、以及反复出现的专有名词，"
        "同时列出语音识别(ASR)可能出现的同音错字变体。严格返回 JSON 对象，结构如下：\n"
        '{"series_title_ja": "...", "series_title_zh": "...", '
        '"characters": [{"ja_name": "日文原名", "zh_name": "官方/通用中文译名", '
        '"gender": "male|female|unknown", "style_note": "人称与语气简述", "asr_variants": ["可能同音错字"]}], '
        '"terms": [{"ja": "日文专名", "zh": "中文定译", "note": "简注"}]}\n'
        "若无法确认某字段则留空字符串，绝不编造无关角色。"
    )
    user_prompt = f"番剧文件名线索: {raw_title}\n\n本集台词抽样:\n{sample_text}"

    url = f"{cfg.llm.base_url.rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {cfg.llm.api_key}", "Content-Type": "application/json"}
    body = {
        "model": cfg.llm.model,
        "temperature": 0.1,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }

    with httpx.Client(timeout=cfg.llm.timeout_s) as client:
        resp = client.post(url, headers=headers, json=body)
        resp.raise_for_status()
        content = resp.json()["choices"][0]["message"]["content"]

    parsed = json.loads(content)
    chars: list[CharacterEntry] = []
    for c in parsed.get("characters") or []:
        ja_n = str(c.get("ja_name", "")).strip()
        zh_n = str(c.get("zh_name", "")).strip()
        if ja_n and zh_n:
            chars.append(
                CharacterEntry(
                    ja_name=ja_n,
                    zh_name=zh_n,
                    ja_kana=to_hiragana(ja_n),
                    gender=str(c.get("gender", "")),
                    style_note=str(c.get("style_note", "")),
                    asr_variants=[str(x) for x in (c.get("asr_variants") or []) if x],
                )
            )

    terms: list[TermEntry] = []
    for t in parsed.get("terms") or []:
        ja_t = str(t.get("ja", "")).strip()
        zh_t = str(t.get("zh", "")).strip()
        if ja_t and zh_t:
            terms.append(
                TermEntry(
                    ja=ja_t,
                    zh=zh_t,
                    kana=to_hiragana(ja_t),
                    note=str(t.get("note", "")),
                )
            )

    return Glossary(
        series_title_raw=raw_title,
        series_title_ja=str(parsed.get("series_title_ja", "")),
        series_title_zh=str(parsed.get("series_title_zh", "")),
        source="llm_fallback",
        characters=chars,
        terms=terms,
    )


def run_stage3_glossary(
    input_path: Path,
    work_dir: Path,
    segments: list[SubtitleSegment],
    cfg: PipelineConfig,
) -> Glossary:
    """Resolve glossary via L0 (local series file) -> L1 (Bangumi API v0) -> L2 (LLM transcript pre-scan)."""
    cfg.apply_env_defaults()
    ep_glossary_path = work_dir / "03_glossary.json"
    if ep_glossary_path.exists():
        return Glossary.load(ep_glossary_path)

    series_glossary_path = input_path.parent / "glossary.json"
    if cfg.glossary.reuse_series_glossary and series_glossary_path.exists():
        loaded = Glossary.load(series_glossary_path)
        loaded.source = "local"
        loaded.save(ep_glossary_path)
        return loaded

    raw_title, search_kw = parse_anime_filename(input_path)
    glossary: Glossary | None = None

    try:
        glossary = fetch_bangumi_glossary(search_kw, cfg, raw_title=raw_title)
    except (httpx.HTTPError, ValueError, KeyError, OSError):
        glossary = None

    if glossary is None and cfg.remote.ssh_target.strip():
        from anisubflow.remote.ssh_worker import offload_glossary_via_ssh

        try:
            glossary = offload_glossary_via_ssh(search_kw, cfg)
        except (OSError, ValueError, KeyError):
            glossary = None

    if glossary is None and cfg.glossary.enable_llm_fallback:
        try:
            glossary = build_llm_fallback_glossary(raw_title, segments, cfg)
        except (httpx.HTTPError, ValueError, KeyError, OSError):
            glossary = None

    if glossary is None:
        glossary = Glossary(series_title_raw=raw_title, source="empty")

    glossary.save(ep_glossary_path)
    if (
        cfg.glossary.reuse_series_glossary
        and glossary.source in ("bangumi", "llm_fallback")
        and (glossary.characters or glossary.terms)
        and not series_glossary_path.exists()
    ):
        glossary.save(series_glossary_path)

    return glossary
