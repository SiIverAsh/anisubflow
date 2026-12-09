from __future__ import annotations

from pathlib import Path
from typing import Any

from anisubflow.config import PipelineConfig
from anisubflow.models import CharacterEntry, Glossary, SubtitleSegment
from anisubflow.stages.s4_translate import run_stage4_translate


def test_sliding_window_resumes_from_checkpoint_and_recovers_merged_lines(tmp_path: Path) -> None:
    cfg = PipelineConfig()
    cfg.llm.batch_size = 6
    cfg.llm.api_key = "test-key"

    segments = [
        SubtitleSegment(id=i, start_ms=i * 1000, end_ms=i * 1000 + 800, ja_raw=f"フリレンのセリフ{i}")
        for i in range(1, 13)
    ]
    glossary = Glossary(
        series_title_ja="葬送のフリーレン",
        series_title_zh="葬送的芙莉莲",
        source="bangumi",
        characters=[
            CharacterEntry(
                ja_name="フリーレン",
                zh_name="芙莉莲",
                ja_kana="ふりーれん",
                asr_variants=["フリレン"],
            )
        ],
    )

    # Pre-seed Batch 1 (ids 1..6) plus a corrupted trailing line from an interrupted Batch 2 write
    ckpt = tmp_path / "04_translated.jsonl"
    seed_lines = [
        f'{{"id": {i}, "start_ms": {i*1000}, "end_ms": {i*1000+800}, "ja_raw": "フリレンのセリフ{i}", "ja_fixed": "フリーレンのセリフ{i}", "zh": "芙莉莲台词{i}"}}'
        for i in range(1, 7)
    ]
    seed_lines.append('{"id": 7, "zh": "半截断网')
    ckpt.write_text("\n".join(seed_lines), encoding="utf-8")

    call_sizes: list[int] = []

    def fake_llm(messages: list[dict[str, str]]) -> tuple[list[dict[str, Any]], int, int]:
        user_msg = messages[-1]["content"]
        # Extract which IDs were requested in the current batch JSON array
        import json
        import re

        m = re.search(r"\[\{\"id\":.*?\}\]", user_msg)
        assert m is not None
        req_items = json.loads(m.group(0))
        call_sizes.append(len(req_items))

        # Simulate LLM accidentally dropping last line when batch size == 6 (triggers 5+1 fallback!)
        if len(req_items) == 6:
            req_items = req_items[:-1]

        out = [
            {
                "id": item["id"],
                "ja_fixed": item["ja"].replace("フリレン", "フリーレン"),
                "zh": f"芙莉莲第{item['id']}句",
            }
            for item in req_items
        ]
        return out, 100, 40

    out_segs, stats = run_stage4_translate(
        segments=segments,
        glossary=glossary,
        work_dir=tmp_path,
        cfg=cfg,
        llm_caller=fake_llm,
    )

    # Batch 1 (1..6) was NOT re-requested; Batch 2 (7..12) failed size-6 check twice then succeeded via 5 + 1 split
    assert stats.repaired_jsonl_lines == 1
    assert call_sizes == [6, 6, 5, 1]
    assert all(s.zh for s in out_segs)
    assert out_segs[0].zh == "芙莉莲台词1"
    assert out_segs[11].zh == "芙莉莲第12句"
    assert out_segs[11].ja_text == "フリーレンのセリフ12"
    assert stats.glossary_hits == 12
