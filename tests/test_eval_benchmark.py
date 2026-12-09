from __future__ import annotations

from pathlib import Path

from anisubflow.config import PipelineConfig
from anisubflow.eval import evaluate_subtitles
from anisubflow.models import SubtitleSegment
from anisubflow.stages.s5_render_ass import run_stage5_render_ass


def test_evaluate_subtitles_deduplicates_bilingual_ass_and_scores_split_utterances(
    tmp_path: Path,
) -> None:
    vtt_ref = tmp_path / "ref.ja.vtt"
    vtt_ref.write_text(
        "WEBVTT\n\n"
        "00:00:01.000 --> 00:00:04.200\n"
        "フリーレン、魔法の勉強を始めるよ！早く行こう！\n\n"
        "00:00:05.000 --> 00:00:06.500\n"
        "[音楽]\n\n"
        "00:00:08.000 --> 00:00:10.000\n"
        "待って、まだ眠いんだよ\n",
        encoding="utf-8",
    )

    cfg = PipelineConfig()
    cfg.ass.furigana = True
    # Utterance 1 split into 2 natural segments + Utterance 2 + 1 BGM hallucination at 15s
    segs = [
        SubtitleSegment(id=1, start_ms=1060, end_ms=2500, ja_raw="フリーレン、魔法の勉強を始めるよ！", zh="芙莉莲，开始学魔法啦！"),
        SubtitleSegment(id=2, start_ms=2620, end_ms=4150, ja_raw="早く行こう！", zh="快走吧！"),
        SubtitleSegment(id=3, start_ms=8080, end_ms=9920, ja_raw="待って、まだ眠いんだよ", zh="等等，我还困着呢"),
        SubtitleSegment(id=4, start_ms=15000, end_ms=16500, ja_raw="ご視聴ありがとうございました", zh="感谢收看"),
    ]
    pred_ass, _ = run_stage5_render_ass(segs, tmp_path / "pred.zh-ja.ass", cfg)

    report = evaluate_subtitles(pred_ass, vtt_ref, sample_name="frieren_ep01")
    # [音楽] cue ignored -> 2 spoken ref lines; bilingual ASS deduplicated -> 4 pred utterances (3 valid, 1 hallucinated)
    assert report.ref_lines == 2
    assert report.pred_lines == 4
    assert report.recall_pct == 100.0
    assert report.precision_pct == 75.0
    assert report.hallucination_rate_pct == 25.0
    assert report.median_start_err_ms <= 100.0
    assert report.median_end_err_ms <= 100.0
    assert report.zh_concise_le20_pct == 100.0
