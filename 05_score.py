#!/usr/bin/env python3
"""
Chunk Scoring

Merges manifest.json + transcripts.json, computes per-chunk quality metrics,
applies configurable hard-gate filters, assigns a ranking score, and writes
transcripts_scored.json sorted best-first.

Metrics computed:
  turbo_log_prob   avg_log_prob from whisper-large-v3-turbo (primary model)
  distil_log_prob  avg_log_prob from distil-large-v3
  lp_diff          |turbo_log_prob - distil_log_prob|
  cer              character error rate between the two normalised transcripts
  wer              word error rate between the two normalised transcripts
  wps              words-per-second (turbo word count / chunk duration)

Score formula (higher = better):
  score = (turbo_log_prob + distil_clamped) / 2 - α × cer
  where distil_clamped is distil_log_prob with NaN replaced by 0.0

Reads  : training_data/manifest.json, training_data/transcripts.json
Writes : training_data/transcripts_scored.json

Usage:
    python 05_score.py
    python 05_score.py --min-log-prob -0.8 --max-cer 0.35
"""

import argparse
import json
import math
import re
import string
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path


TURBO_ID  = "openai/whisper-large-v3-turbo"
DISTIL_ID = "distil-whisper/distil-large-v3"

_PUNCT = re.compile(f"[{re.escape(string.punctuation)}]")


def normalise(text: str) -> str:
    text = text.lower()
    text = _PUNCT.sub(" ", text)
    return " ".join(text.split())


def _levenshtein(a: list, b: list) -> int:
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + (0 if ca == cb else 1),
            )
        prev = curr
    return prev[-1]


def cer(ref: str, hyp: str) -> float:
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp)) / len(ref)


def wer(ref: str, hyp: str) -> float:
    ref_words = ref.split()
    hyp_words = hyp.split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def score_chunks(
    manifest_chunks: list[dict],
    transcripts: dict,
    min_log_prob: float,
    max_lp_diff: float,
    max_cer: float,
    min_wps: float,
    max_wps: float,
    score_weight_cer: float,
) -> list[dict]:
    chunk_by_id = {c["chunk_id"]: c for c in manifest_chunks}
    results = []

    for chunk_id, models in transcripts.items():
        manifest_entry = chunk_by_id.get(chunk_id)
        if manifest_entry is None:
            continue

        turbo_entry  = models.get(TURBO_ID, {})
        distil_entry = models.get(DISTIL_ID, {})

        turbo_text  = turbo_entry.get("text",  "") or ""
        distil_text = distil_entry.get("text", "") or ""

        raw_turbo_lp  = turbo_entry.get("avg_log_prob")
        raw_distil_lp = distil_entry.get("avg_log_prob")

        turbo_lp  = float(raw_turbo_lp)  if raw_turbo_lp  is not None else float("nan")
        distil_lp = float(raw_distil_lp) if raw_distil_lp is not None else float("nan")

        duration_s = manifest_entry["duration_s"]
        n_words    = len(turbo_text.split())
        wps_val    = n_words / duration_s if duration_s > 0 else 0.0

        norm_turbo  = normalise(turbo_text)
        norm_distil = normalise(distil_text)
        cer_val = cer(norm_turbo, norm_distil)
        wer_val = wer(norm_turbo, norm_distil)

        lp_diff = (
            abs(turbo_lp - distil_lp)
            if not (math.isnan(turbo_lp) or math.isnan(distil_lp))
            else float("nan")
        )

        reject_reason = None
        if math.isnan(turbo_lp):
            reject_reason = "turbo_nan"
        elif math.isnan(distil_lp):
            reject_reason = "distil_nan"
        elif turbo_lp < min_log_prob:
            reject_reason = "turbo_low_confidence"
        elif distil_lp < min_log_prob:
            reject_reason = "distil_low_confidence"
        elif not math.isnan(lp_diff) and lp_diff > max_lp_diff:
            reject_reason = "high_lp_diff"
        elif cer_val > max_cer:
            reject_reason = "high_cer"
        elif wps_val < min_wps:
            reject_reason = "low_wps"
        elif wps_val > max_wps:
            reject_reason = "high_wps"

        kept = reject_reason is None
        distil_clamped = 0.0 if math.isnan(distil_lp) else distil_lp
        quality_score = (
            round((turbo_lp + distil_clamped) / 2 - score_weight_cer * cer_val, 4)
            if kept else None
        )

        results.append({
            "chunk_id":        chunk_id,
            "text":            turbo_text,
            "duration_s":      duration_s,
            "speaker_id":      manifest_entry["speaker_id"],
            "video_id":        manifest_entry["video_id"],
            "source_file":     manifest_entry["source_file"],
            "file":            manifest_entry["file"],
            "turbo_log_prob":  round(turbo_lp, 4) if not math.isnan(turbo_lp) else None,
            "distil_log_prob": round(distil_lp, 4) if not math.isnan(distil_lp) else None,
            "lp_diff":         round(lp_diff, 4) if not math.isnan(lp_diff) else None,
            "n_tokens_turbo":  turbo_entry.get("n_tokens"),
            "cer":             round(cer_val, 4),
            "wer":             round(wer_val, 4),
            "wps":             round(wps_val, 3),
            "n_words":         n_words,
            "score":           quality_score,
            "kept":            kept,
            "reject_reason":   reject_reason,
        })

    results.sort(key=lambda r: (not r["kept"], -(r["score"] or -999)))
    return results


def print_summary(results: list[dict]) -> None:
    total  = len(results)
    kept   = [r for r in results if r["kept"]]
    n_kept = len(kept)

    print(f"\n{'='*55}")
    print(f"Scoring summary")
    print(f"{'='*55}")
    print(f"  Total chunks   : {total}")
    print(f"  Kept           : {n_kept}  ({100*n_kept/total:.1f}%)")
    print(f"  Rejected       : {total - n_kept}  ({100*(total-n_kept)/total:.1f}%)")

    reasons = Counter(r["reject_reason"] for r in results if not r["kept"])
    if reasons:
        print(f"\n  Rejection breakdown:")
        for reason, count in reasons.most_common():
            print(f"    {reason:<20} {count}")

    if kept:
        scores    = [r["score"] for r in kept]
        wps_vals  = [r["wps"]   for r in kept]
        cer_vals  = [r["cer"]   for r in kept]
        lp_vals   = [r["turbo_log_prob"] for r in kept if r["turbo_log_prob"] is not None]
        diff_vals = [r["lp_diff"]        for r in kept if r["lp_diff"]        is not None]

        def _stats(vals, label, fmt=".3f"):
            s = sorted(vals)
            n = len(s)
            print(f"    {label:<22} min={s[0]:{fmt}}  p25={s[n//4]:{fmt}}  "
                  f"median={s[n//2]:{fmt}}  p75={s[3*n//4]:{fmt}}  max={s[-1]:{fmt}}")

        print(f"\n  Quality (kept chunks):")
        _stats(scores,    "score")
        _stats(lp_vals,   "turbo_log_prob")
        _stats(diff_vals, "lp_diff")
        _stats(cer_vals,  "cer")
        _stats(wps_vals,  "wps")

        duration_kept = sum(r["duration_s"] for r in kept)
        print(f"\n  Kept audio: {duration_kept/3600:.2f} h  ({duration_kept/60:.0f} min)")

    print(f"{'='*55}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Score and filter chunks for TTS quality")
    parser.add_argument("--training-data-dir", type=Path, default=Path("training_data"),
                        help="Directory containing manifest.json and transcripts.json (default: training_data/)")
    parser.add_argument("--min-log-prob",      type=float, default=-1.0,
                        help="Reject if either model's avg_log_prob < this (default: -1.0)")
    parser.add_argument("--max-lp-diff",       type=float, default=0.5,
                        help="Reject if |turbo - distil| log_prob diff > this (default: 0.5)")
    parser.add_argument("--max-cer",           type=float, default=0.4,
                        help="Reject if CER between models > this (default: 0.4)")
    parser.add_argument("--min-wps",           type=float, default=0.8,
                        help="Reject if words/sec < this (default: 0.8)")
    parser.add_argument("--max-wps",           type=float, default=6.0,
                        help="Reject if words/sec > this (default: 6.0)")
    parser.add_argument("--score-weight-cer",  type=float, default=0.3,
                        help="CER penalty weight in score formula (default: 0.3)")
    parser.add_argument("--output",            type=Path, default=None,
                        help="Output path (default: <training-data-dir>/transcripts_scored.json)")
    args = parser.parse_args()

    tdir = args.training_data_dir
    output_path = args.output or (tdir / "transcripts_scored.json")

    manifest    = json.loads((tdir / "manifest.json").read_text())
    transcripts = json.loads((tdir / "transcripts.json").read_text())

    print(f"Manifest:     {tdir / 'manifest.json'}  ({manifest['n_chunks']} chunks)")
    print(f"Transcripts:  {tdir / 'transcripts.json'}  ({len(transcripts['transcripts'])} entries)")

    filters = {
        "min_log_prob":     args.min_log_prob,
        "max_lp_diff":      args.max_lp_diff,
        "max_cer":          args.max_cer,
        "min_wps":          args.min_wps,
        "max_wps":          args.max_wps,
        "score_weight_cer": args.score_weight_cer,
    }

    results = score_chunks(
        manifest_chunks=manifest["chunks"],
        transcripts=transcripts["transcripts"],
        **filters,
    )

    print_summary(results)

    n_kept = sum(1 for r in results if r["kept"])
    output = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "n_total":    len(results),
        "n_kept":     n_kept,
        "filters":    filters,
        "chunks":     results,
    }
    output_path.write_text(json.dumps(output, indent=2, ensure_ascii=False))
    print(f"Output: {output_path}")


if __name__ == "__main__":
    main()
