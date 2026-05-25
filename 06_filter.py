#!/usr/bin/env python3
"""
Chunk Selection — Hard-gate Filters + MMS Forced Alignment

Applies a series of filters to select high-quality chunks for TTS training.

Filters applied in order:
  1. Both Whisper models (turbo + distil) must be present
  2. Neither model may have NaN avg_log_prob
  3. Repetition check — reject hallucinated repeating loops
  4. ASR confidence: turbo avg_log_prob >= --min-logprob
  5. Model agreement: normalised edit distance on content words <= --max-edit-dist
     (proper nouns stripped before comparison to reduce false rejections)
  6. Speech rate: words/second in [--min-wps, --max-wps]
  7. MMS forced alignment: fraction of poorly-aligned tokens <= --max-bad-token-frac
     (run once, cached in training_data/align_scores.json; skippable with --skip-alignment)

Reads  : training_data/manifest.json, training_data/transcripts.json
Writes : training_data/selected.json, training_data/align_scores.json

Usage:
    python 06_filter.py
    python 06_filter.py --skip-alignment
    python 06_filter.py --load-align-scores   # use cached align_scores.json
    python 06_filter.py --dry-run             # print stats without writing output
"""

import argparse
import json
import math
import re
import string
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as AF
from tqdm import tqdm

M1 = "openai/whisper-large-v3-turbo"
M2 = "distil-whisper/distil-large-v3"

ALIGN_SR = 16_000


# ── Text helpers ──────────────────────────────────────────────────────────────

def strip_proper_nouns(text: str) -> str:
    """Remove mid-sentence Title-cased tokens (likely proper nouns)."""
    words = text.strip().split()
    kept = []
    for i, w in enumerate(words):
        core = w.strip(string.punctuation)
        is_title_case = core and core[0].isupper() and not core.isupper()
        if i == 0 or not is_title_case:
            kept.append(w)
    return " ".join(kept)


def normalise(text: str) -> str:
    text = text.strip().lstrip("!" + string.whitespace)
    text = text.lower()
    text = re.sub(r"[^\w\s']", "", text)
    return re.sub(r"\s+", " ", text).strip()


def edit_similarity(a: str, b: str) -> float:
    a = normalise(strip_proper_nouns(a))
    b = normalise(strip_proper_nouns(b))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def is_repetitive(text: str, max_frac: float = 0.4) -> bool:
    words = text.lower().split()
    if len(words) < 4:
        return False
    counts = Counter(words)
    if counts.most_common(1)[0][1] / len(words) > max_frac:
        return True
    bigrams = list(zip(words, words[1:]))
    if bigrams:
        bg_counts = Counter(bigrams)
        if bg_counts.most_common(1)[0][1] / len(bigrams) > max_frac:
            return True
    return False


def words_per_sec(text: str, duration_s: float) -> float:
    return len(text.split()) / duration_s if duration_s > 0 else 0.0


# ── MMS forced alignment ──────────────────────────────────────────────────────

def load_aligner(device: torch.device):
    bundle = torchaudio.pipelines.MMS_FA
    model = bundle.get_model(with_star=False).to(device)
    model.eval()
    dictionary = bundle.get_dict(star=None)
    return model, dictionary


def align_score(
    wav_path: Path,
    text: str,
    model,
    dictionary: dict,
    device: torch.device,
    token_threshold: float,
) -> float | None:
    """Return fraction of aligned tokens with log-prob < token_threshold."""
    clean = re.sub(r"[^a-z\s]", "", text.lower())
    tokens = [dictionary[c] for c in clean if c in dictionary]
    if not tokens:
        return None

    waveform, sr = torchaudio.load(wav_path)
    if sr != ALIGN_SR:
        waveform = AF.resample(waveform, sr, ALIGN_SR)
    waveform = waveform.mean(0, keepdim=True).to(device)

    with torch.inference_mode():
        emission, _ = model(waveform)
        emission = torch.log_softmax(emission, dim=-1).cpu()

    n_frames = emission.shape[1]
    targets        = torch.tensor([tokens], dtype=torch.int32)
    input_lengths  = torch.tensor([n_frames], dtype=torch.int32)
    target_lengths = torch.tensor([len(tokens)], dtype=torch.int32)

    frame_alignment, frame_scores = AF.forced_align(
        emission, targets, input_lengths, target_lengths, blank=0
    )

    token_scores = [
        s for label, s in zip(frame_alignment[0].tolist(), frame_scores[0].tolist())
        if label != 0
    ]
    if not token_scores:
        return None

    bad = sum(1 for s in token_scores if s < token_threshold)
    return bad / len(token_scores)


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Select TTS-quality chunks")
    parser.add_argument("--chunks-dir",          type=Path, default=Path("chunks"),
                        help="Directory containing WAV files (default: chunks/)")
    parser.add_argument("--training-data-dir",   type=Path, default=Path("training_data"),
                        help="Directory containing manifest.json + transcripts.json (default: training_data/)")
    parser.add_argument("--min-logprob",         type=float, default=-0.8,
                        help="Min turbo avg_log_prob (default: -0.8)")
    parser.add_argument("--max-edit-dist",       type=float, default=0.45,
                        help="Max content-word edit distance between models (default: 0.45)")
    parser.add_argument("--min-wps",             type=float, default=0.7,
                        help="Min words/second (default: 0.7)")
    parser.add_argument("--max-wps",             type=float, default=5.5,
                        help="Max words/second (default: 5.5)")
    parser.add_argument("--max-repeat-frac",     type=float, default=0.4,
                        help="Max token/bigram repeat fraction (default: 0.4)")
    parser.add_argument("--align-token-threshold", type=float, default=-2.0,
                        help="Per-token alignment log-prob cutoff (default: -2.0)")
    parser.add_argument("--max-bad-token-frac",  type=float, default=0.3,
                        help="Max fraction of poorly-aligned tokens to keep (default: 0.3)")
    parser.add_argument("--skip-alignment",      action="store_true",
                        help="Skip MMS forced-alignment step")
    parser.add_argument("--load-align-scores",   action="store_true",
                        help="Load saved align_scores.json instead of running MMS")
    parser.add_argument("--limit",               type=int, default=0,
                        help="Only run alignment on first N survivors (0 = all)")
    parser.add_argument("--dry-run",             action="store_true",
                        help="Print stats but don't write output file")
    args = parser.parse_args()

    tdir = args.training_data_dir
    manifest_chunks = json.loads((tdir / "manifest.json").read_text())["chunks"]
    transcripts     = json.loads((tdir / "transcripts.json").read_text())["transcripts"]
    chunk_meta      = {c["chunk_id"]: c for c in manifest_chunks}

    print(f"Manifest:    {len(manifest_chunks)} chunks")
    print(f"Transcripts: {len(transcripts)} entries\n")

    rejected = {
        "missing_model":  0,
        "nan_logprob":    0,
        "repetitive":     0,
        "low_confidence": 0,
        "high_edit_dist": 0,
        "bad_wps":        0,
        "bad_alignment":  0,
    }
    survivors: list[dict] = []

    for chunk_id, meta in chunk_meta.items():
        t = transcripts.get(chunk_id, {})

        if M1 not in t or M2 not in t:
            rejected["missing_model"] += 1
            continue

        t1, t2 = t[M1], t[M2]

        if math.isnan(t1["avg_log_prob"]) or math.isnan(t2["avg_log_prob"]):
            rejected["nan_logprob"] += 1
            continue

        if is_repetitive(t1["text"], args.max_repeat_frac):
            rejected["repetitive"] += 1
            continue

        if t1["avg_log_prob"] < args.min_logprob:
            rejected["low_confidence"] += 1
            continue

        edit_dist = 1.0 - edit_similarity(t1["text"], t2["text"])
        if edit_dist > args.max_edit_dist:
            rejected["high_edit_dist"] += 1
            continue

        wps = words_per_sec(t1["text"], meta["duration_s"])
        if not (args.min_wps <= wps <= args.max_wps):
            rejected["bad_wps"] += 1
            continue

        survivors.append({
            "chunk_id":    chunk_id,
            "file":        meta["file"],
            "source_file": meta["source_file"],
            "video_id":    meta["video_id"],
            "speaker_id":  meta["speaker_id"],
            "start_s":     meta["start_s"],
            "end_s":       meta["end_s"],
            "duration_s":  meta["duration_s"],
            "text":        t1["text"],
            "avg_log_prob": t1["avg_log_prob"],
            "edit_dist":   round(edit_dist, 4),
            "words_per_sec": round(wps, 3),
        })

    # MMS forced alignment
    selected = survivors
    scores_path = tdir / "align_scores.json"

    if args.load_align_scores:
        align_scores = json.loads(scores_path.read_text())
        aligned_selected = []
        for entry in survivors:
            bad_frac = align_scores.get(entry["chunk_id"])
            if bad_frac is None or bad_frac <= args.max_bad_token_frac:
                entry["align_bad_frac"] = bad_frac
                aligned_selected.append(entry)
            else:
                rejected["bad_alignment"] += 1
        selected = aligned_selected

    elif not args.skip_alignment:
        device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        print(f"Loading MMS aligner on {device}...")
        aligner_model, dictionary = load_aligner(device)

        to_align = survivors[:args.limit] if args.limit > 0 else survivors
        print(f"Aligning {len(to_align)} survivors{f' (limit={args.limit})' if args.limit else ''}...")
        aligned_selected = []
        align_scores: dict[str, float | None] = {}

        for entry in tqdm(to_align, desc="Aligning", unit="chunk"):
            wav_path = args.chunks_dir / f"{entry['chunk_id']}.wav"
            bad_frac = align_score(
                wav_path, entry["text"], aligner_model, dictionary,
                device, args.align_token_threshold,
            )
            align_scores[entry["chunk_id"]] = round(bad_frac, 4) if bad_frac is not None else None
            if bad_frac is None or bad_frac <= args.max_bad_token_frac:
                entry["align_bad_frac"] = align_scores[entry["chunk_id"]]
                aligned_selected.append(entry)
            else:
                rejected["bad_alignment"] += 1

        scores_path.write_text(json.dumps(align_scores, indent=2))
        print(f"Saved alignment scores → {scores_path}")

        del aligner_model
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()

        selected = aligned_selected

    total    = len(chunk_meta)
    n_sel    = len(selected)
    duration = sum(s["duration_s"] for s in selected) / 3600

    print(f"\nResults")
    print(f"  Total chunks:      {total}")
    print(f"  Selected:          {n_sel}  ({n_sel/total*100:.1f}%)")
    print(f"  Selected duration: {duration:.2f}h")
    print()
    print("Rejected breakdown:")
    for reason, count in rejected.items():
        if args.skip_alignment and reason == "bad_alignment":
            continue
        print(f"  {reason:<20} {count:>5}  ({count/total*100:.1f}%)")

    if not args.dry_run:
        out_path = tdir / "selected.json"
        out_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False))
        print(f"\nWrote {n_sel} entries → {out_path}")
    else:
        print("\n[dry-run] no file written")


if __name__ == "__main__":
    main()
