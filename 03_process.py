#!/usr/bin/env python3
"""
Speech Processing Pipeline: Diarize → VAD → Chunk

Reads pre-denoised 48kHz WAV files and produces short speech chunks suitable
for TTS training:

  1. Load audio at 48kHz (mono float32), downsample once to 16kHz
  2. Diarize with pyannote/speaker-diarization-3.1 (per-file, not global)
  3. Filter out speakers below --min-speaker-s total duration
  4. Extract ECAPA-TDNN speaker embeddings for later global clustering
  5. Run Silero VAD on 16kHz array, classify silences as short/long
  6. Sentence-first chunking: split at long silences, merge short fragments
  7. Save chunks as mono int16 WAV at 48kHz
  8. Write manifest.json and embeddings.json (resume-safe)

Requires a HuggingFace token with access to:
  - pyannote/speaker-diarization-3.1
  - pyannote/embedding
Set the token via --hf-token or the HF_TOKEN environment variable.

Usage:
    python 03_process.py --hf-token hf_...
    python 03_process.py --input-dir audios-denoised --output-dir chunks
    python 03_process.py --single audios-denoised/playlist/video.wav --hf-token hf_...
"""

import argparse
import json
import logging
import os
import sys
import tempfile
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torchaudio
from scipy.io import wavfile
from tqdm import tqdm


TARGET_SR     = 48000   # output sample rate for TTS
INTERNAL_SR   = 16000   # internal rate for diarization / VAD

DEFAULT_MIN_SIL_MS  = 50    # VAD: min silence to register as a boundary
DEFAULT_PAD_MS      = 20    # padding added to each side of a chunk
DEFAULT_MIN_SPK_S   = 120   # min total seconds a speaker must have to be kept
DEFAULT_LONG_SIL_MS = 300   # silence >= this (ms) is treated as a sentence boundary

MIN_BREAK_MS = 100   # minimum gap to qualify as a sub-split point inside long sentences


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def get_device() -> str:
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


# ── Step 1: Load audio ────────────────────────────────────────────────────────

def load_audio(wav_path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Load WAV, return (wav_48k, wav_16k) as float32 numpy arrays."""
    sr, wav = wavfile.read(wav_path)
    wav = wav.astype(np.float32) / 32768.0

    if wav.ndim > 1:
        wav = wav.mean(axis=1)

    wav_t = torch.from_numpy(wav).unsqueeze(0)
    if sr != TARGET_SR:
        wav_t = torchaudio.functional.resample(wav_t, sr, TARGET_SR)

    wav_48k = wav_t.squeeze(0).numpy()
    wav_16k = torchaudio.functional.resample(wav_t, TARGET_SR, INTERNAL_SR).squeeze(0).numpy()

    return wav_48k, wav_16k


# ── Step 2: Diarization ───────────────────────────────────────────────────────

def load_diarizer(device: str, hf_token: str):
    from pyannote.audio import Pipeline
    pipeline = Pipeline.from_pretrained(
        "pyannote/speaker-diarization-3.1",
        use_auth_token=hf_token,
    )
    pipeline.to(torch.device(device))
    return pipeline


def run_diarization(wav_16k_path: str, pipeline) -> list[dict]:
    """Run pyannote diarization; discard overlapping regions."""
    diarization = pipeline(wav_16k_path)
    annotation = (
        diarization.speaker_diarization
        if hasattr(diarization, "speaker_diarization")
        else diarization
    )

    turns = []
    for turn, _, speaker in annotation.itertracks(yield_label=True):
        turns.append({"start": round(turn.start, 3), "end": round(turn.end, 3), "speaker": speaker})

    turns.sort(key=lambda t: t["start"])
    clean_turns = []
    for i, turn in enumerate(turns):
        overlaps = any(
            j != i and other["start"] < turn["end"] and other["end"] > turn["start"]
            for j, other in enumerate(turns)
        )
        if not overlaps:
            clean_turns.append(turn)

    return clean_turns


def filter_rare_speakers(turns: list[dict], min_speaker_s: float) -> list[dict]:
    totals: dict[str, float] = defaultdict(float)
    for t in turns:
        totals[t["speaker"]] += t["end"] - t["start"]

    kept = {spk for spk, dur in totals.items() if dur >= min_speaker_s}

    for spk, dur in sorted(totals.items()):
        log.info(f"    {spk}: {dur:.1f}s  [{'keep' if spk in kept else 'drop'}]")

    return [t for t in turns if t["speaker"] in kept]


# ── Step 3: Speaker embeddings ────────────────────────────────────────────────

def load_embedding_model(device: str, hf_token: str):
    try:
        from pyannote.audio import Model, Inference
        model = Model.from_pretrained("pyannote/embedding", use_auth_token=hf_token)
        inference = Inference(model, window="whole")
        inference.to(torch.device(device))
        return inference
    except Exception as e:
        log.warning(f"Could not load embedding model: {e}")
        return None


def extract_speaker_embeddings(
    wav_16k: np.ndarray,
    turns: list[dict],
    embedding_model,
) -> dict[str, list[float]]:
    """Extract a 192-dim ECAPA-TDNN embedding for each speaker's longest turn."""
    longest: dict[str, dict] = {}
    for t in turns:
        spk = t["speaker"]
        dur = t["end"] - t["start"]
        if spk not in longest or dur > longest[spk]["dur"]:
            longest[spk] = {"start": t["start"], "end": t["end"], "dur": dur}

    embeddings = {}
    for spk, info in longest.items():
        start_i = int(info["start"] * INTERNAL_SR)
        end_i   = int(info["end"]   * INTERNAL_SR)
        segment_wav = wav_16k[start_i:end_i]

        if len(segment_wav) < INTERNAL_SR:
            continue

        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
            tmp_path = f.name
        int16 = (segment_wav * 32768).clip(-32768, 32767).astype(np.int16)
        wavfile.write(tmp_path, INTERNAL_SR, int16)

        try:
            emb = embedding_model(tmp_path)
            embeddings[spk] = emb.flatten().tolist()
        except Exception as e:
            log.warning(f"    Embedding failed for {spk}: {e}")
        finally:
            os.unlink(tmp_path)

    return embeddings


# ── Step 4: VAD ───────────────────────────────────────────────────────────────

def load_vad_model():
    model, utils = torch.hub.load(
        repo_or_dir="snakers4/silero-vad",
        model="silero_vad",
        force_reload=False,
        verbose=False,
    )
    return model, utils[0]


def run_vad(wav_16k: np.ndarray, vad_model, get_speech_timestamps, min_sil_ms: int) -> list[dict]:
    wav_t = torch.from_numpy(wav_16k)
    timestamps = get_speech_timestamps(
        wav_t,
        vad_model,
        sampling_rate=INTERNAL_SR,
        threshold=0.45,
        min_speech_duration_ms=300,
        min_silence_duration_ms=min_sil_ms,
        return_seconds=True,
    )
    return [{"start": t["start"], "end": t["end"]} for t in timestamps]


# ── Step 5: Two-tier silence classification ───────────────────────────────────

def classify_silences(vad_segs: list[dict], long_silence_ms: int) -> list[dict]:
    if not vad_segs:
        return []

    long_threshold_s = long_silence_ms / 1000.0
    result = [dict(vad_segs[0], gap_type=None, gap_ms=0)]

    for i in range(1, len(vad_segs)):
        gap_s = vad_segs[i]["start"] - vad_segs[i - 1]["end"]
        gap_type = "long" if gap_s >= long_threshold_s else "short"
        result.append(dict(vad_segs[i], gap_type=gap_type, gap_ms=round(gap_s * 1000, 1)))

    return result


# ── Step 6: Boundary snapping ─────────────────────────────────────────────────

def snap_to_vad_boundaries(
    seg_start: float, seg_end: float, vad_segs: list[dict]
) -> Optional[tuple[float, float]]:
    interior = [v for v in vad_segs if v["start"] >= seg_start and v["end"] <= seg_end]
    if not interior:
        return None
    return interior[0]["start"], interior[-1]["end"]


# ── Step 7: Sentence-first chunking ──────────────────────────────────────────

def chunk_speaker_segment(
    vad_segs: list[dict],
    seg_start: float,
    seg_end: float,
    audio_len_s: float,
    min_dur: float,
    max_dur: float,
    pad_s: float,
    long_silence_ms: int,
) -> list[tuple[float, float]]:
    """
    Split a speaker segment into TTS-quality chunks.

    Algorithm:
    1. Split at every long silence (>=long_silence_ms) — mandatory sentence boundaries.
    2. Merge short sentences; sub-split long ones at breath pauses or force-cut.
    3. Apply padding, clamped to audio boundaries.
    """
    interior = [v for v in vad_segs if v["start"] >= seg_start and v["end"] <= seg_end]
    if not interior:
        return []

    classified = classify_silences(interior, long_silence_ms)

    # 1. Split into sentences at long silence boundaries
    sentences: list[list[dict]] = []
    current_sentence = [classified[0]]

    for seg in classified[1:]:
        if seg["gap_type"] == "long":
            sentences.append(current_sentence)
            current_sentence = [seg]
        else:
            current_sentence.append(seg)
    sentences.append(current_sentence)

    def group_span(segs):
        return segs[0]["start"], segs[-1]["end"]

    # 2. Merge short sentences, sub-split long ones
    chunks = []
    merge_buffer: list[dict] = []

    for sentence in sentences:
        merge_buffer.extend(sentence)
        buf_start, buf_end = group_span(merge_buffer)
        buf_dur = buf_end - buf_start

        if buf_dur < min_dur:
            continue
        elif buf_dur <= max_dur:
            chunks.append((buf_start, buf_end))
            merge_buffer = []
        else:
            chunks.extend(_subsplit_long(merge_buffer, min_dur, max_dur))
            merge_buffer = []

    if merge_buffer:
        buf_start, buf_end = group_span(merge_buffer)
        buf_dur = buf_end - buf_start

        if buf_dur >= min_dur:
            if buf_dur <= max_dur:
                chunks.append((buf_start, buf_end))
            else:
                chunks.extend(_subsplit_long(merge_buffer, min_dur, max_dur))
        elif chunks:
            prev_start, prev_end = chunks[-1]
            if buf_end - prev_start <= max_dur:
                chunks[-1] = (prev_start, buf_end)
            else:
                chunks.append((buf_start, buf_end))

    # 3. Final check: merge short tail into previous
    if len(chunks) >= 2:
        last_start, last_end = chunks[-1]
        if last_end - last_start < min_dur:
            prev_start, prev_end = chunks[-2]
            if last_end - prev_start <= max_dur:
                chunks = chunks[:-2]
                chunks.append((prev_start, last_end))

    # Apply padding, clamped to audio boundaries
    padded = []
    for s, e in chunks:
        ps = max(0.0, s - pad_s)
        pe = min(audio_len_s, e + pad_s)
        if pe - ps > max_dur:
            pe = ps + max_dur
        padded.append((ps, pe))
    return padded


def _subsplit_long(
    vad_segs: list[dict], min_dur: float, max_dur: float
) -> list[tuple[float, float]]:
    min_break_s = MIN_BREAK_MS / 1000.0

    break_points = [
        i for i in range(1, len(vad_segs))
        if vad_segs[i]["start"] - vad_segs[i - 1]["end"] >= min_break_s
    ]

    if not break_points:
        return _force_cut(vad_segs, min_dur, max_dur)

    chunks = []
    chunk_start_idx = 0

    for bp in break_points:
        span_start = vad_segs[chunk_start_idx]["start"]
        span_end   = vad_segs[bp - 1]["end"]
        dur = span_end - span_start

        if dur > max_dur:
            chunks.extend(_force_cut(vad_segs[chunk_start_idx:bp], min_dur, max_dur))
            chunk_start_idx = bp
        elif dur >= min_dur:
            chunks.append((span_start, span_end))
            chunk_start_idx = bp

    if chunk_start_idx < len(vad_segs):
        span_start = vad_segs[chunk_start_idx]["start"]
        span_end   = vad_segs[-1]["end"]
        dur = span_end - span_start

        if dur >= min_dur:
            if dur <= max_dur:
                chunks.append((span_start, span_end))
            else:
                chunks.extend(_force_cut(vad_segs[chunk_start_idx:], min_dur, max_dur))
        elif chunks:
            prev_start, prev_end = chunks[-1]
            if span_end - prev_start <= max_dur:
                chunks[-1] = (prev_start, span_end)
            else:
                chunks.append((span_start, span_end))

    return chunks


def _force_cut(
    vad_segs: list[dict], min_dur: float, max_dur: float
) -> list[tuple[float, float]]:
    if not vad_segs:
        return []

    overall_start = vad_segs[0]["start"]
    overall_end   = vad_segs[-1]["end"]

    chunks = []
    pos = overall_start
    while pos < overall_end:
        cut_end = min(pos + max_dur, overall_end)
        if cut_end - pos >= min_dur:
            chunks.append((pos, cut_end))
        elif chunks:
            prev_start, _ = chunks.pop()
            chunks.append((prev_start, cut_end))
        pos = cut_end

    return chunks


# ── Save ──────────────────────────────────────────────────────────────────────

def save_chunk(wav_48k_slice: np.ndarray, path: Path):
    int16 = (wav_48k_slice * 32768).clip(-32768, 32767).astype(np.int16)
    wavfile.write(path, TARGET_SR, int16)


# ── Manifest helpers ──────────────────────────────────────────────────────────

def load_manifest(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {
        "created_at": datetime.utcnow().isoformat(),
        "updated_at": datetime.utcnow().isoformat(),
        "n_chunks": 0,
        "total_hours": 0.0,
        "processed_video_ids": [],
        "chunks": [],
    }


def save_manifest(path: Path, manifest: dict):
    manifest["updated_at"] = datetime.utcnow().isoformat()
    manifest["n_chunks"]   = len(manifest["chunks"])
    manifest["total_hours"] = round(
        sum(c["duration_s"] for c in manifest["chunks"]) / 3600, 4
    )
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def load_embeddings(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def save_embeddings(path: Path, embeddings: dict):
    with open(path, "w") as f:
        json.dump(embeddings, f, indent=2)


def extract_video_id(wav_path: Path) -> str:
    stem = wav_path.stem
    if "[" in stem:
        return stem.split("[")[-1].rstrip("]")[:11]
    return stem[:11]


# ── Per-file processor ────────────────────────────────────────────────────────

def process_file(
    wav_path: Path,
    output_dir: Path,
    manifest: dict,
    embeddings_all: dict,
    diarizer,
    vad_model,
    get_speech_timestamps,
    embedding_model,
    device: str,
    min_dur: float,
    max_dur: float,
    min_sil_ms: int,
    pad_ms: int,
    min_speaker_s: float,
    long_silence_ms: int,
) -> list[dict]:
    vid_id = extract_video_id(wav_path)

    if vid_id in manifest["processed_video_ids"]:
        log.info(f"  Already processed, skipping: {wav_path.name}")
        return []

    log.info(f"  Loading audio...")
    t0 = time.time()
    wav_48k, wav_16k = load_audio(wav_path)
    log.info(f"  Loaded in {time.time()-t0:.1f}s  ({len(wav_48k)/TARGET_SR:.1f}s @ 48kHz)")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        tmp_16k_path = f.name
    int16_16k = (wav_16k * 32768).clip(-32768, 32767).astype(np.int16)
    wavfile.write(tmp_16k_path, INTERNAL_SR, int16_16k)

    try:
        log.info(f"  Diarizing...")
        t0 = time.time()
        turns = run_diarization(tmp_16k_path, diarizer)
        log.info(f"  Diarized in {time.time()-t0:.1f}s — {len(set(t['speaker'] for t in turns))} speakers found")
    finally:
        os.unlink(tmp_16k_path)

    log.info(f"  Filtering speakers (min {min_speaker_s}s total)...")
    turns = filter_rare_speakers(turns, min_speaker_s)
    if not turns:
        log.warning(f"  No speakers passed the filter — skipping {wav_path.name}")
        return []

    if embedding_model is not None:
        log.info(f"  Extracting speaker embeddings...")
        spk_embeddings = extract_speaker_embeddings(wav_16k, turns, embedding_model)
        for spk, emb in spk_embeddings.items():
            embeddings_all[f"{vid_id}::{spk}"] = emb
        log.info(f"  Extracted {len(spk_embeddings)} embeddings")

    log.info(f"  Running VAD...")
    vad_segs = run_vad(wav_16k, vad_model, get_speech_timestamps, min_sil_ms)
    audio_len_s = len(wav_48k) / TARGET_SR
    pad_s = pad_ms / 1000
    log.info(f"  VAD found {len(vad_segs)} speech segments")

    new_chunks = []
    chunk_idx = 0

    for turn in tqdm(turns, desc="  Chunking speaker turns", leave=False):
        snapped = snap_to_vad_boundaries(turn["start"], turn["end"], vad_segs)
        if snapped is None:
            continue

        clean_start, clean_end = snapped
        if clean_end - clean_start < min_dur:
            continue

        boundaries = chunk_speaker_segment(
            vad_segs, clean_start, clean_end,
            audio_len_s, min_dur, max_dur, pad_s, long_silence_ms,
        )

        for start_s, end_s in boundaries:
            start_i = int(start_s * TARGET_SR)
            end_i   = int(end_s * TARGET_SR)
            chunk_wav = wav_48k[start_i:end_i]

            chunk_idx += 1
            chunk_id   = f"{vid_id}_{chunk_idx:04d}"
            chunk_file = output_dir / f"{chunk_id}.wav"
            save_chunk(chunk_wav, chunk_file)

            new_chunks.append({
                "chunk_id":    chunk_id,
                "file":        str(chunk_file),
                "source_file": str(wav_path),
                "video_id":    vid_id,
                "speaker_id":  turn["speaker"],
                "start_s":     round(start_s, 3),
                "end_s":       round(end_s, 3),
                "duration_s":  round(end_s - start_s, 3),
                "sample_rate": TARGET_SR,
            })

    log.info(f"  {len(new_chunks)} chunks saved  [{vid_id}]")
    return new_chunks


# ── Main ──────────────────────────────────────────────────────────────────────

def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    training_data_dir: Path,
    hf_token: str,
    min_dur: float,
    max_dur: float,
    min_sil_ms: int,
    pad_ms: int,
    min_speaker_s: float,
    long_silence_ms: int,
    single: Optional[Path],
):
    device = get_device()
    log.info(f"Device: {device}")

    log.info("Loading pyannote diarizer...")
    diarizer = load_diarizer(device, hf_token)

    log.info("Loading Silero VAD...")
    vad_model, get_speech_timestamps = load_vad_model()

    log.info("Loading embedding model (ECAPA-TDNN)...")
    embedding_model = load_embedding_model(device, hf_token)

    output_dir.mkdir(parents=True, exist_ok=True)
    training_data_dir.mkdir(parents=True, exist_ok=True)

    manifest_path  = training_data_dir / "manifest.json"
    manifest       = load_manifest(manifest_path)
    embeddings_path = training_data_dir / "embeddings.json"
    embeddings_all  = load_embeddings(embeddings_path)

    wav_files = [single] if single else sorted(input_dir.rglob("*.wav"))
    log.info(f"Found {len(wav_files)} WAV file(s) to process\n")

    for i, wav_path in enumerate(tqdm(wav_files, desc="Processing files"), 1):
        log.info(f"[{i}/{len(wav_files)}] {wav_path.name}")
        try:
            new_chunks = process_file(
                wav_path, output_dir, manifest, embeddings_all,
                diarizer, vad_model, get_speech_timestamps, embedding_model,
                device, min_dur, max_dur, min_sil_ms, pad_ms,
                min_speaker_s, long_silence_ms,
            )
            if new_chunks:
                manifest["chunks"].extend(new_chunks)
                manifest["processed_video_ids"].append(new_chunks[0]["video_id"])
                save_manifest(manifest_path, manifest)
                save_embeddings(embeddings_path, embeddings_all)

        except KeyboardInterrupt:
            log.info("\nInterrupted — progress saved.")
            save_manifest(manifest_path, manifest)
            save_embeddings(embeddings_path, embeddings_all)
            sys.exit(0)
        except Exception as e:
            log.error(f"  Failed: {e}", exc_info=True)
            continue

    log.info(f"\n{'='*50}")
    log.info(f"Pipeline complete")
    log.info(f"  Videos processed : {len(manifest['processed_video_ids'])}")
    log.info(f"  Total chunks     : {manifest['n_chunks']}")
    log.info(f"  Total audio      : {manifest['total_hours']:.2f} hours")
    log.info(f"  Manifest         : {manifest_path}")
    log.info(f"  Embeddings       : {embeddings_path}")
    log.info(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="Diarize → VAD → Chunk pipeline (48kHz TTS)")
    parser.add_argument("--hf-token",         type=str, default=os.environ.get("HF_TOKEN", ""),
                        help="HuggingFace token for pyannote models (or set HF_TOKEN env var)")
    parser.add_argument("--input-dir",        default="audios-denoised",  help="Root input directory (default: audios-denoised/)")
    parser.add_argument("--output-dir",       default="chunks",           help="Output directory for WAV files (default: chunks/)")
    parser.add_argument("--training-data-dir", default="training_data",   help="Directory for JSON metadata (default: training_data/)")
    parser.add_argument("--min-dur",          type=float, default=2.0,    help="Min chunk duration in seconds (default: 2.0)")
    parser.add_argument("--max-dur",          type=float, default=20.0,   help="Max chunk duration in seconds (default: 20.0)")
    parser.add_argument("--min-sil-ms",       type=int,   default=DEFAULT_MIN_SIL_MS,   help=f"Min silence for VAD in ms (default: {DEFAULT_MIN_SIL_MS})")
    parser.add_argument("--pad-ms",           type=int,   default=DEFAULT_PAD_MS,        help=f"Padding per chunk side in ms (default: {DEFAULT_PAD_MS})")
    parser.add_argument("--min-speaker-s",    type=float, default=DEFAULT_MIN_SPK_S,     help=f"Min total speaker duration to keep in seconds (default: {DEFAULT_MIN_SPK_S})")
    parser.add_argument("--long-silence-ms",  type=int,   default=DEFAULT_LONG_SIL_MS,   help=f"Silence >= this is a sentence boundary in ms (default: {DEFAULT_LONG_SIL_MS})")
    parser.add_argument("--single",           type=str,   default=None,   help="Process a single WAV file (for testing)")
    args = parser.parse_args()

    if not args.hf_token:
        log.error("HuggingFace token required. Pass --hf-token or set HF_TOKEN env var.")
        sys.exit(1)

    run_pipeline(
        input_dir         = Path(args.input_dir),
        output_dir        = Path(args.output_dir),
        training_data_dir = Path(args.training_data_dir),
        hf_token          = args.hf_token,
        min_dur           = args.min_dur,
        max_dur           = args.max_dur,
        min_sil_ms        = args.min_sil_ms,
        pad_ms            = args.pad_ms,
        min_speaker_s     = args.min_speaker_s,
        long_silence_ms   = args.long_silence_ms,
        single            = Path(args.single) if args.single else None,
    )


if __name__ == "__main__":
    main()
