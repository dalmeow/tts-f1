#!/usr/bin/env python3
"""
Speech Enhancement — MossFormer2_SE_48K (ClearVoice)

Batch-denoises all WAV files in an input directory using the MossFormer2_SE_48K
model from the ClearVoice library. MossFormer2 was chosen because F1 broadcast
audio contains continuous high-energy car engine noise; it handled this noise
type most cleanly without clipping or speech artefacts compared to alternatives
(meta-demucs, DNS64, DeepFilterNet3). Long files are processed in overlapping
chunks with crossfade blending to avoid boundary artefacts.

Output: 48kHz, mono, int16 WAV files mirroring the input directory structure.
A manifest.json is written to the output directory and updated incrementally so
interrupted runs can resume without reprocessing completed files.

Requirements:
    pip install clearvoice

Usage:
    python 02_denoise.py
    python 02_denoise.py --input-dir audios --output-dir audios-denoised
    python 02_denoise.py --single audios/playlist/video.wav
"""

import argparse
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
import librosa
from scipy.io import wavfile
from tqdm import tqdm
from clearvoice import ClearVoice


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)

TARGET_SR = 48000
CHUNK_SECONDS = 20
OVERLAP_SECONDS = 1


def load_manifest(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {
        "created_at"     : datetime.utcnow().isoformat(),
        "updated_at"     : datetime.utcnow().isoformat(),
        "n_files"        : 0,
        "processed_files": [],
    }


def save_manifest(path: Path, manifest: dict):
    manifest["updated_at"] = datetime.utcnow().isoformat()
    manifest["n_files"]    = len(manifest["processed_files"])
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def enhance_chunked(audio_1d: np.ndarray, cv: ClearVoice) -> np.ndarray:
    """Enhance a 1-D float32 array in chunks with crossfade blending."""
    total = len(audio_1d)
    chunk_len = CHUNK_SECONDS * TARGET_SR
    overlap = OVERLAP_SECONDS * TARGET_SR
    stride = chunk_len - overlap

    if total <= chunk_len:
        inp = audio_1d.astype(np.float32).reshape(1, -1)
        return cv(inp, False)[0, :total]

    starts = list(range(0, total - chunk_len + 1, stride))
    if starts[-1] + chunk_len < total:
        starts.append(starts[-1] + stride)
    log.info(f"  Splitting into {len(starts)} chunks ({CHUNK_SECONDS}s, {OVERLAP_SECONDS}s overlap)")

    pieces = []
    prev_tail = None

    for start in tqdm(starts, desc="  Enhancing", unit="chunk"):
        end = min(start + chunk_len, total)
        chunk = audio_1d[start:end].astype(np.float32).reshape(1, -1)
        enhanced = cv(chunk, False)[0, :end - start]
        chunk_samples = end - start

        if prev_tail is not None:
            xfade_len = min(len(prev_tail), chunk_samples)
            fade_in = np.linspace(0, 1, xfade_len, dtype=np.float32)
            crossfaded = prev_tail[:xfade_len] * (1 - fade_in) + enhanced[:xfade_len] * fade_in
            pieces.append(crossfaded)
            body_start = xfade_len
        else:
            body_start = 0

        if end < total and chunk_samples > overlap:
            pieces.append(enhanced[body_start:chunk_samples - overlap])
            prev_tail = enhanced[chunk_samples - overlap:]
        else:
            pieces.append(enhanced[body_start:])
            prev_tail = None

    return np.concatenate(pieces)


def denoise_file(
    wav_path: Path,
    output_dir: Path,
    cv: ClearVoice,
    output_name: Optional[str] = None,
) -> Path:
    audio, sr = sf.read(str(wav_path))

    if sr != TARGET_SR:
        log.info(f"  Resampling {sr} -> {TARGET_SR} Hz")
        audio = librosa.resample(audio, orig_sr=sr, target_sr=TARGET_SR)

    if audio.ndim == 2:
        audio = audio.mean(axis=1)
    audio = audio.astype(np.float32)

    enhanced = enhance_chunked(audio, cv)

    out_path = output_dir / (output_name or wav_path.name)
    out = (enhanced * 32768).clip(-32768, 32767).astype(np.int16)
    wavfile.write(str(out_path), TARGET_SR, out)

    return out_path


def run_pipeline(
    input_dir: Path,
    output_dir: Path,
    single: Optional[Path],
    output_name: Optional[str] = None,
):
    log.info("Loading MossFormer2_SE_48K model...")
    cv = ClearVoice(task='speech_enhancement', model_names=['MossFormer2_SE_48K'])
    log.info("Model loaded")

    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    manifest      = load_manifest(manifest_path)

    wav_files = [single] if single else sorted(input_dir.rglob("*.wav"))
    log.info(f"Found {len(wav_files)} WAV file(s) to process\n")

    for i, wav_path in enumerate(wav_files, 1):
        if str(wav_path) in manifest["processed_files"]:
            log.info(f"[{i}/{len(wav_files)}] Skipping (already done): {wav_path.name}")
            continue

        log.info(f"[{i}/{len(wav_files)}] {wav_path.name}")
        t0 = time.time()

        try:
            name = output_name if (single and output_name) else None
            out_path = denoise_file(wav_path, output_dir, cv, output_name=name)
            elapsed  = time.time() - t0
            log.info(f"  Done in {elapsed:.1f}s -> {out_path.name}")

            manifest["processed_files"].append(str(wav_path))
            save_manifest(manifest_path, manifest)

        except KeyboardInterrupt:
            log.info("\nInterrupted — progress saved.")
            save_manifest(manifest_path, manifest)
            sys.exit(0)
        except Exception as e:
            log.error(f"  Failed: {e}", exc_info=True)
            continue

    log.info(f"\n{'='*50}")
    log.info(f"Denoising complete")
    log.info(f"  Files processed : {manifest['n_files']}")
    log.info(f"  Output dir      : {output_dir}")
    log.info(f"  Manifest        : {manifest_path}")
    log.info(f"{'='*50}")


def main():
    parser = argparse.ArgumentParser(description="MossFormer2_SE_48K batch speech enhancement")
    parser.add_argument("--input-dir",   default="audios",          help="Root input directory (default: audios/)")
    parser.add_argument("--output-dir",  default="audios-denoised", help="Output directory (default: audios-denoised/)")
    parser.add_argument("--single",      type=str, default=None,    help="Process a single WAV file")
    parser.add_argument("--output-name", type=str, default=None,    help="Output filename (only with --single)")
    args = parser.parse_args()

    run_pipeline(
        input_dir   = Path(args.input_dir),
        output_dir  = Path(args.output_dir),
        single      = Path(args.single) if args.single else None,
        output_name = args.output_name,
    )


if __name__ == "__main__":
    main()
