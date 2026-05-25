#!/usr/bin/env python3
"""
ASR Transcription — Whisper large-v3-turbo + distil-large-v3

Transcribes all audio chunks produced by 03_process.py using two Whisper models
and records per-token average log-probabilities for downstream quality filtering.

Reads  : training_data/manifest.json, chunks/*.wav
Writes : training_data/transcripts.json  (resume-safe, saved after every batch)

The output transcripts.json has this structure per chunk:
  {
    "chunk_id": {
      "openai/whisper-large-v3-turbo":    {"text": "...", "avg_log_prob": -0.12, "n_tokens": 18},
      "distil-whisper/distil-large-v3":   {"text": "...", "avg_log_prob": -0.15, "n_tokens": 17}
    }
  }

Usage:
    python 04_asr.py
    python 04_asr.py --batch-size 16 --dtype float32
    python 04_asr.py --models openai/whisper-large-v3-turbo --limit 100
"""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torchaudio
import torchaudio.functional as F
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODELS = [
    "openai/whisper-large-v3-turbo",
    "distil-whisper/distil-large-v3",
]
TARGET_SR = 16_000


def load_manifest(training_data_dir: Path) -> list[dict]:
    manifest = json.loads((training_data_dir / "manifest.json").read_text())
    return manifest["chunks"]


def load_transcripts(path: Path) -> dict:
    if path.exists():
        return json.loads(path.read_text())
    return {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "n_transcribed": 0,
        "models": [],
        "transcripts": {},
    }


def save_transcripts(data: dict, path: Path) -> None:
    data["updated_at"] = datetime.now(timezone.utc).isoformat()
    data["n_transcribed"] = sum(
        1 for t in data["transcripts"].values() if len(t) == len(data["models"])
    )
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False))


def transcribe_batch(
    batch_chunks: list[dict],
    processor,
    model,
    device: torch.device,
    dtype: torch.dtype,
    chunks_dir: Path,
) -> list[dict]:
    """Transcribe a batch of chunks; return list of {text, avg_log_prob, n_tokens}."""
    waveforms = []
    for chunk in batch_chunks:
        wav_path = chunks_dir / f"{chunk['chunk_id']}.wav"
        waveform, sr = torchaudio.load(wav_path)
        if sr != TARGET_SR:
            waveform = F.resample(waveform, sr, TARGET_SR)
        waveforms.append(waveform.squeeze(0))

    inputs = processor.feature_extractor(
        [w.numpy() for w in waveforms],
        sampling_rate=TARGET_SR,
        padding="longest",
        return_attention_mask=True,
        return_tensors="pt",
    )
    inputs = {
        k: v.to(device=device, dtype=dtype if v.dtype.is_floating_point else v.dtype)
        for k, v in inputs.items()
    }

    generate_kwargs = dict(return_dict_in_generate=True, output_scores=True)
    if getattr(model.generation_config, "is_multilingual", True):
        generate_kwargs["language"] = "en"

    with torch.no_grad():
        output = model.generate(**inputs, **generate_kwargs)

    transition_scores = model.compute_transition_scores(
        output.sequences, output.scores, normalize_logits=True
    )

    results = []
    for i in range(len(batch_chunks)):
        seq = output.sequences[i]
        n_generated = len(output.scores)
        gen_ids = seq[-n_generated:]

        token_scores = transition_scores[i]
        mask = gen_ids != processor.tokenizer.eos_token_id
        if hasattr(processor.tokenizer, "pad_token_id") and processor.tokenizer.pad_token_id is not None:
            mask &= gen_ids != processor.tokenizer.pad_token_id
        n_tokens = int(mask.sum().item())

        avg_log_prob = float(token_scores[mask].sum().item()) / n_tokens if n_tokens > 0 else 0.0
        text = processor.tokenizer.decode(gen_ids[mask], skip_special_tokens=True).strip()
        results.append({"text": text, "avg_log_prob": round(avg_log_prob, 4), "n_tokens": n_tokens})

    return results


def make_batches(
    chunks: list[dict], max_batch_size: int, max_batch_seconds: float
) -> list[list[dict]]:
    """Pack chunks sorted by duration into variable-size batches."""
    batches: list[list[dict]] = []
    current: list[dict] = []
    current_secs = 0.0
    for chunk in chunks:
        d = chunk["duration_s"]
        if current and (len(current) >= max_batch_size or current_secs + d > max_batch_seconds):
            batches.append(current)
            current = []
            current_secs = 0.0
        current.append(chunk)
        current_secs += d
    if current:
        batches.append(current)
    return batches


def run_model(
    model_id: str,
    chunks: list[dict],
    transcripts: dict,
    chunks_dir: Path,
    transcripts_path: Path,
    batch_size: int,
    requested_dtype: torch.dtype = torch.float16,
) -> None:
    pending = [
        c for c in chunks
        if model_id not in transcripts["transcripts"].get(c["chunk_id"], {})
    ]
    if not pending:
        print(f"  All {len(chunks)} chunks already transcribed for {model_id}")
        return

    pending.sort(key=lambda c: c["duration_s"])
    print(f"  {len(pending)} chunks to transcribe for {model_id}")

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    dtype = requested_dtype
    try:
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        model.eval()
    except RuntimeError:
        print("  float16 failed, falling back to float32")
        dtype = torch.float32
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(
            model_id, torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        model.eval()

    if model_id not in transcripts["models"]:
        transcripts["models"].append(model_id)

    durations = [c["duration_s"] for c in pending]
    median_dur = sorted(durations)[len(durations) // 2]
    max_batch_seconds = batch_size * median_dur
    batches = make_batches(pending, batch_size, max_batch_seconds)
    print(f"  {len(batches)} batches (sizes {len(batches[0])}..{len(batches[-1])}, budget {max_batch_seconds:.0f}s)")

    t0 = time.time()
    done = 0
    for batch in batches:
        results = transcribe_batch(batch, processor, model, device, dtype, chunks_dir)

        for chunk, result in zip(batch, results):
            cid = chunk["chunk_id"]
            if cid not in transcripts["transcripts"]:
                transcripts["transcripts"][cid] = {}
            transcripts["transcripts"][cid][model_id] = result

        save_transcripts(transcripts, transcripts_path)

        done += len(batch)
        elapsed = time.time() - t0
        rate = done / elapsed
        eta = (len(pending) - done) / rate if rate > 0 else 0
        print(
            f"    [{done}/{len(pending)}] batch={len(batch)}, {rate:.1f} chunks/s, ETA {eta/60:.1f}m",
            flush=True,
        )

    del model, processor
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    print(f"  Done with {model_id} ({time.time() - t0:.0f}s)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Transcribe chunks with Whisper models")
    parser.add_argument("--chunks-dir",        type=Path, default=Path("chunks"),
                        help="Directory containing WAV files (default: chunks/)")
    parser.add_argument("--training-data-dir", type=Path, default=Path("training_data"),
                        help="Directory containing manifest.json and transcripts.json (default: training_data/)")
    parser.add_argument("--batch-size",        type=int,  default=8)
    parser.add_argument("--models",            nargs="+", default=MODELS)
    parser.add_argument("--limit",             type=int,  default=0,
                        help="Only process first N chunks (0 = all)")
    parser.add_argument("--dtype",             choices=["float16", "float32"], default="float16")
    args = parser.parse_args()

    chunks = load_manifest(args.training_data_dir)
    if args.limit > 0:
        chunks = chunks[:args.limit]
    print(f"Manifest: {len(chunks)} chunks")

    transcripts_path = args.training_data_dir / "transcripts.json"
    transcripts = load_transcripts(transcripts_path)

    for model_id in args.models:
        print(f"\nModel: {model_id}")
        run_model(
            model_id, chunks, transcripts, args.chunks_dir, transcripts_path,
            args.batch_size, getattr(torch, args.dtype),
        )

    total = len(chunks)
    complete = sum(
        1 for c in chunks
        if all(m in transcripts["transcripts"].get(c["chunk_id"], {}) for m in args.models)
    )
    print(f"\nSummary: {complete}/{total} chunks fully transcribed")
    print(f"Output:  {transcripts_path}")


if __name__ == "__main__":
    main()
