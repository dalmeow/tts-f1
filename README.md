# F1 TTS Data Pipeline

Scraping and preprocessing pipeline for building a TTS dataset from Formula 1
broadcast commentary. Takes YouTube playlist URLs as input and produces
quality-filtered, speaker-labelled, emotion-annotated speech chunks ready for
TTS model training.

## Pipeline Overview

| Script | Stage | Input | Output |
|--------|-------|-------|--------|
| `01_scrape.py` | Download audio | `playlists.txt` | `audios/` |
| `02_denoise.py` | Speech enhancement | `audios/` | `audios-denoised/` |
| `03_process.py` | Diarize → VAD → Chunk | `audios-denoised/` | `chunks/`, `training_data/manifest.json`, `training_data/embeddings.json` |
| `04_asr.py` | Transcribe | `chunks/`, `training_data/manifest.json` | `training_data/transcripts.json` |
| `05_score.py` | Score quality metrics | `training_data/` | `training_data/transcripts_scored.json` |
| `06_filter.py` | Select TTS-quality chunks | `training_data/`, `chunks/` | `training_data/selected.json` |
| `07_cluster.py` | Global speaker clustering | `training_data/embeddings.json` | `training_data/selected.json` (adds `global_speaker_id`) |
| `08_label_emotions.py` | Emotion labelling | `training_data/selected.json`, `chunks/` | `training_data/selected.json` (adds `emotion`) |

## Data Layout

After a full run the directory structure looks like this:

```
.
├── audios/                     # raw downloaded WAVs, per-playlist subfolder
├── audios-denoised/            # MossFormer2 enhanced WAVs
├── chunks/                     # short speech chunks (2–20s, 48kHz WAV)
└── training_data/
    ├── manifest.json           # chunk metadata (speaker, timing, duration)
    ├── embeddings.json         # per-video ECAPA-TDNN speaker embeddings
    ├── transcripts.json        # Whisper transcripts + avg_log_prob per chunk
    ├── transcripts_scored.json # scored + ranked chunks (from 05_score.py)
    ├── align_scores.json       # MMS forced-alignment scores (from 06_filter.py)
    └── selected.json           # final selected chunks with speaker + emotion labels
```

## Setup

**Requirements:** Python 3.10+, [yt-dlp](https://github.com/yt-dlp/yt-dlp) (must be on PATH)

```bash
pip install -r requirements.txt
```

**HuggingFace token** — stage 3 uses pyannote models that require accepting their
licence agreements. Visit these pages and accept:
- https://huggingface.co/pyannote/speaker-diarization-3.1
- https://huggingface.co/pyannote/embedding

Then set your token:
```bash
export HF_TOKEN=hf_...
```

## Running the Pipeline

Each script is resume-safe — interrupted runs pick up where they left off.

### Stage 1 — Scrape

```bash
python 01_scrape.py playlists.txt
# Options: --output-dir audios --retries 3 --sleep-min 3 --sleep-max 8
```

`playlists.txt` contains one YouTube playlist URL per line (lines starting with
`#` are ignored). Only videos whose title contains "highlights" are downloaded.

### Stage 2 — Denoise

```bash
python 02_denoise.py
# Options: --input-dir audios --output-dir audios-denoised
# Single file test: --single audios/playlist/video.wav
```

Uses MossFormer2_SE_48K (ClearVoice). MossFormer2 was chosen because F1
broadcast audio contains continuous high-energy car engine noise in the
background; of the models evaluated, it handled this specific noise type
most cleanly without introducing clipping or speech artefacts. Output is
48kHz, mono, int16 WAV. Long files are processed in 20-second chunks with
1-second crossfade overlap.

### Stage 3 — Diarize / VAD / Chunk

```bash
python 03_process.py --hf-token $HF_TOKEN
# Options:
#   --input-dir audios-denoised  --output-dir chunks
#   --training-data-dir training_data
#   --min-dur 2.0  --max-dur 20.0  --min-speaker-s 120
#   --long-silence-ms 300  --pad-ms 20
```

For each audio file:
1. Diarizes with pyannote 3.1 (per-file, not global)
2. Drops speakers with < `--min-speaker-s` total seconds
3. Extracts ECAPA-TDNN embeddings for later global clustering
4. Runs Silero VAD to find speech boundaries
5. Applies sentence-first chunking: splits at silences ≥ `--long-silence-ms`,
   merges short fragments, sub-splits long ones at breath pauses

### Stage 4 — ASR

```bash
python 04_asr.py
# Options:
#   --chunks-dir chunks  --training-data-dir training_data
#   --batch-size 8  --dtype float16
#   --models openai/whisper-large-v3-turbo distil-whisper/distil-large-v3
```

Transcribes all chunks with two Whisper models. Records `avg_log_prob` (a
per-token average log-probability) alongside each transcript for downstream
quality filtering.

### Stage 5 — Score

```bash
python 05_score.py
# Options:
#   --training-data-dir training_data
#   --min-log-prob -1.0  --max-lp-diff 0.5  --max-cer 0.4
#   --min-wps 0.8  --max-wps 6.0
```

Computes CER, WER, and words-per-second between the two model transcripts.
Scores: `(turbo_log_prob + distil_log_prob) / 2 - 0.3 × CER`.
Outputs `transcripts_scored.json` sorted best-first. Useful for inspection
before committing to the harder alignment step in stage 6.

### Stage 6 — Filter

```bash
python 06_filter.py
# Options:
#   --min-logprob -0.8  --max-edit-dist 0.45
#   --min-wps 0.7  --max-wps 5.5
#   --skip-alignment           # skip MMS step (faster, less strict)
#   --load-align-scores        # reuse cached align_scores.json
#   --dry-run                  # print stats without writing output
```

Applies hard-gate filters then optionally runs MMS forced alignment
(torchaudio.pipelines.MMS_FA) to reject chunks where speech and transcript
are poorly aligned. Alignment scores are cached in `align_scores.json` so
the expensive step only runs once.

### Stage 7 — Cluster Speakers

```bash
# Step 1: inspect the embedding space
python 07_cluster.py --plot-only

# Step 2: cluster and annotate
python 07_cluster.py --min-cluster-size 5
```

Runs UMAP (cosine) + HDBSCAN on the per-video ECAPA-TDNN embeddings to
assign consistent global speaker IDs across all videos. The `global_speaker_id`
field is written back to `selected.json`.

### Stage 8 — Label Emotions

```bash
python 08_label_emotions.py
# Options:
#   --no-extract    # skip feature extraction, use cached emotion_features.json
#   --plot          # show per-speaker feature distributions
#   --mixed-percentile 75  --min-speaker-chunks 20
```

Labels each chunk as `calm`, `excited`, or `mixed` using pitch (pyin) and
energy (RMS) features extracted with librosa. K-means k=2 is fit per global
speaker; speakers with fewer than `--min-speaker-chunks` chunks fall back to
the global model. Mixed detection uses temporal variance of pitch across
N=4 windows within a chunk.

## Utility Scripts

```bash
# Chunk duration stats and histogram
python utils/check_chunks.py
python utils/check_chunks.py path/to/manifest.json
```

## Notes

**Hardware** — All stages run on CPU. Stages 3, 4, and 6 automatically use
Apple Silicon MPS or CUDA when available. Stage 4 (ASR) is the bottleneck on
CPU; a GPU gives a ~10× speedup.

**Resume safety** — All long-running stages write progress after every file or
batch. Interrupted runs can be restarted with the same command.

**Silero VAD** — Downloaded via `torch.hub` on first run; requires internet.

**MossFormer2** — The `clearvoice` library downloads the MossFormer2_SE_48K
checkpoint on first run and caches it locally. Requires internet on first use.

**Whisper models** — Downloaded from HuggingFace Hub on first use and cached
locally by the `transformers` library.
