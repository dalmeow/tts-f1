#!/usr/bin/env python3
"""
Emotion Labelling — calm / excited / mixed

Labels each selected chunk using prosodic features (pitch, energy, speech rate):

  1. Extract per-chunk features via librosa — cached to emotion_features.json
     for fast re-runs (use --no-extract to skip extraction and use cache only).
  2. Per global speaker: z-score normalise features and fit k-means k=2 to find
     the calm/excited boundary. Speakers with fewer than --min-speaker-chunks
     chunks fall back to the global model.
  3. Detect mixed chunks: split each chunk into N windows and measure temporal
     variance of pitch across windows. High variance overrides calm/excited.
  4. Write an `emotion` field (calm / excited / mixed) back to selected.json.

Requires 07_cluster.py to have run first (global_speaker_id needed).

Reads  : training_data/selected.json, chunks/*.wav
Writes : training_data/selected.json (adds emotion field)
         training_data/emotion_features.json (feature cache)

Usage:
    python 08_label_emotions.py
    python 08_label_emotions.py --no-extract     # use cached features
    python 08_label_emotions.py --plot           # show feature distributions
"""

import argparse
import json
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm

warnings.filterwarnings("ignore", category=UserWarning)

FEATURE_KEYS = ["pitch_mean", "pitch_std", "pitch_range", "energy_mean", "energy_std", "words_per_sec"]
N_WINDOWS = 4
MIN_VOICED_FRAMES = 5


# ── Feature extraction ────────────────────────────────────────────────────────

def extract_features(chunk: dict, chunks_dir: Path) -> dict | None:
    wav_path = chunks_dir / f"{chunk['chunk_id']}.wav"
    try:
        y, sr = librosa.load(wav_path, sr=16_000, mono=True)
    except Exception:
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f0, voiced_flag, _ = librosa.pyin(
            y, fmin=60, fmax=400, sr=sr, frame_length=1024, hop_length=256
        )
    voiced_f0 = f0[voiced_flag] if voiced_flag.sum() >= MIN_VOICED_FRAMES else np.array([])

    if len(voiced_f0) >= MIN_VOICED_FRAMES:
        pitch_mean  = float(np.mean(voiced_f0))
        pitch_std   = float(np.std(voiced_f0))
        pitch_range = float(np.ptp(voiced_f0))
    else:
        pitch_mean = pitch_std = pitch_range = float("nan")

    rms = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    energy_mean = float(np.mean(rms))
    energy_std  = float(np.std(rms))

    window_pitch_means = []
    if len(voiced_f0) >= MIN_VOICED_FRAMES:
        segments    = np.array_split(f0, N_WINDOWS)
        vf_segments = np.array_split(voiced_flag, N_WINDOWS)
        for seg_f0, seg_v in zip(segments, vf_segments):
            vf = seg_f0[seg_v]
            if len(vf) >= 2:
                window_pitch_means.append(float(np.mean(vf)))
    temporal_pitch_std = (
        float(np.std(window_pitch_means)) if len(window_pitch_means) >= 2 else float("nan")
    )

    return {
        "pitch_mean":         pitch_mean,
        "pitch_std":          pitch_std,
        "pitch_range":        pitch_range,
        "energy_mean":        energy_mean,
        "energy_std":         energy_std,
        "words_per_sec":      chunk["words_per_sec"],
        "temporal_pitch_std": temporal_pitch_std,
    }


def load_or_extract(
    chunks: list[dict],
    chunks_dir: Path,
    cache_path: Path,
    no_extract: bool,
) -> dict:
    if no_extract and cache_path.exists():
        print(f"Loading feature cache → {cache_path}")
        return json.loads(cache_path.read_text())

    existing = json.loads(cache_path.read_text()) if cache_path.exists() else {}
    pending  = [c for c in chunks if c["chunk_id"] not in existing]

    if pending:
        print(f"Extracting features for {len(pending)} chunks ({len(existing)} cached)...")
        for chunk in tqdm(pending, unit="chunk"):
            feats = extract_features(chunk, chunks_dir)
            if feats is not None:
                existing[chunk["chunk_id"]] = feats
        cache_path.write_text(json.dumps(existing, indent=2))
        print(f"Saved feature cache → {cache_path}")
    else:
        print(f"All features cached ({len(existing)} chunks)")

    return existing


# ── Clustering ────────────────────────────────────────────────────────────────

def fit_speaker_model(feature_matrix: np.ndarray):
    """Fit k-means k=2; return (labels, excited_cluster_idx, scaler_mean, scaler_std)."""
    from sklearn.cluster import KMeans
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    X      = scaler.fit_transform(feature_matrix)
    km     = KMeans(n_clusters=2, random_state=42, n_init=10)
    labels = km.fit_predict(X)

    # Excited cluster = higher pitch_std + energy_mean + wps (feature indices 1, 3, 5)
    excitement_proxy = X[:, [1, 3, 5]].mean(axis=1)
    excited_cluster  = int(labels[excitement_proxy == excitement_proxy.max()][0])

    return labels, excited_cluster, scaler.mean_, scaler.scale_


def compute_mixed_threshold(
    features: dict,
    chunk_ids: list[str],
    percentile: float = 75.0,
) -> float:
    tps = [
        features[cid]["temporal_pitch_std"]
        for cid in chunk_ids
        if cid in features and not np.isnan(features[cid]["temporal_pitch_std"])
    ]
    return float(np.percentile(tps, percentile)) if tps else float("inf")


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="Label chunks as calm/excited/mixed")
    parser.add_argument("--chunks-dir",          type=Path, default=Path("chunks"))
    parser.add_argument("--training-data-dir",   type=Path, default=Path("training_data"))
    parser.add_argument("--no-extract",          action="store_true",
                        help="Use cached features only, skip extraction")
    parser.add_argument("--mixed-percentile",    type=float, default=75.0,
                        help="Percentile of temporal_pitch_std to use as mixed threshold (default: 75)")
    parser.add_argument("--min-speaker-chunks",  type=int, default=20,
                        help="Min chunks per speaker to fit own model; else use global (default: 20)")
    parser.add_argument("--plot",                action="store_true",
                        help="Plot per-speaker feature distributions")
    args = parser.parse_args()

    tdir          = args.training_data_dir
    selected_path = tdir / "selected.json"
    cache_path    = tdir / "emotion_features.json"

    chunks = json.loads(selected_path.read_text())
    print(f"Loaded {len(chunks)} chunks")

    features = load_or_extract(chunks, args.chunks_dir, cache_path, args.no_extract)

    valid_chunks = [
        c for c in chunks
        if c["chunk_id"] in features
        and not any(np.isnan(v) for v in [features[c["chunk_id"]][k] for k in FEATURE_KEYS])
    ]
    print(f"Valid chunks for clustering: {len(valid_chunks)}/{len(chunks)}")

    all_matrix = np.array([[features[c["chunk_id"]][k] for k in FEATURE_KEYS] for c in valid_chunks])
    global_labels, global_excited, global_mean, global_std = fit_speaker_model(all_matrix)

    speaker_chunks: dict[str, list[tuple[int, dict]]] = defaultdict(list)
    for i, c in enumerate(valid_chunks):
        speaker_chunks[c["global_speaker_id"]].append((i, c))

    chunk_label: dict[str, str] = {}

    for spk, items in speaker_chunks.items():
        indices   = [i for i, _ in items]
        spk_chunks = [c for _, c in items]
        spk_matrix = all_matrix[indices]

        if len(spk_chunks) >= args.min_speaker_chunks:
            labels, excited_cluster, _, _ = fit_speaker_model(spk_matrix)
            print(f"  {spk:<12} n={len(spk_chunks):>4}  own model  "
                  f"excited={int((labels == excited_cluster).sum())}  "
                  f"calm={int((labels != excited_cluster).sum())}")
        else:
            from sklearn.cluster import KMeans
            X  = (spk_matrix - global_mean) / global_std
            km = KMeans(n_clusters=2, random_state=42, n_init=10)
            labels = km.fit_predict(X)
            exc_proxy = X[:, [1, 3, 5]].mean(axis=1)
            excited_cluster = int(labels[exc_proxy == exc_proxy.max()][0])
            print(f"  {spk:<12} n={len(spk_chunks):>4}  global fallback  "
                  f"excited={int((labels == excited_cluster).sum())}  "
                  f"calm={int((labels != excited_cluster).sum())}")

        for (_, c), lbl in zip(items, labels):
            chunk_label[c["chunk_id"]] = "excited" if lbl == excited_cluster else "calm"

    mixed_threshold = compute_mixed_threshold(
        features, [c["chunk_id"] for c in valid_chunks], args.mixed_percentile
    )
    print(f"\nMixed threshold (p{args.mixed_percentile:.0f} temporal_pitch_std): {mixed_threshold:.2f} Hz")

    n_mixed = 0
    for c in valid_chunks:
        cid = c["chunk_id"]
        tps = features[cid].get("temporal_pitch_std", float("nan"))
        if not np.isnan(tps) and tps > mixed_threshold:
            chunk_label[cid] = "mixed"
            n_mixed += 1

    label_counts = Counter(chunk_label.values())
    total = len(valid_chunks)
    print(f"\nEmotion distribution:")
    for lbl in ["calm", "excited", "mixed"]:
        n = label_counts[lbl]
        print(f"  {lbl:<8} {n:>5}  ({n/total*100:.1f}%)")

    n_assigned = 0
    for chunk in chunks:
        cid = chunk["chunk_id"]
        chunk["emotion"] = chunk_label.get(cid, "unknown")
        if chunk["emotion"] != "unknown":
            n_assigned += 1

    selected_path.write_text(json.dumps(chunks, indent=2, ensure_ascii=False))
    print(f"\nWrote emotion labels to {selected_path}  ({n_assigned}/{len(chunks)} assigned)")

    if args.plot:
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        colors = {"calm": "steelblue", "excited": "tomato", "mixed": "goldenrod"}
        for ax, feat in zip(axes, ["pitch_std", "energy_mean", "words_per_sec"]):
            by_label: dict[str, list] = defaultdict(list)
            for c in valid_chunks:
                cid = c["chunk_id"]
                lbl = chunk_label.get(cid, "unknown")
                by_label[lbl].append(features[cid][feat])
            for lbl, vals in by_label.items():
                ax.hist(vals, bins=40, alpha=0.6, label=lbl, color=colors.get(lbl, "grey"))
            ax.set_title(feat)
            ax.legend()
        plt.tight_layout()
        plt.savefig("emotion_dist.png", dpi=150)
        print("Plot saved → emotion_dist.png")
        plt.show()


if __name__ == "__main__":
    main()
