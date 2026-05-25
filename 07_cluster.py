#!/usr/bin/env python3
"""
Global Speaker Clustering — UMAP + HDBSCAN

Clusters per-video ECAPA-TDNN speaker embeddings (produced by 03_process.py)
into global speaker identities across all videos, then writes a
global_speaker_id field to selected.json.

Run in two steps:
  1. Visualise the embedding space to choose a clustering threshold:
       python 07_cluster.py --plot-only

  2. Cluster and annotate selected.json:
       python 07_cluster.py --min-cluster-size 5

Reads  : training_data/embeddings.json, training_data/selected.json
Writes : training_data/selected.json (adds global_speaker_id per chunk)
         speaker_umap.png

Usage:
    python 07_cluster.py --plot-only
    python 07_cluster.py --min-cluster-size 5
    python 07_cluster.py --min-cluster-size 5 --plot-out plots/umap.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load_embeddings(path: Path) -> tuple[list[str], np.ndarray]:
    data = json.loads(path.read_text())
    keys = list(data.keys())
    matrix = np.array([data[k] for k in keys], dtype=np.float32)
    return keys, matrix


def reduce_umap(matrix: np.ndarray, n_components: int = 2, **kwargs) -> np.ndarray:
    import umap
    reducer = umap.UMAP(n_components=n_components, metric="cosine", random_state=42, **kwargs)
    return reducer.fit_transform(matrix)


def plot_embeddings(
    embedding_2d: np.ndarray,
    labels: np.ndarray | None,
    keys: list[str],
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(12, 9))

    if labels is None:
        ax.scatter(embedding_2d[:, 0], embedding_2d[:, 1], s=30, alpha=0.7)
    else:
        unique = sorted(set(labels))
        cmap = plt.cm.get_cmap("tab20", len(unique))
        for i, lbl in enumerate(unique):
            mask = labels == lbl
            color = "grey" if lbl == -1 else cmap(i)
            name  = "noise" if lbl == -1 else f"spk_{lbl:02d}"
            ax.scatter(
                embedding_2d[mask, 0], embedding_2d[mask, 1],
                s=40, alpha=0.8, color=color, label=f"{name} (n={mask.sum()})"
            )

    for i, key in enumerate(keys):
        if i % max(1, len(keys) // 40) == 0:
            ax.annotate(key.split("::")[1], (embedding_2d[i, 0], embedding_2d[i, 1]),
                        fontsize=5, alpha=0.6)

    ax.set_title("Speaker embeddings — UMAP (cosine)")
    ax.legend(loc="best", fontsize=7, ncol=2)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Plot saved → {out_path}")
    plt.show()


def cluster_hdbscan(matrix: np.ndarray, min_cluster_size: int) -> np.ndarray:
    from sklearn.cluster import HDBSCAN
    from sklearn.preprocessing import normalize
    normed = normalize(matrix)
    clusterer = HDBSCAN(min_cluster_size=min_cluster_size, metric="euclidean")
    return clusterer.fit_predict(normed)


def assign_global_speakers(
    selected_path: Path,
    keys: list[str],
    labels: np.ndarray,
) -> None:
    from collections import Counter

    # Remap so GLOBAL_00 = largest cluster
    cluster_ids = [l for l in labels if l != -1]
    size_order   = [cid for cid, _ in Counter(cluster_ids).most_common()]
    remap        = {old: new for new, old in enumerate(size_order)}

    lookup: dict[tuple[str, str], str] = {}
    for key, lbl in zip(keys, labels):
        video_id, speaker_id = key.split("::")
        global_id = "noise" if lbl == -1 else f"GLOBAL_{remap[lbl]:02d}"
        lookup[(video_id, speaker_id)] = global_id

    selected = json.loads(selected_path.read_text())
    n_assigned = 0
    for chunk in selected:
        key = (chunk["video_id"], chunk["speaker_id"])
        chunk["global_speaker_id"] = lookup.get(key, "unknown")
        if chunk["global_speaker_id"] != "unknown":
            n_assigned += 1

    selected_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False))
    print(f"Assigned global_speaker_id to {n_assigned}/{len(selected)} chunks → {selected_path}")

    counts = Counter(lookup.values())
    print("\nGlobal speaker cluster sizes:")
    for spk, count in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"  {spk:<12} {count:>4} per-video entries")


def main() -> None:
    parser = argparse.ArgumentParser(description="Global speaker clustering via UMAP + HDBSCAN")
    parser.add_argument("--training-data-dir", type=Path, default=Path("training_data"))
    parser.add_argument("--plot-only",         action="store_true",
                        help="Only produce UMAP plot, skip clustering")
    parser.add_argument("--min-cluster-size",  type=int, default=5,
                        help="HDBSCAN min_cluster_size (default: 5)")
    parser.add_argument("--plot-out",          type=Path, default=Path("speaker_umap.png"))
    args = parser.parse_args()

    keys, matrix = load_embeddings(args.training_data_dir / "embeddings.json")
    print(f"Loaded {len(keys)} speaker embeddings (dim={matrix.shape[1]})")

    print("Running UMAP...")
    embedding_2d = reduce_umap(matrix)

    if args.plot_only:
        plot_embeddings(embedding_2d, None, keys, args.plot_out)
        return

    print(f"Clustering with HDBSCAN (min_cluster_size={args.min_cluster_size})...")
    labels = cluster_hdbscan(matrix, args.min_cluster_size)
    n_clusters = len(set(labels) - {-1})
    n_noise    = (labels == -1).sum()
    print(f"Found {n_clusters} clusters, {n_noise} noise points")

    plot_embeddings(embedding_2d, labels, keys, args.plot_out)
    assign_global_speakers(args.training_data_dir / "selected.json", keys, labels)


if __name__ == "__main__":
    main()
