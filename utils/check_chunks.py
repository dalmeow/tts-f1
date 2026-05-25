#!/usr/bin/env python3
"""Quick stats and duration histogram for training_data/manifest.json.

Usage:
    python utils/check_chunks.py
    python utils/check_chunks.py path/to/manifest.json
"""

import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

manifest_path = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("training_data/manifest.json")
m = json.load(open(manifest_path))

durs     = [c["duration_s"] for c in m["chunks"]]
speakers = set(c["speaker_id"] for c in m["chunks"])

print(f"Manifest:     {manifest_path}")
print(f"Chunks:       {len(durs)}")
print(f"Speakers:     {len(speakers)}  {sorted(speakers)}")
print(f"Total audio:  {sum(durs)/60:.1f} min  ({sum(durs)/3600:.2f} hr)")
print(f"Duration:     {min(durs):.1f}s – {max(durs):.1f}s  (mean {sum(durs)/len(durs):.1f}s)")
print(f"Sample rate:  {m['chunks'][0].get('sample_rate', 'N/A')}")

under5  = sum(1 for d in durs if d <= 5)
under10 = sum(1 for d in durs if d <= 10)
over15  = sum(1 for d in durs if d > 15)
print(f"<= 5s:  {under5}/{len(durs)}  ({100*under5/len(durs):.0f}%)")
print(f"<= 10s: {under10}/{len(durs)}  ({100*under10/len(durs):.0f}%)")
print(f"> 15s:  {over15}/{len(durs)}  ({100*over15/len(durs):.0f}%)")

by_dur = sorted(m["chunks"], key=lambda c: c["duration_s"])
print(f"\nShortest 3:")
for c in by_dur[:3]:
    print(f"  {c['chunk_id']}  {c['duration_s']:.1f}s  ({c['speaker_id']})")
print(f"Longest 3:")
for c in by_dur[-3:]:
    print(f"  {c['chunk_id']}  {c['duration_s']:.1f}s  ({c['speaker_id']})")

fig, ax = plt.subplots(figsize=(8, 4))
bins = np.arange(0, 23, 1)
ax.hist(durs, bins=bins, edgecolor="white", alpha=0.85)
ax.set_xlabel("Chunk duration (s)")
ax.set_ylabel("Count")
ax.set_title(f"Chunk duration distribution  (n={len(durs)})")
ax.axvline(2, color="red", ls="--", lw=1, label="min_dur (2s)")
ax.axvline(21, color="red", ls="--", lw=1, label="max_dur (20s)")
ax.set_xlim(0, 22)
ax.legend()
plt.tight_layout()

out = Path("duration_hist.png")
fig.savefig(out, dpi=150)
print(f"\nHistogram saved to {out}")
plt.show()
