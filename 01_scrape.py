#!/usr/bin/env python3
"""
YouTube Playlist Audio Scraper

Reads a txt file of newline-separated playlist URLs, downloads audio as WAV,
organises output into per-playlist folders, logs a download manifest, and
handles retries with polite rate-limiting.

Only videos whose title contains "highlights" (case-insensitive) are downloaded.
The manifest is saved after every video so progress is never lost on interruption.

Usage:
    python 01_scrape.py playlists.txt
    python 01_scrape.py playlists.txt --output-dir audios --retries 3
    python 01_scrape.py playlists.txt --sleep-min 5 --sleep-max 12
"""

import argparse
import json
import logging
import os
import re
import subprocess
import sys
import time
import random
from datetime import datetime
from pathlib import Path


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[logging.StreamHandler(sys.stdout)],
)
log = logging.getLogger(__name__)


def slugify(text: str) -> str:
    """Turn an arbitrary string into a safe directory name."""
    text = text.lower().strip()
    text = re.sub(r"[^\w\s-]", "", text)
    text = re.sub(r"[\s_-]+", "-", text)
    text = re.sub(r"^-+|-+$", "", text)
    return text[:80]


def get_playlist_title(url: str) -> str:
    """Fetch the playlist title using yt-dlp without downloading anything."""
    try:
        result = subprocess.run(
            ["yt-dlp", "--flat-playlist", "--print", "playlist_title",
             "--playlist-items", "1", url],
            capture_output=True, text=True, timeout=30
        )
        title = result.stdout.strip().splitlines()[0] if result.stdout.strip() else ""
        if title and title != "NA":
            return title
    except Exception as e:
        log.warning(f"Could not fetch playlist title: {e}")
    return re.sub(r"[^a-zA-Z0-9]", "-", url.split("list=")[-1])[:40]


def read_playlists(path: str) -> list[str]:
    """Read non-empty, non-comment lines from the playlists txt file."""
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]
    return lines


def load_manifest(path: Path) -> dict:
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"playlist_url": "", "playlist_title": "", "downloaded": [], "failed": []}


def save_manifest(path: Path, manifest: dict):
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def download_playlist(
    playlist_url: str,
    output_root: Path,
    logs_dir: Path,
    retries: int = 3,
    sleep_min: float = 3.0,
    sleep_max: float = 8.0,
):
    playlist_title = get_playlist_title(playlist_url)
    folder_name = slugify(playlist_title)
    audio_dir = output_root / folder_name
    audio_dir.mkdir(parents=True, exist_ok=True)

    archive_file = logs_dir / f"{folder_name}_archive.txt"
    manifest_file = logs_dir / f"{folder_name}_manifest.json"

    manifest = load_manifest(manifest_file)
    manifest["playlist_url"] = playlist_url
    manifest["playlist_title"] = playlist_title

    log.info(f"Playlist : {playlist_title!r}")
    log.info(f"Output   : {audio_dir}")
    log.info(f"Archive  : {archive_file}")

    log.info("Fetching playlist index...")
    index_result = subprocess.run(
        ["yt-dlp", "--flat-playlist",
         "--print", "%(id)s\t%(title)s\t%(duration)s",
         playlist_url],
        capture_output=True, text=True, timeout=120
    )
    entries = []
    for line in index_result.stdout.strip().splitlines():
        parts = line.split("\t")
        if len(parts) >= 2:
            entries.append({
                "id": parts[0],
                "title": parts[1],
                "duration": int(parts[2]) if len(parts) > 2 and parts[2].isdigit() else None,
            })

    log.info(f"Found {len(entries)} videos in playlist")
    entries = [e for e in entries if "highlights" in e["title"].lower()]
    log.info(f"  → {len(entries)} match 'highlights' filter")

    already_downloaded = {e["id"] for e in manifest["downloaded"]}
    previously_failed = {e["id"] for e in manifest["failed"]}

    for i, entry in enumerate(entries, 1):
        vid_id = entry["id"]
        vid_title = entry["title"]
        video_url = f"https://www.youtube.com/watch?v={vid_id}"

        if vid_id in already_downloaded:
            log.info(f"[{i}/{len(entries)}] Skip (already done): {vid_title}")
            continue

        log.info(f"[{i}/{len(entries)}] Downloading: {vid_title} [{vid_id}]")

        success = False
        last_error = ""

        for attempt in range(1, retries + 1):
            if attempt > 1:
                backoff = 2 ** attempt + random.uniform(0, 2)
                log.info(f"  Retry {attempt}/{retries} in {backoff:.1f}s...")
                time.sleep(backoff)

            outtmpl = str(audio_dir / "%(title)s-[%(id)s].%(ext)s")

            cmd = [
                "yt-dlp",
                "--extract-audio",
                "--audio-format", "wav",
                "--audio-quality", "0",
                "--output", outtmpl,
                "--download-archive", str(archive_file),
                "--sleep-interval", str(int(sleep_min)),
                "--max-sleep-interval", str(int(sleep_max)),
                "--no-playlist",
                "--embed-metadata",
                "--no-overwrites",
                "--ignore-errors",
                "--match-filter", "title~=(?i)highlights",
                video_url,
            ]

            result = subprocess.run(cmd, capture_output=True, text=True)

            if result.returncode == 0:
                success = True
                break
            else:
                last_error = result.stderr.strip().splitlines()[-1] if result.stderr.strip() else "unknown error"
                log.warning(f"  Attempt {attempt} failed: {last_error}")

        output_file = None
        for f in audio_dir.iterdir():
            if vid_id in f.name and f.suffix == ".wav":
                output_file = str(f)
                break

        timestamp = datetime.utcnow().isoformat()

        if success:
            log.info(f"  ✓ Saved: {output_file}")
            manifest["downloaded"].append({
                "id": vid_id,
                "title": vid_title,
                "url": video_url,
                "file": output_file,
                "duration_seconds": entry["duration"],
                "downloaded_at": timestamp,
            })
            manifest["failed"] = [e for e in manifest["failed"] if e["id"] != vid_id]
        else:
            log.error(f"  ✗ Failed after {retries} attempts: {vid_title}")
            if vid_id not in previously_failed:
                manifest["failed"].append({
                    "id": vid_id,
                    "title": vid_title,
                    "url": video_url,
                    "error": last_error,
                    "failed_at": timestamp,
                })

        save_manifest(manifest_file, manifest)

        sleep_time = random.uniform(sleep_min, sleep_max)
        log.info(f"  Sleeping {sleep_time:.1f}s...")
        time.sleep(sleep_time)

    n_done = len(manifest["downloaded"])
    n_fail = len(manifest["failed"])
    log.info(f"\n{'─'*50}")
    log.info(f"Playlist done: {playlist_title!r}")
    log.info(f"  Downloaded : {n_done}")
    log.info(f"  Failed     : {n_fail}")
    if n_fail:
        log.info(f"  Failed IDs : {[e['id'] for e in manifest['failed']]}")
    log.info(f"  Manifest   : {manifest_file}")
    log.info(f"{'─'*50}\n")


def main():
    parser = argparse.ArgumentParser(description="Scrape YouTube playlists to WAV audio.")
    parser.add_argument("playlists_file", help="Path to txt file with playlist URLs (one per line)")
    parser.add_argument("--output-dir", default="audios", help="Root output directory (default: audios/)")
    parser.add_argument("--logs-dir", default="logs", help="Directory for manifests and archives (default: logs/)")
    parser.add_argument("--retries", type=int, default=3, help="Retry attempts per video (default: 3)")
    parser.add_argument("--sleep-min", type=float, default=3.0, help="Min sleep between downloads in seconds (default: 3)")
    parser.add_argument("--sleep-max", type=float, default=8.0, help="Max sleep between downloads in seconds (default: 8)")
    args = parser.parse_args()

    playlists_file = Path(args.playlists_file)
    if not playlists_file.exists():
        log.error(f"Playlists file not found: {playlists_file}")
        sys.exit(1)

    output_root = Path(args.output_dir)
    logs_dir = Path(args.logs_dir)
    logs_dir.mkdir(parents=True, exist_ok=True)

    urls = read_playlists(str(playlists_file))
    if not urls:
        log.error("No URLs found in playlists file.")
        sys.exit(1)

    log.info(f"Found {len(urls)} playlist(s) to process\n")

    for idx, url in enumerate(urls, 1):
        log.info(f"══ Playlist {idx}/{len(urls)}: {url} ══")
        try:
            download_playlist(
                playlist_url=url,
                output_root=output_root,
                logs_dir=logs_dir,
                retries=args.retries,
                sleep_min=args.sleep_min,
                sleep_max=args.sleep_max,
            )
        except KeyboardInterrupt:
            log.info("\nInterrupted by user. Progress saved in manifest.")
            sys.exit(0)
        except Exception as e:
            log.error(f"Unexpected error on playlist {url}: {e}", exc_info=True)
            continue

    log.info("All playlists processed.")


if __name__ == "__main__":
    main()
