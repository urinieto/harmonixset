"""Searches YouTube for the recordings of the dataset, and downloads audio.

    python find_candidates.py [FILE_ID ...] --out candidates.csv

Only metadata is used here: it ranks what to try first, and align.py decides.
"""

import argparse
import csv
import glob
import os
import re

import pandas as pd
import yt_dlp

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../dataset")
AUDIO_DIR = os.path.join(DATASET, "youtube_audio")

# Versions that we don't want, unless the title of the track asks for them
OTHER_VERSIONS = ("live", "cover", "karaoke", "remix", "instrumental", "acoustic",
                  "sped up", "slowed", "nightcore", "reaction", "tutorial", "lesson",
                  "8d", "remake", "mashup", "drum", "bass boosted", "dance central",
                  "just dance", "rock band", "guitar hero")


class Blocked(Exception):
    """YouTube is refusing our requests: continuing would make it worse."""


def check_blocked(message):
    if re.search(r"HTTP Error 429|not a bot|rate-limited|try again later", str(message), re.I):
        raise Blocked(str(message)[:200])


def video_id(url):
    m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", str(url))
    return m.group(1) if m else None


def words(s):
    s = re.sub(r"\(.*?\)|\[.*?\]|\bfeat.*|\bft\..*", " ", str(s).lower())
    return set(re.findall(r"\w+", s.replace("'", "")))


def rank(entry, title, artist):
    """Higher is better. Label-provided audio ("Topic" channels) is preferred over
    videos, which often add intros, breaks or sound effects."""
    name = (entry.get("title") or "").lower()
    channel = (entry.get("channel") or entry.get("uploader") or "").lower()
    found = words(name) | words(channel)
    score = 2.0 * len(words(title) & found) / max(len(words(title)), 1)
    score += 1.0 * len(words(artist) & found) / max(len(words(artist)), 1)
    score += 1.0 * channel.endswith("- topic")
    score += 0.7 * ("official audio" in name)
    score += 0.2 * ("lyric" in name)
    score -= 0.2 * ("official video" in name or "music video" in name)
    asked = (title + " " + artist).lower()
    score -= 1.5 * any(re.search(r"\b" + v + r"\b", name) and v not in asked
                       for v in OTHER_VERSIONS)
    duration = entry.get("duration") or 0
    score -= 3.0 * (duration < 60 or duration > 900)
    return score


def search(title, artist, n=8):
    """Returns candidates for a track, best first."""
    opts = {"quiet": True, "no_warnings": True, "extract_flat": True,
            "noprogress": True}
    found = {}
    with yt_dlp.YoutubeDL(opts) as ydl:
        for query in ("{} {}".format(artist, title),
                      "{} {} official audio".format(artist, title)):
            try:
                res = ydl.extract_info("ytsearch{}:{}".format(n, query), download=False)
            except yt_dlp.utils.DownloadError as e:
                check_blocked(e)
                continue
            for e in (res or {}).get("entries") or []:
                if e and e.get("id"):
                    found.setdefault(e["id"], e)
    out = [dict(video_id=k, title=e.get("title"), channel=e.get("channel"),
                duration=e.get("duration"), rank=round(rank(e, title, artist), 3))
           for k, e in found.items()]
    return sorted(out, key=lambda c: -c["rank"])


def download(vid, out_dir=AUDIO_DIR):
    """Downloads the audio of a video, as is. Returns its path, or None."""
    done = [f for f in glob.glob(os.path.join(glob.escape(out_dir), glob.escape(vid) + ".*"))
            if not f.endswith((".part", ".ytdl"))]
    if done:
        return done[0]
    os.makedirs(out_dir, exist_ok=True)
    opts = {"quiet": True, "no_warnings": True, "noprogress": True, "noplaylist": True,
            "format": "bestaudio[ext=m4a]/bestaudio/best", "retries": 3,
            "sleep_interval": 1, "max_sleep_interval": 3,
            "outtmpl": os.path.join(out_dir, "%(id)s.%(ext)s")}
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info("https://www.youtube.com/watch?v=" + vid)
            return ydl.prepare_filename(info)
    except yt_dlp.utils.DownloadError as e:
        check_blocked(e)
        print("Can't download {}: {}".format(vid, str(e).splitlines()[0][:200]), flush=True)
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Ids of the tracks (default: all)")
    parser.add_argument("--out", default="candidates.csv")
    args = parser.parse_args()
    meta = pd.read_csv(os.path.join(DATASET, "metadata.csv")).set_index("File")
    with open(args.out, "w", newline="") as f:
        w = csv.DictWriter(f, ["File", "video_id", "title", "channel", "duration", "rank"])
        w.writeheader()
        for file_id in args.files or meta.index:
            for c in search(meta.Title[file_id], meta.Artist[file_id]):
                w.writerow(dict(c, File=file_id))
            f.flush()
