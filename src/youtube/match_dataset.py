"""Finds the best YouTube version of each track, and its edit map.

    python match_dataset.py [FILE_ID ...] [--candidates 3] [--workers 4]

This needs the original recordings in dataset/audio, so it is only for maintainers:
everybody else can use the resulting maps in dataset/youtube_edits (see build.py).
Tracks that already have a map are skipped, unless --redo is used.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import pandas as pd

import align as al
from editmap import EditMap
from find_candidates import DATASET, Blocked, download, search, video_id
from loudness import LOUDNESS, compare, read, rendered_loudness, summary

EDITS = os.path.join(DATASET, "youtube_edits")
MATCHES = os.path.join(DATASET, "youtube_matches.csv")
GRADES = ("none", "partial", "edited", "exact")


def quality(m):
    return GRADES.index(m.grade), round(m.coverage, 2), m.similarity


def good_enough(m):
    """Whether it is not worth it to look for a better video."""
    return m is not None and (m.grade == "exact" or (
        m.grade == "edited" and m.coverage > 0.97 and m.similarity > 0.85 and
        m.timing_error_ms is not None and m.timing_error_ms < 5))


def is_valid(m):
    """Checks the best map in the same way as its users will do."""
    if not os.path.exists(os.path.join(LOUDNESS, m.file + ".npz")):
        return True
    level = rendered_loudness(download(m.video_id), m)
    return summary(compare(read(m.file), level), m)[0]


def match(file_id, title, artist, url, n_candidates, query=None):
    """Tries the known video first, and then the results of a search."""
    x = al.load(os.path.join(DATASET, "audio", file_id + ".mp3"))
    log, best = [], None

    def attempt(vid, source):
        nonlocal best
        path = download(vid)
        if path is None:
            log.append(dict(File=file_id, video_id=vid, source=source, grade="unavailable"))
            return
        m = al.align(x, al.load(path), file_id, vid)
        log.append(dict(File=file_id, video_id=vid, source=source, grade=m.grade,
                        coverage=round(m.coverage, 4), similarity=round(m.similarity, 4),
                        blocks=len(m.blocks), timing_error_ms=m.timing_error_ms,
                        rate=round(m.blocks[0].rate, 6) if m.blocks else None,
                        pitch=round(m.pitch, 3)))
        if best is None or quality(m) > quality(best):
            best = m

    known = video_id(url)
    if known:
        attempt(known, "known")
    if n_candidates and not good_enough(best):
        tried = 0
        for c in search(query, "") if query else search(title, artist):
            if tried == n_candidates or good_enough(best):
                break
            if c["video_id"] != known:
                attempt(c["video_id"], "search")
                tried += 1
    if best is not None and best.grade != "none" and is_valid(best):
        os.makedirs(EDITS, exist_ok=True)
        best.save(os.path.join(EDITS, file_id + ".json"))
    return log


def summarize():
    """Writes youtube_matches.csv from all the edit maps."""
    meta = pd.read_csv(os.path.join(DATASET, "metadata.csv"))
    rows = []
    for f in meta.File:
        path = os.path.join(EDITS, f + ".json")
        if os.path.exists(path):
            m = EditMap.load(path)
            rows.append(dict(
                File=f, URL="https://www.youtube.com/watch?v=" + m.video_id, grade=m.grade,
                coverage=round(m.coverage, 4), similarity=round(m.similarity, 4),
                timing_error_ms=m.timing_error_ms, blocks=len(m.blocks),
                speed_pct=round((m.blocks[0].rate - 1) * 100, 3), pitch=round(m.pitch, 2)))
    pd.DataFrame(rows).to_csv(MATCHES, index=False)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Ids of the tracks (default: all)")
    parser.add_argument("--candidates", type=int, default=3,
                        help="Videos to try besides the known one")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--query", help="Search for this instead of the metadata, for "
                        "a single track with the wrong title")
    parser.add_argument("--redo", action="store_true")
    parser.add_argument("--log", default="match_log.csv", help="All the videos tried")
    args = parser.parse_args()
    if args.query and len(args.files) != 1:
        parser.error("--query needs exactly one FILE_ID")

    meta = pd.read_csv(os.path.join(DATASET, "metadata.csv")).set_index("File")
    urls = pd.read_csv(os.path.join(DATASET, "youtube_urls.csv")).set_index("File").URL
    todo = [f for f in (args.files or meta.index)
            if args.redo or not os.path.exists(os.path.join(EDITS, f + ".json"))]
    log = []
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(match, f, meta.Title[f], meta.Artist[f], urls.get(f),
                          args.candidates, args.query): f for f in todo}
        for i, job in enumerate(as_completed(jobs), 1):
            try:
                res = job.result()
            except Blocked as e:
                print("YouTube is refusing requests, try again later: {}".format(e))
                ex.shutdown(cancel_futures=True)
                break
            except Exception as e:  # One bad track shouldn't stop the others
                print("{} FAILED: {!r}".format(jobs[job], e), flush=True)
                continue
            log += res
            print("[{}/{}] {}: {}".format(i, len(todo), jobs[job], ", ".join(
                "{} {}".format(r["video_id"], r["grade"]) for r in res)), flush=True)
            pd.DataFrame(log).to_csv(args.log, index=False)
    summarize()
