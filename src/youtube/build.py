"""Gets the dataset ready to be used with YouTube audio.

    python build.py [FILE_ID ...] [--grades exact edited] [--render]

Downloads the videos in dataset/youtube_edits to dataset/youtube_audio, checks that
they are still the ones that were aligned, and moves the annotations to their timeline,
in dataset/youtube_annotations. With --render, it also writes audio with the timeline of
the original recordings, for the annotations as published, in dataset/youtube_rendered.
All the tracks are validated with the loudness curves of the original recordings.

This is only intended for research purposes. You should obtain a license for every song
individually, and comply with the terms of YouTube.
"""

import argparse
import os
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import soundfile as sf

from editmap import EditMap
from find_candidates import DATASET, download
from loudness import LOUDNESS, compare, fetch, read, rendered_loudness, summary
from render_audio import SR, load_stereo, render
from warp_annotations import available, warp_track


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                          "-of", "csv=p=0", path], stdout=subprocess.PIPE, check=True)
    return float(out.stdout)


def build(file_id, m, with_audio):
    """Returns None if everything went well, or what went wrong."""
    path = download(m.video_id)
    if path is None:
        return "not available"
    if abs(duration(path) - m.yt_duration) > 0.5:
        return "this is not the audio that was aligned"
    if os.path.exists(os.path.join(LOUDNESS, file_id + ".npz")):
        good, windows, lag = summary(compare(read(file_id), rendered_loudness(path, m)), m)
        if not good:
            return "not aligned (only {:.0%} of the windows are, median lag {:+.0f} ms)".format(
                windows, lag)
    warp_track(file_id, m, os.path.join(DATASET, "youtube_annotations"))
    if with_audio:
        out_dir = os.path.join(DATASET, "youtube_rendered")
        os.makedirs(out_dir, exist_ok=True)
        y = render(load_stereo(path), m)
        sf.write(os.path.join(out_dir, file_id + ".flac"), np.clip(y, -1, 1), SR)
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Ids of the tracks (default: all)")
    parser.add_argument("--grades", nargs="+", default=["exact", "edited"],
                        choices=["exact", "edited", "partial"])
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    maps = {f: EditMap.load(os.path.join(DATASET, "youtube_edits", f + ".json"))
            for f in args.files or available()}
    try:
        fetch()
    except OSError as e:
        print("WARNING: tracks won't be validated, no loudness curves: {}".format(e))
    failed, done = [], 0
    with ProcessPoolExecutor(args.workers) as ex:
        jobs = {ex.submit(build, f, m, args.render): f
                for f, m in maps.items() if m.grade in args.grades}
        for job in as_completed(jobs):
            try:
                problem = job.result()
            except Exception as e:  # One bad track shouldn't stop the others
                problem = repr(e)
            done += 1
            if problem:
                failed.append(jobs[job])
            print("[{}/{}] {}: {}".format(done, len(jobs), jobs[job], problem or "ready"),
                  flush=True)
    print("{} tracks ready, {} failed{}".format(
        done - len(failed), len(failed), ": " + " ".join(sorted(failed)) if failed else ""))
