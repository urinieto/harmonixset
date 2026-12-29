"""Rebuilds the tracks from YouTube, and measures their timing against the original audio.

    python check_timing.py [FILE_ID ...] [--out timing.csv] [--workers 8]

For each annotated beat, it measures the lag between the original recording and the one
rebuilt with its edit map, in a window of 2 s. It needs the original audio, so it is only
here to document how results/youtube/timing.csv was obtained. To validate your own audio,
use loudness.py. The lag is measured as in align.py, so this is not independent of it.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import glob
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

import align as al
import render_audio as ra
from editmap import EditMap

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../dataset")


def check(file_id):
    """Returns a row with the timing of one track."""
    m = EditMap.load(os.path.join(DATASET, "youtube_edits", file_id + ".json"))
    video = glob.glob(os.path.join(DATASET, "youtube_audio", glob.escape(m.video_id) + ".*"))
    orig = ra.load_stereo(os.path.join(DATASET, "audio", file_id + ".mp3"))
    new = ra.render(ra.load_stereo(video[0]), m)
    n = min(len(orig), len(new))
    x, y = orig[:n].mean(1), new[:n].mean(1)
    y = y * np.sqrt((x ** 2).mean() / (y ** 2).mean())
    x, y = x[::2], y[::2]

    beats = np.loadtxt(os.path.join(DATASET, "beats_and_downbeats", file_id + ".txt"),
                       ndmin=2)[:, 0]
    lags, missing = [], 0
    for t in beats[beats < n / ra.SR - 1.2]:  # The window has to fit
        if m.to_yt(t) is None:
            missing += 1
            continue
        start = max(t - 1, 0)
        r = al.local_lag(x, y, start, start, 1.0, length=2.0, search=0.15)
        if r is not None:
            lags.append(abs(r[0]) * 1000)
    lags = np.array(lags)
    return {"File": file_id, "grade": m.grade, "beats": len(beats), "missing": missing,
            "measured": len(lags), "within_20ms": round((lags < 20).mean(), 4),
            "within_70ms": round((lags < 70).mean(), 4),
            "median_ms": round(np.median(lags), 2)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*")
    parser.add_argument("--out")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    files = args.files or sorted(os.path.basename(p)[:-5] for p in
                                 glob.glob(os.path.join(DATASET, "youtube_edits/*.json")))
    with ProcessPoolExecutor(args.workers) as ex:
        d = pd.DataFrame(ex.map(check, files))
    if args.out:
        d.to_csv(args.out, index=False)
    print(d.sort_values("within_20ms").head(10).to_string(index=False))
    for k in ("within_20ms", "within_70ms"):
        print("%s: %.2f%% of %d beats" % (k, 100 * np.average(d[k], weights=d.measured),
                                          d.measured.sum()))
