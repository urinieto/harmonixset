"""Loudness curves of the original recordings, to validate alignments without them.

    python loudness.py download                   (from the releases in GitHub)
    python loudness.py check FILE_ID AUDIO [--map EDIT_MAP]
    python loudness.py compute [FILE_ID ...]      (needs the original recordings)

Each dataset/loudness/ID.npz has an array `level` of 8-bit integers, with one row every
20 ms (the first one is centered at 10 ms) and five columns: the RMS level of the whole
signal, and of its parts below 200 Hz, 200-800 Hz, 800-3000 Hz and above 3000 Hz.
Levels in dB, for a mono mix at 22050 Hz, are `level / 2 - 100`.

`check` compares 10 s windows of these curves with those of some audio, which has to be
in the timeline of the original already unless an edit map is given. The bands are what
tells apart a mistake of exactly one beat, which often has a similar overall RMS.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import shutil
import sys
import tarfile
import tempfile
import urllib.request
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import scipy.signal

from align import SR, _peak, load

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../dataset")
LOUDNESS = os.path.join(DATASET, "loudness")
URL = ("https://github.com/urinieto/harmonixset/releases/download/v1.3/"
       "Harmonix_loudness.tgz")
FPS = 50
BANDS = ((None, 200), (200, 800), (800, 3000), (3000, None))
RMS_WINDOW = 0.03  # Seconds

WINDOW, SEARCH = 10, 0.3  # Seconds
MIN_CORR, MAX_LAG_MS = 0.6, 30.0  # For a window to be considered aligned
MIN_ALIGNED = 0.8  # Fraction of windows, for a track to be considered aligned


def loudness(x):
    """Returns an array of 8-bit integers, (frames, 1 + bands)."""
    n = int(len(x) / SR * FPS)
    center = (np.arange(n) + 0.5) / FPS * SR
    a = np.clip(np.round(center - RMS_WINDOW / 2 * SR), 0, len(x)).astype(int)
    b = np.clip(np.round(center + RMS_WINDOW / 2 * SR), 0, len(x)).astype(int)
    out = []
    for lo, hi in ((None, None),) + BANDS:
        y = x
        if lo or hi:
            kind = "low" if lo is None else "high" if hi is None else "band"
            freq = hi if lo is None else lo if hi is None else (lo, hi)
            y = scipy.signal.sosfiltfilt(
                scipy.signal.butter(4, freq, kind, fs=SR, output="sos"), x)
        energy = np.concatenate([[0], np.cumsum(np.asarray(y, np.float64) ** 2)])
        power = (energy[b] - energy[a]) / np.maximum(b - a, 1)
        out.append(10 * np.log10(np.maximum(power, 1e-10)))
    return np.clip(np.round((np.stack(out, 1) + 100) * 2), 0, 255).astype(np.uint8)


def fetch(url=URL, dataset=DATASET):
    """Downloads the curves, unless they are already there."""
    if os.path.isdir(os.path.join(dataset, "loudness")):
        return
    with tempfile.TemporaryFile() as tmp:
        with urllib.request.urlopen(url) as res:
            shutil.copyfileobj(res, tmp)
        tmp.seek(0)
        with tarfile.open(fileobj=tmp) as tar:
            tar.extractall(dataset, filter="data")


def read(file_id, folder=LOUDNESS):
    with np.load(os.path.join(folder, file_id + ".npz")) as f:
        return f["level"]


def compare(reference, level):
    """Compares two curves, in windows. Returns a list of (start, lag in ms, correlation),
    without those that are silent in the reference. Lags are positive if it is late."""
    # 40 dB below the loudest is as good as silence
    floor = max(int(reference[:, 0].max()) - 80, 0)
    X = np.maximum(reference[:, 1:].astype(float), floor)
    Y = np.maximum(level[:, 1:].astype(float), floor)
    w, s = WINDOW * FPS, int(SEARCH * FPS)
    Y = np.pad(Y, ((s, max(len(X) - len(Y), 0) + s + w), (0, 0)), constant_values=floor)
    out = []
    for i in range(0, max(len(X) - w, 0) + 1, w):
        q = X[i:i + w]
        q = q - q.mean(0)
        if np.sqrt((q ** 2).mean()) < 1:
            continue
        c = []
        for k in range(2 * s + 1):
            z = Y[i + k:i + k + w][:len(q)]
            z = z - z.mean(0)
            c.append((q * z).sum() / np.sqrt((q ** 2).sum() * (z ** 2).sum() + 1e-9))
        k, corr = _peak(np.array(c))
        out.append((i / FPS, (k - s) / FPS * 1000, corr))
    return out


def summary(windows, edit_map=None):
    """Returns (is aligned, fraction of aligned windows, median lag in ms). Windows with
    parts that we know to be missing are ignored."""
    if edit_map is not None:
        gaps = edit_map.missing(0.5)
        windows = [w for w in windows
                   if not any(a < w[0] + WINDOW and b > w[0] for a, b in gaps)]
    if not windows:
        return False, 0.0, float("nan")
    good = [c >= MIN_CORR and abs(lag) <= MAX_LAG_MS for _, lag, c in windows]
    return (np.mean(good) >= MIN_ALIGNED, float(np.mean(good)),
            float(np.median([lag for _, lag, _ in windows])))


def rendered_loudness(path, edit_map):
    """Loudness of YouTube audio once it has the timeline of the original."""
    import render_audio
    y = render_audio.render(render_audio.load_stereo(path), edit_map).mean(1)
    return loudness(scipy.signal.resample_poly(y, SR, render_audio.SR))


def compute(file_id):
    x = load(os.path.join(DATASET, "audio", file_id + ".mp3"))
    np.savez_compressed(os.path.join(LOUDNESS, file_id + ".npz"), level=loudness(x))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("download")
    p = sub.add_parser("check")
    p.add_argument("file_id")
    p.add_argument("audio")
    p.add_argument("--map", help="Edit map, if the audio is the one from YouTube")
    p = sub.add_parser("compute")
    p.add_argument("files", nargs="*")
    p.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    if args.command == "download":
        fetch()
        print("The curves are in " + LOUDNESS)
    elif args.command == "compute":
        os.makedirs(LOUDNESS, exist_ok=True)
        files = args.files or sorted(
            f[:-4] for f in os.listdir(os.path.join(DATASET, "beats_and_downbeats"))
            if f.endswith(".txt"))
        with ProcessPoolExecutor(args.workers) as ex:
            list(ex.map(compute, files))
        print("Wrote {} files to {}".format(len(files), LOUDNESS))
    else:
        from editmap import EditMap
        fetch()
        m = EditMap.load(args.map) if args.map else None
        level = rendered_loudness(args.audio, m) if m else loudness(load(args.audio))
        windows = compare(read(args.file_id), level)
        for t, lag, c in windows:
            print("{:6.0f} s  lag {:+7.1f} ms  correlation {:.2f}{}".format(
                t, lag, c, "" if c >= MIN_CORR and abs(lag) <= MAX_LAG_MS else "  <--"))
        ok, good, lag = summary(windows, m)
        print("{}: {:.0%} of the windows are aligned, median lag {:+.1f} ms".format(
            "ALIGNED" if ok else "NOT ALIGNED", good, lag))
        sys.exit(not ok)
