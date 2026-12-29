"""Measures align.py on edits that we know, made to the original recordings.

    python benchmark.py [--n 40] [--workers 6]

Each test takes a recording as the "YouTube" one and builds a fake original from it:
random cuts, repeats, and speed changes (with or without a change of pitch), followed
by equalization and MP3 encoding. In "missing", 10 to 20 s of another song are added in
the middle, to be left as a gap. It also aligns unrelated songs, to be rejected.
"""

import os

for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_k, "1")

import argparse
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import soundfile as sf

import align as al

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
AUDIO = os.path.join(ROOT, "dataset/audio")
BEATS = os.path.join(ROOT, "dataset/beats_and_downbeats")
KINDS = ("offset", "cuts", "stretch", "varispeed", "cuts+stretch", "cuts+varispeed",
         "missing")


def make_fake(x, bars, kind, rng, tmp, other=None):
    """Returns the fake original, and its true blocks (start, end, yt start, rate)."""
    dur = len(x) / al.SR
    if "cuts" in kind or other is not None:
        # Cuts on downbeats, as people do, keeping pieces of at least 8 s
        n = int(rng.integers(2, 5))
        pieces, t = [], float(rng.choice(bars[:max(len(bars) // 6, 1)]))
        for _ in range(n):
            ends = bars[(bars > t + 8) & (bars < t + 60)]
            if not len(ends):
                break
            e = float(rng.choice(ends))
            pieces.append((t, e))
            nxt = bars[np.abs(bars - e) > 2]
            nxt = nxt[nxt < dur - 12]
            t = float(rng.choice(nxt))
    else:
        s = float(rng.uniform(0, 5))
        pieces = [(s, dur - float(rng.uniform(0, 5)))]
    rate = 1.0
    if "stretch" in kind or "varispeed" in kind:
        rate = 1 + float(rng.choice([-1, 1]) * rng.uniform(0.008, 0.05))
    y = [x[int(a * al.SR):int(b * al.SR)] for a, b in pieces]
    if other is not None:
        y.insert(1, other)
    y = np.concatenate(y)
    src, dst, mp3 = (os.path.join(tmp, f) for f in ("a.wav", "b.wav", "c.mp3"))
    sf.write(src, y, al.SR)
    flt = {"stretch": "atempo={:.8f}".format(rate),
           "varispeed": "asetrate={},aresample={}".format(int(round(al.SR * rate)), al.SR)}
    chain = [v for k, v in flt.items() if k in kind]
    if "varispeed" in kind:
        rate = int(round(al.SR * rate)) / al.SR
    chain += ["equalizer=f=120:t=q:w=1:g={:.1f}".format(rng.uniform(-5, 5)),
              "equalizer=f=4000:t=q:w=1:g={:.1f}".format(rng.uniform(-5, 5)),
              "volume={:.1f}dB".format(rng.uniform(-8, -2))]
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-af", ",".join(chain),
                    dst], check=True)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", dst, "-b:a", "96k", mp3], check=True)
    truth, t = [], 0.0
    for i, (a, b) in enumerate(pieces):
        if i == 1 and other is not None:
            t += len(other) / al.SR
        truth.append((t, t + (b - a) / rate, a, rate))
        t += (b - a) / rate
    return al.load(mp3), truth


def run(job):
    kind, name, other, seed = job
    rng = np.random.default_rng(seed)
    x = al.load(os.path.join(AUDIO, name + ".mp3"))
    if kind == "unrelated":
        m = al.align(al.load(os.path.join(AUDIO, other + ".mp3")), x)
        return dict(kind=kind, file=name, beats=np.nan, median_ms=np.nan, grade=m.grade,
                    coverage=m.coverage, similarity=m.similarity)
    beats = np.loadtxt(os.path.join(BEATS, name + ".txt"))
    extra = None
    if kind == "missing":
        extra = al.load(os.path.join(AUDIO, other + ".mp3"))
        extra = extra[60 * al.SR:int((60 + rng.uniform(10, 20)) * al.SR)]
    with tempfile.TemporaryDirectory() as tmp:
        fake, truth = make_fake(x, beats[beats[:, 1] == 1, 0], kind, rng, tmp, extra)
    m = al.align(fake, x)
    err = []
    for s, e, a, r in truth:
        for b in beats[:, 0]:
            t = s + (b - a) / r
            if s <= t < e:
                p = m.to_yt(t)
                err.append(np.inf if p is None else abs(p - b))
    err = np.array(err)
    invented = np.nan
    if extra is not None:
        a = truth[0][1]
        t = np.arange(a, a + len(extra) / al.SR, 0.1)
        invented = np.mean([m.to_yt(v) is not None for v in t])
    return dict(invented=invented, kind=kind, file=name, beats=float((err < 0.02).mean()),
                median_ms=float(np.median(err) * 1000), grade=m.grade, coverage=m.coverage,
                similarity=m.similarity, true_rate=truth[0][3],
                rate=m.blocks[0].rate if m.blocks else np.nan,
                blocks="{}/{}".format(len(m.blocks), len(truth)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--n", type=int, default=40)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--kinds", nargs="+", default=list(KINDS + ("unrelated",)))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", help="CSV to save the result of each test to")
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    names = sorted(f[:-4] for f in os.listdir(BEATS) if f.endswith(".txt"))
    picks = rng.choice(names, args.n, replace=False)
    jobs = [(args.kinds[i % len(args.kinds)], p, picks[i - 1],
             args.seed * 1000 + i) for i, p in enumerate(picks)]
    with ProcessPoolExecutor(args.workers) as ex:
        df = pd.DataFrame(ex.map(run, jobs))
    pd.set_option("display.width", 200)
    print(df.sort_values(["kind", "beats"]).round(4).to_string(index=False))
    print("\nBeats within 20 ms:")
    print(df[df.kind != "unrelated"].groupby("kind").beats.agg(["mean", "min", "count"]).round(3))
    print("Overall: {:.1%}".format(df.beats.mean()))
    if df.invented.notna().any():
        print("Missing parts wrongly found: {:.1%}".format(df.invented.mean()))
    un = df[df.kind == "unrelated"]
    print("Unrelated songs rejected: {}/{}".format((un.grade == "none").sum(), len(un)))
    if args.out:
        df.to_csv(args.out, index=False)
