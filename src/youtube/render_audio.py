"""Rebuilds the timeline of an original recording from its YouTube one.

    python render_audio.py YOUTUBE_AUDIO EDIT_MAP OUT.wav

Blocks are cut, sped up like the original, and joined with short crossfades. Parts
that are not on YouTube are left silent: see `missing` in the edit map.
The `rubberband` command is used for time-stretching if installed, ffmpeg otherwise.
"""

import argparse
import os
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

try:
    from .editmap import EditMap
except ImportError:
    from editmap import EditMap

SR = 44100
FADE = 0.01


def load_stereo(path):
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "2", "-ar",
                        str(SR), "-f", "f32le", "-"], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE)
    if p.returncode or not p.stdout:
        raise RuntimeError("Can't decode {}: {}".format(path, p.stderr.decode()[-300:]))
    return np.frombuffer(p.stdout, np.float32).reshape(-1, 2)


def read(y, start, n, rate=1.0):
    """n frames of y from `start` seconds on, read `rate` times faster."""
    pos = start * SR + np.arange(n) * rate
    k = np.arange(len(y))
    return np.stack([np.interp(pos, k, y[:, c], left=0, right=0)
                     for c in range(y.shape[1])], 1).astype(np.float32)


def stretch(x, rate):
    """Plays x `rate` times faster without changing its pitch."""
    with tempfile.TemporaryDirectory() as tmp:
        a, b = os.path.join(tmp, "a.wav"), os.path.join(tmp, "b.wav")
        sf.write(a, x, SR, subtype="FLOAT")
        if shutil.which("rubberband"):
            cmd = ["rubberband", "-q", "--tempo", "{:.8f}".format(rate), a, b]
        else:
            cmd = ["ffmpeg", "-v", "error", "-i", a, "-af", "atempo={:.8f}".format(rate),
                   "-c:a", "pcm_f32le", b]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
        return sf.read(b, dtype="float32", always_2d=True)[0]


def render_block(y, b, n, before, pitch):
    """n frames of a block, starting `before` seconds before it does."""
    start = b.yt_start - before * b.rate
    # Below 0.1% (1.7 cents) the change of pitch can't be heard
    if abs(b.rate - 1) < 1e-3 or abs(pitch - 12 * np.log2(b.rate)) < 0.1:
        return read(y, start, n, b.rate)
    # Some extra context at both sides keeps the edges clean
    ctx = 0.5
    z = stretch(read(y, start - ctx * b.rate, int((n / SR + 2 * ctx) * b.rate * SR)), b.rate)
    z = z[int(ctx * SR):int(ctx * SR) + n]
    return np.pad(z, ((0, n - len(z)), (0, 0)))


def render(y, edit_map):
    total = int(round(edit_map.orig_duration * SR))
    half = int(FADE / 2 * SR)
    out = np.zeros((total + 2 * half, y.shape[1]), np.float32)
    ramp = ((np.arange(2 * half) + 0.5) / (2 * half))[:, None].astype(np.float32)
    for b in edit_map.blocks:
        s, e = int(round(b.orig_start * SR)), int(round(b.orig_end * SR))
        if e - s <= 2 * half:
            continue
        z = render_block(y, b, e - s + 2 * half, half / SR, edit_map.pitch)
        # Crossfades are centered at the cuts
        z[:2 * half] *= ramp
        z[-2 * half:] *= ramp[::-1]
        out[s:s + len(z)] += z[:len(out) - s]
    return out[half:half + total]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("youtube")
    parser.add_argument("edit_map")
    parser.add_argument("out")
    args = parser.parse_args()
    m = EditMap.load(args.edit_map)
    sf.write(args.out, np.clip(render(load_stereo(args.youtube), m), -1, 1), SR)
    print("{}: {} blocks, {} missing regions".format(m.file, len(m.blocks), len(m.missing())))
