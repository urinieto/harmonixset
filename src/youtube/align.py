"""Finds how an original recording was cut and sped up from a YouTube one.

    python align.py ORIGINAL_AUDIO YOUTUBE_AUDIO [--out map.json]

1. A global speed (and whether it changed the pitch) is searched for by matching
   excerpts of the original over the whole YouTube recording.
2. A Viterbi search follows the original through the YouTube recording. Moving
   forward is free, jumping (a cut or a repeat) is expensive, and parts without a
   counterpart are left as gaps.
3. Offsets and speed are refined to a few milliseconds using the waveform or, when
   time-stretching has destroyed the phase, the onsets. Each cut is then moved to
   the point where one side stops matching and the other one starts.
"""

import argparse
import os
import subprocess

import numpy as np
import scipy.fft
import scipy.ndimage
import librosa

try:
    from .editmap import Block, EditMap
except ImportError:
    from editmap import Block, EditMap

SR = 22050
HOP = 2048  # Coarse features: ~93 ms
FPS = SR / HOP
BINS_PER_SEMITONE = 2
FMIN, N_BINS = 130.0, 140  # ~130 Hz to ~7.4 kHz

RATES = np.round(np.arange(0.92, 1.0801, 0.005), 4)
EXCERPT = 12.0  # Length of the excerpts used to find the speed, in seconds

GAP_SIM = 0.45  # Frames less similar than this are better left as gaps
JUMP = 8.0  # Cost of a jump, in units of similarity x frames
DRIFT = 0.3  # Cost of advancing 0 or 2 frames instead of 1
MIN_BLOCK = 1.5  # Seconds

MAX_ERROR = 30.0  # Median timing error, in ms, for the edit map to be useful
MIN_MATCH = 0.3  # Correlation of the fine features, see verify()


def load(path):
    """Decodes any audio file to mono."""
    cmd = ["ffmpeg", "-v", "error", "-i", path, "-vn", "-ac", "1",
           "-ar", str(SR), "-f", "f32le", "-"]
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if p.returncode or not p.stdout:
        raise RuntimeError("Can't decode {}: {}".format(path, p.stderr.decode()[-300:]))
    return np.frombuffer(p.stdout, np.float32)


# ---------------------------------------------------------------- Coarse stage

def coarse_features(x):
    """Log-frequency spectrogram, (frames, bins), with the mean of each bin removed
    so that a different equalization matters less."""
    n_fft = 4096
    S = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=HOP))
    freqs = FMIN * 2 ** (np.arange(-1, N_BINS + 1) / (12.0 * BINS_PER_SEMITONE))
    fft_freqs = np.arange(S.shape[0]) * SR / n_fft
    fb = np.zeros((N_BINS, S.shape[0]), np.float32)
    for k in range(N_BINS):
        lo, mid, hi = freqs[k:k + 3]
        # Triangles are at least two FFT bins wide
        w = max(hi - lo, 4.0 * SR / n_fft) / 2
        fb[k] = np.clip(1 - np.abs(fft_freqs - mid) / w, 0, None)
    F = np.log1p(100 * (fb @ S) / (np.percentile(S, 99.5) + 1e-9)).T
    level = np.sqrt((F ** 2).mean(1))
    F = F - F[level > 0.1 * level.max()].mean(0) if level.max() > 0 else F
    silent = level < 0.05 * max(level.max(), 1e-9)
    F[silent] = 0
    return F.astype(np.float32), silent


def unit(F):
    return F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-6)


def shift_bins(F, semitones):
    """Transposes features by a (fractional) number of semitones."""
    s = semitones * BINS_PER_SEMITONE
    if abs(s) < 1e-3:
        return F
    k = np.arange(F.shape[1]) - s
    lo = np.floor(k).astype(int)
    a = (k - lo).astype(np.float32)
    ok0, ok1 = (lo >= 0) & (lo < F.shape[1]), (lo + 1 >= 0) & (lo + 1 < F.shape[1])
    n = F.shape[1] - 1
    return (F[:, lo.clip(0, n)] * ok0 * (1 - a) + F[:, (lo + 1).clip(0, n)] * ok1 * a)


def resample_frames(F, times):
    """Linear interpolation of the frames of F at fractional frame positions."""
    lo = np.floor(times).astype(int)
    a = (times - lo).astype(np.float32)[:, None]
    n = len(F) - 1
    return F[lo.clip(0, n)] * (1 - a) + F[(lo + 1).clip(0, n)] * a


def find_speed(O, Y, n_excerpts=10):
    """Returns (rate, pitch, score) that best explain the original."""
    L = int(EXCERPT * FPS)
    if len(O) <= L or len(Y) <= L * 1.1:
        return 1.0, 0.0, 0.0
    U = unit(Y)
    starts = np.unique(np.linspace(0, len(O) - L - 1, n_excerpts).astype(int))
    n = scipy.fft.next_fast_len(len(U) + int(L * 1.1) + 1, real=True)
    FY = scipy.fft.rfft(U, n, axis=0)

    def score(rate, pitch):
        m = int(round(L * rate))
        Q = shift_bins(O, -pitch)
        peaks = []
        for s in starts:
            q = unit(resample_frames(Q, s + np.arange(m) / rate))
            c = scipy.fft.irfft((FY * scipy.fft.rfft(q, n, axis=0).conj()).sum(1), n)
            peaks.append(c[:len(U) - m + 1].max() / m)
        # Some excerpts contain cuts, or are missing from YouTube
        return float(np.mean(np.sort(peaks)[len(peaks) // 2:]))

    cands = [(score(1.0, 0.0) + 0.01, 1.0, 0.0)]  # Slight preference for no change
    for r in RATES:
        if r != 1:
            cands.append((score(r, 12 * np.log2(r)), r, 12 * np.log2(r)))
            if abs(r - 1) > 0.0051:
                cands.append((score(r, 0.0), r, 0.0))
    best = max(cands)
    if best[0] < 0.7:
        # Last resort: transposed without changing the speed
        cands += [(score(best[1], best[2] + p), best[1], best[2] + p)
                  for p in (-3, -2, -1, 1, 2, 3)]
        best = max(cands)
    return float(best[1]), float(best[2]), float(best[0])


def viterbi(S, silent):
    """Most likely position in YouTube for each frame of the original (-1: none)."""
    n, m = S.shape
    E = S - GAP_SIM
    E[silent] = 0.0
    back = np.zeros((n, m), np.uint8)
    from_best = np.zeros(n, np.int64)
    from_gap = np.zeros(n, bool)  # Whether the gap state was already a gap
    V, G = E[0].copy(), 0.0
    for i in range(1, n):
        b = int(V.argmax())
        from_best[i] = b
        opts = np.full((5, m), -np.inf, np.float32)
        opts[0, 1:] = V[:-1]
        opts[1] = V - DRIFT
        opts[2, 2:] = V[:-2] - DRIFT
        opts[3] = V[b] - JUMP
        opts[4] = G - JUMP / 2
        k = opts.argmax(0)
        back[i] = k
        from_gap[i] = G >= V[b] - JUMP / 2
        G = max(G, V[b] - JUMP / 2)
        V = opts[k, np.arange(m)] + E[i]
    path = np.empty(n, int)
    j = int(V.argmax()) if V.max() >= G else -1
    for i in range(n - 1, -1, -1):
        path[i] = j
        if i == 0:
            break
        if j < 0:
            j = -1 if from_gap[i] else from_best[i]
        else:
            j = (j - 1, j, j - 2, from_best[i], -1)[back[i, j]]
    return path


def path_to_runs(path, silent):
    """Splits a path in runs (first frame, last frame + 1, median offset)."""
    runs, s = [], 0
    for i in range(1, len(path) + 1):
        if i == len(path) or (path[i] < 0) != (path[i - 1] < 0) or \
                (path[i] >= 0 and not 0 <= path[i] - path[i - 1] <= 2):
            if path[s] >= 0 and (i - s) / FPS >= MIN_BLOCK and not silent[s:i].all():
                runs.append((s, i))
            s = i
    return runs


# ------------------------------------------------------------------ Fine stage

def _interp(y, first, rate, n):
    """n samples of y from sample `first` on, read `rate` times faster."""
    pos = first + np.arange(n) * rate
    lo = np.floor(pos).astype(int)
    a = pos - lo
    ok = (lo >= 0) & (lo < len(y) - 1)
    lo = lo.clip(0, max(len(y) - 2, 0))
    return ((y[lo] * (1 - a) + y[lo + 1] * a) * ok).astype(np.float32)


def _peak(c):
    """Position (with parabolic interpolation) and height of the maximum."""
    k = int(c.argmax())
    d = 0.0
    if 0 < k < len(c) - 1:
        den = c[k - 1] - 2 * c[k] + c[k + 1]
        d = 0.5 * (c[k - 1] - c[k + 1]) / den if den < 0 else 0.0
    return k + d, float(c[k])


FINE_HOP = 64
_MEL = librosa.filters.mel(sr=SR, n_fft=512, n_mels=24, fmin=60)


def onsets(x):
    S = np.abs(librosa.stft(x, n_fft=512, hop_length=FINE_HOP))
    F = np.log1p(1000 * (_MEL @ S) / (S.max() + 1e-9))
    return np.maximum(F[:, 4:] - F[:, :-4], 0)


def _xcorr(q, y):
    """Normalized correlation of q over y (both: channels x time)."""
    n = scipy.fft.next_fast_len(y.shape[1] + q.shape[1], real=True)
    c = scipy.fft.irfft((scipy.fft.rfft(y, n) * scipy.fft.rfft(q, n).conj()).sum(0), n)
    m = y.shape[1] - q.shape[1] + 1
    e = np.concatenate([[0], np.cumsum((y.astype(np.float64) ** 2).sum(0))])
    e = e[q.shape[1]:] - e[:-q.shape[1]]
    return c[:m] / np.sqrt(np.maximum(e, 1e-9 * e.max() + 1e-12) * (q ** 2).sum() + 1e-12)


def local_lag(x, y, t, yt, rate, length=3.0, search=0.25):
    """Lag (in original seconds) to add to the expected position of the original at
    t in YouTube. Returns (lag, quality) or None."""
    n, pad = int(length * SR), int(search * SR)
    q = x[int(t * SR):int(t * SR) + n]
    if len(q) < n or np.abs(q).max() < 1e-3:
        return None
    z = _interp(y, (yt - search * rate) * SR, rate, n + 2 * pad)
    if np.abs(z).max() < 1e-3:
        return None
    k, h = _peak(np.abs(_xcorr(q[None], z[None])))
    if h > 0.6:
        return k / SR - search, h
    k, h = _peak(_xcorr(onsets(q), onsets(z)))
    return (k * FINE_HOP / SR - search, h) if h > 0.35 else None


def refine(x, y, runs, path, rate, prev=None):
    """Measures where the original is in YouTube every few seconds, and fits lines to it.

    All the runs share their speed, unless they clearly don't follow it: some originals
    were sped up by an amount that changes along the song. `path` is in frames of a
    YouTube recording read `rate` times faster; `prev`, if given, are previous fits to
    start from instead. Returns a list of knots (times, YouTube times) for each run,
    and the median error in ms."""
    T, P, W = [], [], []  # Original time, YouTube time, run
    ends = [(s / FPS, e / FPS) for s, e in runs]
    for i, (s, e) in enumerate(runs):
        k = np.arange(s, e)
        t0, t1 = ends[i]
        for t in np.arange(t0 + 0.1, max(t1 - 3.0, t0 + 0.2), max(1.0, min(3.0, (t1 - t0) / 6))):
            if prev:
                yt, r = line_at(prev[i], t)
            else:
                yt, r = np.interp(t * FPS, k, path[s:e]) / FPS * rate, rate
            lag = local_lag(x, y, t, yt, r)
            if lag:
                # Measured at the center of the excerpt
                T.append(t + 1.5), P.append(yt + (1.5 + lag[0]) * r), W.append(i)
    T, P, W = np.array(T), np.array(P), np.array(W, int)

    def guess(i):
        """What we knew about a run without measurements."""
        if prev:
            return prev[i]
        s, e = runs[i]
        a = np.median(path[s:e] - np.arange(s, e)) / FPS * rate
        t = np.array(ends[i])
        return t, a + rate * t

    if not len(T):
        return [guess(i) for i in range(len(runs))], None

    # Robust slope and offsets to start with, and then trim the outliers
    each = [W == i for i in range(len(runs))]
    slopes = []
    for m in each:
        i, j = np.triu_indices(m.sum(), 1)
        far = T[m][j] - T[m][i] > 3
        slopes += list(((P[m][j] - P[m][i])[far] / (T[m][j] - T[m][i])[far]))
    base = float(np.median([line_at(k, k[0][0])[1] for k in prev])) if prev else rate
    r = float(np.median(slopes)) if len(slopes) > 2 else base
    c = np.array([np.median((P - r * T)[m]) if m.any() else np.nan for m in each])
    for _ in range(4):
        res = np.abs(P - r * T - c[W])
        keep = res < max(0.01, 3 * np.median(res))
        num = den = 0.0
        for m in each:
            m = m & keep
            if m.sum() > 1:
                dt = T[m] - T[m].mean()
                num, den = num + (dt * (P[m] - P[m].mean())).sum(), den + (dt ** 2).sum()
        # Keep the speed we had if this is too short to improve it
        spread = np.median(res[keep]) + 1e-4
        r = num / den if den > 0 and spread / np.sqrt(den) < 5e-4 else base
        c = np.array([np.median((P - r * T)[m & keep]) if (m & keep).any() else
                      np.median((P - r * T)[m]) if m.any() else np.nan for m in each])

    fits, errors = [], []
    for i, m in enumerate(each):
        if not m.any():
            fits.append(guess(i))
            continue
        t = np.array(ends[i])
        knots = (t, c[i] + r * t)
        if m.sum() >= 5:
            knots = bend(T[m], P[m], knots)
        fits.append(knots)
        errors += list(np.abs(P[m] - np.interp(T[m], *knots)))
    return fits, float(np.median(errors) * 1000)


def line_at(knots, t):
    """Position and slope at t of a piecewise linear function."""
    kt, ky = knots
    i = int(np.clip(np.searchsorted(kt, t, "right") - 1, 0, len(kt) - 2))
    r = (ky[i + 1] - ky[i]) / (kt[i + 1] - kt[i])
    return ky[i] + (t - kt[i]) * r, r


def bend(t, p, knots, tolerance=0.012, min_piece=8.0):
    """Adds knots to a line until it follows the measurements p at times t."""
    line = knots
    for _ in range(24):
        # Isolated errors, usually from loops, are ignored
        res = scipy.ndimage.median_filter(p - np.interp(t, *knots), 5, mode="nearest")
        kt = knots[0]
        for i in np.argsort(-np.abs(res)):
            if abs(res[i]) < tolerance:
                return knots
            k = int(np.clip(np.searchsorted(kt, t[i], "right"), 1, len(kt) - 1))
            lo, hi = kt[k - 1], kt[k]
            if hi - lo >= 2 * min_piece:
                # Away from the other knots: otherwise, if the speed changes all along
                # the song, they would pile up next to the first one
                margin = max((hi - lo) / 4, min_piece)
                kt = np.insert(kt, k, np.clip(t[i], lo + margin, hi - margin))
                break
        else:
            return knots
        # Least squares with a basis of triangles, without outliers
        smooth = np.interp(t, *line) + scipy.ndimage.median_filter(
            p - np.interp(t, *line), 5, mode="nearest")
        ok = np.abs(p - smooth) < 0.02
        B = np.stack([np.interp(t, kt, row) for row in np.eye(len(kt))], 1)
        reg = 1e-3 * np.diff(np.eye(len(kt)), 2, axis=0) if len(kt) > 2 else B[:0]
        A = np.concatenate([B[ok], reg])
        off = p - np.interp(t, *line)
        sol = np.linalg.lstsq(A, np.concatenate([off[ok], np.zeros(len(reg))]), rcond=None)[0]
        new = (kt, np.interp(kt, *line) + sol)
        if not (np.diff(new[1]) > 0).all():
            return knots
        knots = new
    return knots


CUT_HOP = 256
_MEL_CUT = librosa.filters.mel(sr=SR, n_fft=1024, n_mels=48, fmin=40)


def _cut_features(x):
    S = np.abs(librosa.stft(x, n_fft=1024, hop_length=CUT_HOP))
    return np.log1p(1000 * (_MEL_CUT @ S))


def refine_cut(x, y, t, left, right, before, after):
    """Moves the cut at t to where the left block stops matching and the right one
    starts, at most `before` seconds earlier and `after` seconds later."""
    t0, n = max(t - before, 0), int((before + after) * SR)
    q = x[int(t0 * SR):int(t0 * SR) + n]
    if len(q) < SR // 10:
        return t
    X = _cut_features(q)
    err = []
    for a, r in (left, right):
        Z = _cut_features(_interp(y, (a + r * t0) * SR, r, len(q)))
        Z = Z + (X - Z).mean(1, keepdims=True) * 0.5
        err.append(((X - Z) ** 2).mean(0))
    cost = np.concatenate([[0], np.cumsum(err[0] - err[1])])
    best = cost.min()
    # Several points are often equally good: keep the closest one to the estimate
    good = np.flatnonzero(cost <= best + 0.02 * (cost.max() - best))
    here = (t - t0) * SR / CUT_HOP
    return t0 + good[np.abs(good - here).argmin()] * CUT_HOP / SR


def distance(b, other):
    """How far a block goes, in seconds, from the line followed by another one."""
    return max(abs(b[2] + b[3] * t - other[2] - other[3] * t) for t in b[:2])


def drop_needless_jumps(x, y, blocks, tolerance=1.1):
    """Loops may match several places. Blocks take the offset of a neighbor, in place,
    whenever it explains them as well as their own."""
    def error(X, t0, a, r, n):
        Z = _cut_features(_interp(y, (a + r * t0) * SR, r, n))
        return float(np.mean((X - Z - (X - Z).mean(1, keepdims=True)) ** 2))

    for i in sorted(range(len(blocks)), key=lambda i: blocks[i][1] - blocks[i][0]):
        s, e, a, r = blocks[i]
        q = x[int(s * SR):int(e * SR)]
        X = _cut_features(q)
        own = error(X, s, a, r, len(q))
        for j in (i - 1, i + 1):
            if 0 <= j < len(blocks) and distance(blocks[i], blocks[j]) > 0.03:
                other = error(X, s, blocks[j][2], blocks[j][3], len(q))
                if other <= own * tolerance:
                    blocks[i][2:4] = blocks[j][2:4]
                    break


def center(F, frames=slice(None)):
    """Removes the mean of each band, i.e. the equalization, and then of each frame:
    otherwise, any two songs with the same rhythm would look similar."""
    F = F - F[:, frames].mean(1, keepdims=True)
    return F - F.mean(0, keepdims=True)


def verify(x, y, start, end, a, r):
    """Checks a block with fine features, as a song in the same key and tempo may look
    similar enough otherwise. Returns the parts that do match, as (start, end, match),
    where match is the median correlation: around 0 if unrelated, close to 1 if equal."""
    q = x[int(start * SR):int(end * SR)]
    w, h = int(2.0 * SR / CUT_HOP), int(0.5 * SR / CUT_HOP)
    X = _cut_features(q)
    Z = _cut_features(_interp(y, (a + r * start) * SR, r, len(q)))
    n = X.shape[1]
    if n < w:
        w = n
    t, c = [], []
    for i in range(0, n - w + 1, h):
        A, B = X[:, i:i + w], Z[:, i:i + w]
        A, B = center(A), center(B)
        power = (A ** 2).sum()
        if power > 0.02 * A.size:  # Otherwise it's silent, or too flat to tell
            t.append(i + w / 2)
            c.append((A * B).sum() / np.sqrt(power * (B ** 2).sum() + 1e-9))
    if not c:
        return [(start, end, 0.0)]
    t, c = np.array(t), np.array(c)
    good = scipy.ndimage.median_filter(c, 3, mode="nearest") >= MIN_MATCH
    if good.all():
        return [(start, end, float(np.median(c)))]

    # Similarity of each frame, to find where exactly it stops matching
    def edge(k, first, sign):
        """Edge around frame k of the matching part that has the frame `first`, and is
        before (sign=1) or after (sign=-1) the edge."""
        m = slice(max(int(first) - w, 0), int(first) + w)
        A, B = center(X, m), center(Z, m)
        p = (A * B).sum(0) / np.sqrt((A ** 2).sum(0) * (B ** 2).sum(0) + 1e-9)
        lo, hi = max(int(k) - 2 * w // 3, 0), min(int(k) + 2 * w // 3, n)
        g = np.cumsum((p[lo:hi] - 0.4)[::sign])
        j = int(g.argmax()) + 1
        return lo + j if sign > 0 else hi - j

    out, i = [], 0
    while i < len(good):
        if not good[i]:
            i += 1
            continue
        j = i
        while j + 1 < len(good) and good[j + 1]:
            j += 1
        s = start if i == 0 else start + edge(t[i], t[min(i + 2, j)], -1) * CUT_HOP / SR
        e = end if j == len(good) - 1 else \
            start + edge(t[j], t[max(j - 2, i)], 1) * CUT_HOP / SR
        if e - s >= MIN_BLOCK:
            out.append((s, min(e, end), float(np.median(c[i:j + 1]))))
        i = j + 1
    return out


# ------------------------------------------------------------------- All of it

def align(x, y, file_id="", video_id="", pitch_and_rate=None):
    """Aligns an original recording x with a YouTube recording y."""
    O, silent = coarse_features(x)
    Y, _ = coarse_features(y)
    dur_x, dur_y = len(x) / SR, len(y) / SR
    out = EditMap(file_id, video_id, dur_x, dur_y)
    rate, pitch, _ = pitch_and_rate or find_speed(O, Y)

    # YouTube, as if it had been processed like the original
    Yr = unit(shift_bins(resample_frames(Y, np.arange(int(len(Y) / rate)) * rate), pitch))
    S = unit(O) @ Yr.T
    path = viterbi(S.copy(), silent)
    runs = path_to_runs(path, silent)
    if not runs:
        return out
    # Excerpts are read at the right speed, and match better, the second time
    fits, _ = refine(x, y, runs, path, rate)
    fits, error = refine(x, y, runs, path, rate, fits)

    blocks = []  # Start, end, and line (offset, speed) that it follows
    for kt, ky in fits:
        for i in range(len(kt) - 1):
            r = (ky[i + 1] - ky[i]) / (kt[i + 1] - kt[i])
            blocks.append([kt[i], kt[i + 1], ky[i] - r * kt[i], r])
    drop_needless_jumps(x, y, blocks)
    # Join blocks that turn out to be the same one
    merged = [blocks[0]]
    for b in blocks[1:]:
        p = merged[-1]
        if distance(b, p) < (0.03 if abs(b[3] - p[3]) < 1e-6 else 0.008) and b[0] - p[1] < 2.0:
            p[1] = b[1]
        else:
            merged.append(b)
    for p, b in zip(merged, merged[1:]):
        jump = abs(p[2] + p[3] * b[0] - b[2] - b[3] * b[0])
        if b[0] - p[1] < 0.5 and jump > 0.01:
            cut = refine_cut(x, y, b[0], p[2:4], b[2:4],
                             min(1.0, (p[1] - p[0]) / 2), min(1.0, (b[1] - b[0]) / 2))
            p[1] = b[0] = cut
    # The edges are often silent, or lost to the length of the frames
    if merged[0][0] < 1.0:
        merged[0][0] = 0.0
    if dur_x - merged[-1][1] < 1.0:
        merged[-1][1] = dur_x
    for s, e, a, r in merged:
        # Never point outside of the YouTube recording
        s, e = max(s, -a / r), min(e, (dur_y - a) / r)
        if e - s > 0.1:
            out.blocks += [Block(s1, e1, a + r * s1, r, match)
                           for s1, e1, match in verify(x, y, s, e, a, r)]
    if not out.blocks:
        return out

    ok = ~silent
    inside = np.zeros(len(ok), bool)
    for b in out.blocks:
        inside[int(round(b.orig_start * FPS)):int(np.ceil(b.orig_end * FPS)) + 1] = True
    out.coverage = float((inside & ok).sum() / max(ok.sum(), 1))
    out.similarity = float(np.average([b.similarity for b in out.blocks],
                                      weights=[b.duration for b in out.blocks]))
    out.pitch = 0.0 if abs(pitch) < 0.1 else pitch
    out.timing_error_ms = None if error is None else round(error, 2)
    out.grade = grade(out)
    return out


def grade(m):
    """exact: same recording, at most with an offset. edited: everything is there,
    after cuts or speed changes. partial: some parts are missing. none: not a match,
    or not accurate enough, as with another performance of the song."""
    if not m.blocks or m.coverage < 0.3 or \
            (m.timing_error_ms or 0) > MAX_ERROR:
        return "none"
    if m.coverage < 0.95:
        return "partial"
    same = len(m.blocks) == 1 and abs(m.blocks[0].rate - 1) < 2e-4 and m.pitch == 0
    return "exact" if same else "edited"


def align_files(orig_path, yt_path, file_id=None, video_id=""):
    file_id = file_id or os.path.splitext(os.path.basename(orig_path))[0]
    return align(load(orig_path), load(yt_path), file_id, video_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("original")
    parser.add_argument("youtube")
    parser.add_argument("--video-id", default="")
    parser.add_argument("--out", help="Where to save the edit map")
    args = parser.parse_args()
    m = align_files(args.original, args.youtube, video_id=args.video_id)
    print("{}: {} (coverage {:.1%}, similarity {:.2f}, timing error {} ms, pitch {:+.2f})"
          .format(m.file, m.grade, m.coverage, m.similarity, m.timing_error_ms, m.pitch))
    for b in m.blocks:
        print("  original {:7.2f}-{:7.2f}  youtube {:7.2f}-{:7.2f}  speed {:+.3f}%"
              .format(b.orig_start, b.orig_end, b.yt_start, b.yt_end, (b.rate - 1) * 100))
    if args.out:
        m.save(args.out)
