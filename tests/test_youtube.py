"""Tests with synthetic audio: no recordings are needed."""

import numpy as np
import pytest

import align as al
import render_audio as ra
import warp_annotations as wa
from editmap import Block, EditMap
from find_candidates import rank, video_id


def song(seconds=70, sr=al.SR, seed=0):
    """Random chords and drums, that never repeat."""
    rng = np.random.default_rng(seed)
    x = np.zeros(int(seconds * sr), np.float32)
    n = int(0.25 * sr)
    t = np.arange(n) / sr
    for i in range(int(seconds / 0.25)):
        y = sum(np.sin(2 * np.pi * 110 * 2 ** (k / 12) * t * h) / h
                for k in rng.integers(0, 36, 3) for h in (1, 2, 3))
        y = y * np.exp(-6 * t) * rng.uniform(0.3, 1)
        y += rng.normal(size=n) * np.exp(-60 * t) * rng.uniform(0, 2)
        x[i * n:(i + 1) * n] += y.astype(np.float32)
    return x / np.abs(x).max()


def cut(x, a, b, sr=al.SR):
    return x[int(a * sr):int(b * sr)]


def emap(blocks, orig=40.0, yt=60.0, **kw):
    return EditMap("test", "x" * 11, orig, yt, blocks=[Block(*b) for b in blocks], **kw)


def test_align_offset():
    y = song()
    m = al.align(cut(y, 7.3, 60), y)
    assert m.grade == "exact"
    assert m.to_yt(20) == pytest.approx(27.3, abs=0.002)


def test_align_cuts_and_gap():
    y, other = song(), song(12, seed=9)
    x = np.concatenate([cut(y, 5, 20), cut(y, 41, 60), other])
    m = al.align(x, y)
    assert m.grade == "partial"
    assert len(m.blocks) == 2
    assert m.blocks[0].orig_end == pytest.approx(15, abs=0.05)
    for t in (1, 14, 16, 30):
        assert m.to_yt(t) == pytest.approx(t + 5 if t < 15 else t + 26, abs=0.003)
    assert m.missing()[-1][0] == pytest.approx(34, abs=0.3)
    assert m.to_yt(40) is None


@pytest.mark.parametrize("rate", [0.97, 1.0245])
def test_align_varispeed(rate):
    y = song()
    x = ra.read(y[:, None], 4 * al.SR / ra.SR, int(60 / rate * al.SR), rate)[:, 0]
    m = al.align(x, y)
    assert m.blocks[0].rate == pytest.approx(rate, abs=1e-4)
    assert m.pitch == pytest.approx(12 * np.log2(rate), abs=0.1)
    assert m.to_yt(30) == pytest.approx(4 + 30 * rate, abs=0.003)


def test_align_changing_speed():
    """The speed drifts along the whole song, as in a DJ mix."""
    y = song(150)
    t = np.arange(int(140 * al.SR)) / al.SR
    pos = 3 + 1.004 * t + 0.008 * t ** 2 / (2 * 140)  # From +0.4% to +1.2%
    x = np.interp(pos, np.arange(len(y)) / al.SR, y).astype(np.float32)
    m = al.align(x, y)
    assert m.grade == "edited"
    for i in range(5, 140, 15):
        assert m.to_yt(i) == pytest.approx(3 + 1.004 * i + 0.008 * i ** 2 / 280, abs=0.02)


def test_align_unrelated():
    assert al.align(song(40, seed=1), song(50, seed=2)).grade == "none"


def test_editmap_roundtrip(tmp_path):
    m = emap([(0, 10, 5, 1.01, 0.9), (12, 40, 30, 1.01, 0.8)], grade="partial")
    m.save(tmp_path / "m.json")
    n = EditMap.load(tmp_path / "m.json")
    assert n == m
    assert n.missing() == [(10, 12)]
    assert n.to_yt(11) is None and n.to_yt(40) == pytest.approx(58.28)


def test_warp_beats():
    beats = [(float(t), t % 4 + 1, t // 4 + 1) for t in range(40)]
    # The second half of the original comes first on YouTube
    out = wa.warp_beats(beats, emap([(0, 20, 30, 1), (20, 40, 2, 1)]))
    assert [b[0] for b in out] == [float(t) for t in [*range(2, 22), *range(30, 50)]]
    assert [b[1] for b in out] == [t % 4 + 1 for t in range(20)] * 2
    assert np.diff([b[2] for b in out]).min() >= 0


def test_warp_segments():
    segs = [(0.0, "intro"), (10.0, "verse"), (30.0, "chorus"), (40.0, "end")]
    # 20 s of YouTube were removed in the middle of the verse
    m = emap([(0, 20, 5, 1), (20, 40, 45, 1)], yt=70)
    assert wa.warp_segments(segs, m) == [
        (0.0, "unannotated"), (5, "intro"), (15, "verse"), (25, "unannotated"),
        (45, "verse"), (55, "chorus"), (65, "end")]
    # A cut without anything missing isn't a boundary
    m = emap([(0, 20, 0, 1), (20, 40, 20, 1)], yt=40)
    assert wa.warp_segments(segs, m) == [(0, "intro"), (10, "verse"), (30, "chorus"), (40, "end")]


def test_warp_repeated():
    """The original plays the same part of YouTube twice: it is annotated once."""
    regs = wa.regions(emap([(0, 20, 10, 1), (20, 30, 15, 1)]))
    assert [(s, e) for s, e, _ in regs] == [(10, 30)]


def test_render():
    y = np.repeat(song(50, ra.SR)[:, None], 2, 1)
    m = emap([(0, 10, 5, 1), (10, 20, 30, 1), (25, 30, 2, 1)], orig=32, yt=50)
    z = ra.render(y, m)
    assert len(z) == 32 * ra.SR
    sr = ra.SR
    np.testing.assert_allclose(z[sr:9 * sr], y[6 * sr:14 * sr], atol=1e-3)
    np.testing.assert_allclose(z[11 * sr:19 * sr], y[31 * sr:39 * sr], atol=1e-3)
    assert not z[21 * sr:24 * sr].any() and not z[31 * sr:].any()


@pytest.mark.parametrize("pitch", [0.0, 12 * np.log2(1.03)])
def test_render_speed(pitch):
    """What is rendered is aligned with the original at any point."""
    y = song(45, ra.SR)
    m = emap([(0, 35, 3, 1.03)], orig=35, yt=45, pitch=pitch)
    z = ra.render(np.repeat(y[:, None], 2, 1), m)[:, 0]
    n = al.align(z[::2], y[::2])
    assert n.pitch == pytest.approx(pitch, abs=0.1)
    assert n.to_yt(15) == pytest.approx(m.to_yt(15), abs=0.02)


def test_search():
    assert video_id("http://www.youtube.com/watch?v=iBHNgV6_znU") == "iBHNgV6_znU"
    good = dict(title="Halo", channel="Beyoncé - Topic", duration=261)
    live = dict(title="Beyoncé - Halo (Live)", channel="Someone", duration=280)
    assert rank(good, "Halo", "Beyoncé") > rank(live, "Halo", "Beyoncé")


def test_loudness_check():
    import loudness as lo
    y = song(60)
    ref = lo.loudness(y)
    assert ref.shape == (60 * lo.FPS, 5) and ref.dtype == np.uint8
    noisy = 0.5 * y + 0.001 * np.random.default_rng(0).normal(size=len(y)).astype(np.float32)
    ok, good, lag = lo.summary(lo.compare(ref, lo.loudness(noisy)))
    assert ok and good == 1 and abs(lag) < 2
    late = np.concatenate([np.zeros(int(0.1 * al.SR), np.float32), y])
    ok, _, lag = lo.summary(lo.compare(ref, lo.loudness(late)))
    assert not ok and lag == pytest.approx(100, abs=5)
    assert not lo.summary(lo.compare(ref, lo.loudness(song(60, seed=5))))[0]


def test_loudness_fetch(tmp_path):
    import tarfile
    import loudness as lo
    src = tmp_path / "loudness"
    src.mkdir()
    np.savez_compressed(src / "x.npz", level=np.ones((3, 5), np.uint8))
    with tarfile.open(tmp_path / "a.tgz", "w:gz") as tar:
        tar.add(src, "loudness")
    out = tmp_path / "out"
    out.mkdir()
    lo.fetch((tmp_path / "a.tgz").as_uri(), str(out))
    assert lo.read("x", str(out / "loudness")).shape == (3, 5)
