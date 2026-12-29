"""Moves the annotations of a track to the timeline of its YouTube recording.

    python warp_annotations.py [FILE_ID ...] --out ../../dataset/youtube_annotations

The audio stays untouched. For each track this writes, in the original formats:

* beats_and_downbeats/ID.txt: bars are renumbered, as cuts may reorder them.
* segments/ID.txt: parts of YouTube that the game version didn't have, and thus were
  never annotated, are labeled as `unannotated`. Ignore them when evaluating.
* regions/ID.txt: start and end of each annotated region.
"""

import argparse
import os

import numpy as np

try:
    from .editmap import EditMap
except ImportError:
    from editmap import EditMap

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../dataset")
UNANNOTATED = "unannotated"
EPS = 1e-3


def read_beats(path):
    with open(path) as f:
        rows = [line.split() for line in f if line.strip()]
    return [(float(t), int(pos), int(bar)) for t, pos, bar in rows]


def read_segments(path):
    with open(path) as f:
        rows = [line.split(None, 1) for line in f if line.strip()]
    return [(float(t), label.strip()) for t, label in rows]


def regions(edit_map):
    """Annotated parts of the YouTube recording, as (start, end, block), sorted and
    without overlaps. The longest block wins when the original repeats something."""
    out = []
    for b in sorted(edit_map.blocks, key=lambda b: -b.duration):
        free = [(b.yt_start, b.yt_end)]
        for s, e, _ in out:
            free = [p for a, z in free for p in ((a, min(z, s)), (max(a, e), z))
                    if p[1] - p[0] > EPS]
        out += [(a, z, b) for a, z in free]
    return sorted(out, key=lambda r: r[0])


def from_yt(b, t):
    return b.orig_start + (t - b.yt_start) / b.rate


def warp_beats(beats, edit_map):
    out = []
    bar, last = 0, None
    regs = regions(edit_map)
    for i, (s, e, b) in enumerate(regs):
        touching = i + 1 < len(regs) and regs[i + 1][0] - e < 0.05
        last_block = b is edit_map.blocks[-1]
        for t, pos, orig_bar in beats:
            y = b.to_yt(t)
            # A beat right at a cut belongs to what comes next
            if s - EPS <= y < e - (0.03 if touching else -EPS if last_block else EPS):
                if out and y - out[-1][0] < 0.03:
                    continue
                if orig_bar != last or pos == 1:
                    bar += 1
                last = orig_bar
                out.append((max(y, 0.0), pos, bar))
        last = None if not touching else last
    return out


def warp_segments(segments, edit_map):
    """`end` marks the end of the annotations, as in the original files."""
    out, prev_end = [], 0.0
    starts = np.array([t for t, _ in segments])

    def add(t, label, force=False):
        if out and t - out[-1][0] < 0.05:
            out.pop()  # Too short to be a segment
        if not out or out[-1][1] != label or force:
            out.append((t, label))

    for s, e, b in regions(edit_map):
        if s - prev_end > 0.05:
            add(prev_end, UNANNOTATED)
        t0 = from_yt(b, s)
        k = int(np.searchsorted(starts, t0 + 0.03, "right")) - 1
        if k >= 0 and segments[k][1] != "end":
            # Not a boundary by itself, unless the label changes or it was one
            add(s, segments[k][1], force=abs(starts[k] - t0) < 0.03)
        elif k >= 0 or s > 0.05:
            add(s, UNANNOTATED)
        for t, label in segments:
            y = b.to_yt(t)
            if s + 0.03 < y < e - 0.03:
                add(y, UNANNOTATED if label == "end" else label, force=True)
        prev_end = e
    if edit_map.yt_duration - prev_end > 0.05 and out:
        add(prev_end, UNANNOTATED)
    if out:
        if out[-1][1] == UNANNOTATED:
            out[-1] = (out[-1][0], "end")
        else:
            out.append((prev_end, "end"))
    return out


def warp_track(file_id, edit_map, out_dir, dataset=DATASET):
    beats = read_beats(os.path.join(dataset, "beats_and_downbeats", file_id + ".txt"))
    segs = read_segments(os.path.join(dataset, "segments", file_id + ".txt"))
    lines = {
        "beats_and_downbeats": ["{:.6f}\t{}\t{}".format(*b)
                                for b in warp_beats(beats, edit_map)],
        "segments": ["{:.6f} {}".format(*s) for s in warp_segments(segs, edit_map)],
        "regions": ["{:.6f}\t{:.6f}".format(s, e) for s, e, _ in regions(edit_map)]}
    for name, content in lines.items():
        os.makedirs(os.path.join(out_dir, name), exist_ok=True)
        with open(os.path.join(out_dir, name, file_id + ".txt"), "w") as f:
            f.write("\n".join(content) + "\n")


def available(dataset=DATASET):
    d = os.path.join(dataset, "youtube_edits")
    return sorted(f[:-5] for f in os.listdir(d) if f.endswith(".json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("files", nargs="*", help="Ids of the tracks (default: all)")
    parser.add_argument("--out", default=os.path.join(DATASET, "youtube_annotations"))
    args = parser.parse_args()
    files = args.files or available()
    for f in files:
        warp_track(f, EditMap.load(os.path.join(DATASET, "youtube_edits", f + ".json")),
                   args.out)
    print("Wrote the annotations of {} tracks to {}".format(len(files), args.out))
