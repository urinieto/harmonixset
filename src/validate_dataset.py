"""Checks the consistency of the dataset.

    python validate_dataset.py

Errors (exit code 1) break the format of the files. Warnings are for a person to review.
"""

import argparse
import difflib
import json
import os
import re
import sys
import unicodedata

import numpy as np
import pandas as pd

DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../dataset")


def simplify(s):
    s = unicodedata.normalize("NFKD", s.lower().replace("&", "and"))
    return re.sub(r"[^a-z0-9]", "", s.encode("ascii", "ignore").decode())


def is_title_unlikely(file_id, title, artist):
    """File names are made of the title (and sometimes the artist) of the track."""
    name = simplify(file_id.split("_", 1)[1])
    blocks = difflib.SequenceMatcher(None, name, simplify(title) + simplify(artist),
                                     autojunk=False).get_matching_blocks()
    return sum(b.size for b in blocks if b.size > min(2, len(name) - 1)) < 0.3 * len(name)


def validate(dataset=DATASET):
    """Returns two lists of (file, message): errors and warnings."""
    errors, warnings = [], []
    meta = pd.read_csv(os.path.join(dataset, "metadata.csv")).set_index("File")
    urls = pd.read_csv(os.path.join(dataset, "youtube_urls.csv")).set_index("File")
    scores = pd.read_csv(os.path.join(dataset, "youtube_alignment_scores.csv")).set_index("File")
    ids = set(meta.index)
    for name, found in (
            ("youtube_urls.csv", set(urls.index)),
            ("youtube_alignment_scores.csv", set(scores.index)),
            *((d, {os.path.splitext(f)[0] for f in os.listdir(os.path.join(dataset, d))
                   if not f.startswith(".")})
              for d in ("beats_and_downbeats", "segments", "jams"))):
        errors += [(f, "missing in " + name) for f in sorted(ids - found)]
        errors += [(f, "only in " + name) for f in sorted(found - ids)]
    for f, url in urls.URL.items():
        if not re.fullmatch(r"https?://www\.youtube\.com/watch\?v=[\w-]{11}", str(url)):
            errors.append((f, "wrong URL: {}".format(url)))
    for url, files in urls.groupby("URL").groups.items():
        if len(files) > 1:
            warnings.append((files[0], "shares its URL with " + ", ".join(files[1:])))

    for f in sorted(ids):
        if is_title_unlikely(f, meta.Title[f], meta.Artist[f]):
            warnings.append((f, "is this really `{}` by {}?".format(
                meta.Title[f], meta.Artist[f])))
        beats = np.loadtxt(os.path.join(dataset, "beats_and_downbeats", f + ".txt"), ndmin=2)
        with open(os.path.join(dataset, "segments", f + ".txt")) as fh:
            segs = [line.split(None, 1) for line in fh if line.strip()]
        if beats.shape[1] != 3:
            errors.append((f, "beats don't have 3 columns"))
            continue
        if any(len(s) != 2 for s in segs):
            errors.append((f, "segments don't have 2 columns"))
            continue
        starts = np.array([float(s[0]) for s in segs])
        if (np.diff(beats[:, 0]) <= 0).any():
            errors.append((f, "beats are not sorted"))
        if (np.diff(starts) <= 0).any():
            errors.append((f, "segments are not sorted"))
        if segs[-1][1].strip() != "end":
            warnings.append((f, "segments don't finish with `end`"))
        bpm = 60 / np.median(np.diff(beats[:, 0]))
        ratio = bpm / meta.BPM[f]
        if abs(ratio - 1) > 0.04:
            octave = min(abs(ratio / k - 1) for k in (0.5, 2)) < 0.04
            warnings.append((f, "BPM is {:g} but beats are at {:.1f}{}".format(
                meta.BPM[f], bpm, " (half or double tempo)" if octave else "")))
        with open(os.path.join(dataset, "jams", f + ".jams")) as fh:
            jam = json.load(fh)
        for a in jam["annotations"]:
            if a["namespace"] == "beat":
                t = np.array([d["time"] for d in a["data"]])
                if len(t) != len(beats) or np.abs(t - beats[:, 0]).max() > 0.002:
                    warnings.append((f, "beats in JAMS are different"))
            elif a["namespace"] == "segment_open":
                got = [d["value"] for d in a["data"]]
                want = [s[1].strip() for s in segs]
                if got not in (want, want[:-1]):
                    warnings.append((f, "segment labels in JAMS are different"))
    return errors, warnings


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__,
                            formatter_class=argparse.RawDescriptionHelpFormatter).parse_args()
    errors, warnings = validate()
    for kind, rows in (("WARNING", warnings), ("ERROR", errors)):
        for f, msg in rows:
            print("{} {}: {}".format(kind, f, msg))
    print("{} errors, {} warnings".format(len(errors), len(warnings)))
    sys.exit(bool(errors))
