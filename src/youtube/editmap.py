"""Edit maps: how an original Harmonix recording is assembled from a YouTube one.

An edit map holds a list of blocks. Inside a block, a time `t` (in seconds) of
the original recording is found in the YouTube recording at

    yt_start + (t - orig_start) * rate

so `rate` > 1 means that the original was sped up with respect to YouTube.
`pitch` is the transposition of the original with respect to YouTube, in
semitones. Parts of the original not covered by any block do not exist in the
YouTube recording.
"""

import json
from dataclasses import asdict, dataclass, field
from typing import List, Optional


@dataclass
class Block:
    orig_start: float
    orig_end: float
    yt_start: float
    rate: float = 1.0
    similarity: float = 0.0

    @property
    def yt_end(self):
        return self.to_yt(self.orig_end)

    @property
    def duration(self):
        return self.orig_end - self.orig_start

    def to_yt(self, t):
        return self.yt_start + (t - self.orig_start) * self.rate


@dataclass
class EditMap:
    file: str
    video_id: str
    orig_duration: float
    yt_duration: float
    pitch: float = 0.0
    grade: str = "none"
    coverage: float = 0.0
    similarity: float = 0.0
    timing_error_ms: Optional[float] = None
    blocks: List[Block] = field(default_factory=list)

    def missing(self, min_duration=0.05):
        """Regions of the original that are not in the YouTube recording."""
        out, t = [], 0.0
        for b in self.blocks:
            if b.orig_start - t > min_duration:
                out.append((t, b.orig_start))
            t = max(t, b.orig_end)
        if self.orig_duration - t > min_duration:
            out.append((t, self.orig_duration))
        return out

    def to_yt(self, t):
        """Maps an original time to YouTube, or None if it is not there."""
        for i, b in enumerate(self.blocks):
            last = i == len(self.blocks) - 1
            if b.orig_start <= t < b.orig_end or (last and t == b.orig_end):
                return b.to_yt(t)
        return None

    def save(self, path):
        d = asdict(self)
        for b in d["blocks"]:
            for k in b:
                b[k] = round(b[k], 7 if k == "rate" else 4)
        for k in ("orig_duration", "yt_duration", "pitch", "coverage", "similarity"):
            d[k] = round(d[k], 4)
        d["missing"] = [[round(a, 4), round(b, 4)] for a, b in self.missing()]
        with open(path, "w") as f:
            json.dump(d, f, indent=1)
            f.write("\n")

    @classmethod
    def load(cls, path):
        with open(path) as f:
            d = json.load(f)
        d.pop("missing", None)
        d["blocks"] = [Block(**b) for b in d["blocks"]]
        return cls(**d)
