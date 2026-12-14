"""Samples: several images of one physical sample.

A sample's name comes from the image file name: its first word, plus a
magnification word if there is one, so different magnifications of one
sample stay apart:

    "13 1.tif", "13 4.tif", "13.tif"  -> "13"
    "13 5x.tif", "13 5x random.tif"   -> "13 5x"
    "AB4 dense 2.tif"                 -> "AB4"

Any image can be assigned to another sample by hand.
"""
from __future__ import annotations

import re
from pathlib import Path

_WORD_SPLIT = re.compile(r"[\s_]+")
_MAGNIFICATION = re.compile(r"^\d+(?:[.,]\d+)?x$", re.IGNORECASE)


def auto_sample(path: str) -> str:
    words = [w for w in _WORD_SPLIT.split(Path(path).stem) if w]
    if not words:
        return Path(path).stem
    mag = next((w for w in words[1:] if _MAGNIFICATION.match(w)), None)
    return f"{words[0]} {mag.lower()}" if mag else words[0]


def natural_key(s: str):
    """Sort "3" before "13" (and "13 2" before "13 10")."""
    return [(0, int(t), "") if t.isdigit() else (1, 0, t.lower())
            for t in re.split(r"(\d+)", s) if t]


def group_by_sample(paths, sample_of) -> dict[str, list[str]]:
    """{sample: [paths]} in the order the samples first appear."""
    out: dict[str, list[str]] = {}
    for p in paths:
        out.setdefault(sample_of(p), []).append(p)
    return out
