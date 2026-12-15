"""Single-query frame scoring, with optional symmetric use of answer candidates."""

import re

import numpy as np

from script_core.capacity_curve import top16

NEUTRAL = ("a photo", "a video frame", "a picture", "a scene")


def options(stem, prompt):
    parts = re.split(r"\n\(([ABCD])\) ", prompt)
    if (
        parts[0].strip() != stem.strip()
        or parts[1::2] != list("ABCD")
        or not all(s.strip() for s in parts[2::2])
    ):
        raise ValueError("bad prompt")
    return sorted(s.strip() for s in parts[2::2])


def z(x):
    return (x - x.mean(axis=-1, keepdims=True)) / np.maximum(
        x.std(axis=-1, keepdims=True), 1e-8
    )


def rank(times, sim):
    x = np.asarray(sim, dtype=np.float64)
    if (
        x.shape != (9, 192)
        or not np.isfinite(x).all()
        or times != sorted(set(times))
        or len(times) != 192
    ):
        raise ValueError("invalid single-question scores")
    stem = x[0]
    opts = x[1:5]
    std = z(opts)
    scores = {
        "solo": stem,
        "center": stem - x[5:].mean(0),
        "mean": z(stem) + z(opts.mean(0)),
        "spread": z(stem) + z(std.std(0)),
        "max": z(stem) + z(std.max(0)),
    }
    return {key: top16(times, v, range(192)) for key, v in scores.items()}
