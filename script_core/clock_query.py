"""Read addresses explicitly supplied by the question, without labels or options."""

import re

from script_core.capacity_curve import subgrids

STAMP = re.compile(r"\b(\d+):(\d\d)\b")


def target(stem):
    if "(A)" in stem:
        raise ValueError("expected stem, not answer options")
    values = [int(a) * 60 + int(b) for a, b in STAMP.findall(stem)]
    return (values[0] + values[-1]) / 2 if values else None


def grids(n, times):
    if sorted(set(times)) != times or len(times) != 192:
        raise ValueError("need the 192-slot time grid")
    return {k: [times[i] for i in idx] for k, idx in subgrids(n).items()}


def nearest(pool, center):
    if len(pool) < 16 or sorted(set(pool)) != pool:
        raise ValueError("bad pool")
    return sorted(sorted(pool, key=lambda t: (abs(t - center), t))[:16])


def choose(pool, stem):
    center = target(stem)
    if center is None:
        raise ValueError("missing timestamp")
    full = pool["k192"]
    picked = nearest(full, center)
    start = full.index(picked[0])
    assert len(full) == 192 and full[start : start + 16] == picked
    shift = start + 88 if start < 88 else start - 88
    other = full[shift : shift + 16]
    assert len(other) == 16 and not set(other) & set(picked)
    return {
        "k16": pool["k16"],
        "clock64": nearest(pool["k64"], center),
        "clock192": picked,
        "displaced": other,
    }


def display_clock(case, arm):
    return case["selections"]["clock192" if arm == "displaced" else arm]
