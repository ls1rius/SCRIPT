"""Independent duration and end-age check, using lengths of interval unions."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def covered(ages, limit, duration):
    # Frame r covers end ages [r-d,r]. Only its portion after the last
    # frame can increase total length. Zero-length boundaries do not matter.
    last = np.r_[0, ages[:-1]]
    widths = np.minimum(limit[..., None], ages) - np.maximum(
        last, ages - duration[..., None]
    )
    return widths.clip(min=0).sum(axis=-1)


def independent(new, old, span):
    a, b = [span - np.asarray(seq[::-1], dtype=np.int64) for seq in (new, old)]
    gaps = np.concatenate([np.diff(x, prepend=0, append=span) for x in (a, b)])
    # Along limit = span - duration the union has knots only at full gaps.
    if np.any(covered(a, span - gaps, gaps) < covered(b, span - gaps, gaps)):
        return False
    # For fixed duration the difference has its minima at ends of
    # old covered segments or on the domain boundary. At fixed end,
    # each contribution is a clipped linear function of duration.
    limit = b[:, None]
    cap = span - limit
    durations = np.hstack(
        [np.broadcast_to(gaps, (len(b), len(gaps))), a - limit, b - limit, cap]
    ).clip(0, cap)
    return bool(np.all(covered(a, limit, durations) >= covered(b, limit, durations)))


def check(root):
    path = root / "choices.json"
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    assert sha == json.loads((root / "selection.json").read_text())["sha"]
    data = json.loads(path.read_text())["rows"]
    results = json.loads((root / "report.json").read_text())["rows"]
    assert len(data) == len(results) == 3114
    stats = {}
    checks = 0
    for r, out in zip(data, results):
        assert all(out[k] == v for k, v in r.items())
        t = r["ticks"]
        span = r["stop"] * 1000
        for m in ["suffix", "coordinate", "full", "global"]:
            assert independent(t[m], t["anchor"], span) == r["valid"][m], (
                r["uid"],
                r["phase"],
                m,
            )
            checks += 1
        if r["w"] == 32 and r["phase"] in ("R0", "E30"):
            group = "jitter" if r["group"] == "jitter" else "fixed"
            s = stats.setdefault(
                group,
                {
                    "n": 0,
                    "different": 0,
                    "violations": 0,
                    "hit_flips": 0,
                    "recent": {k: 0 for k in t},
                },
            )
            s["n"] += 1
            s["different"] += int(t["coordinate"] != t["suffix"])
            s["violations"] += int(not r["valid"]["coordinate"])
            s["hit_flips"] += int(out["ok"]["coordinate"] != out["ok"]["suffix"])
            for k, v in t.items():
                s["recent"][k] += sum(x >= span - 32000 for x in v)
    print(json.dumps({"sha": sha, "checks": checks, "early": stats}, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out)
