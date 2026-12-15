"""CPU development study of clustering relevance versus preserving temporal diversity."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import bank
from script.audit_readout_gains import distance
from script.run_online_pilot import read, reader, write
from script_core.clock_query import target


def choices(t, v):
    v = np.asarray(v, dtype=float)
    assert len(t) == 192 and v.shape == (192,) and np.isfinite(v).all()
    order = np.argsort(-v, kind="stable")
    panels = {"global": order[:16]}
    j = np.arange(len(t))
    smooth = np.array([v[max(0, i - 1) : i + 2].mean() for i in j])
    panels["smooth3"] = np.argsort(-smooth, kind="stable")[:16]
    for size in [2, 4, 8, 16]:
        blocks = np.lib.stride_tricks.sliding_window_view(v, size)
        mass = blocks.mean(axis=1)
        chosen = set()
        for start in np.argsort(-mass, kind="stable"):
            win = set(range(start, start + size))
            if chosen & win:
                continue
            chosen.update(win)
            if len(chosen) == 16:
                break
        assert len(chosen) == 16
        panels[f"block{size}"] = sorted(chosen)
        closest = set()
        for seed in order:
            if seed in closest:
                continue
            adjacent = sorted(
                (i for i in j if i not in closest),
                key=lambda i: (abs(t[i] - t[seed]), i),
            )
            closest.update(adjacent[:size])
            if len(closest) == 16:
                break
        panels[f"peak{size}"] = sorted(closest)
    for radius in [1, 2, 4]:
        chosen = []
        for i in order:
            if all(abs(i - k) > radius for k in chosen):
                chosen.append(i)
            if len(chosen) == 16:
                break
        panels[f"spaced{radius}"] = chosen
    assert all(len(set(x)) == len(x) == 16 for x in panels.values())
    return {k: [t[i] for i in sorted(idx)] for k, idx in panels.items()}


def analyze(src, out):
    reader.clean.verify(src)
    rows = []
    sources = read(src / "sources.json")
    labels = read(src / "evaluation.json")
    for key, qs in read(src / "cases.json").items():
        t = bank(src / "states" / key / "compressed.bin")
        file = Path(sources[key]["retrieval"])
        assert reader.sha(file) == sources[key]["sha"]
        v = read(file)
        assert list(qs) == v["uids"]
        for uid, scores in zip(v["uids"], v["scores"]):
            bounds = labels[uid]["bounds"]
            if not bounds or bounds[1] - bounds[0] > 60:
                continue
            groups = choices(t, scores)
            q = qs[uid]
            assert groups["global"] == q["selections"]["high16"]
            rows.append(
                {
                    "uid": uid,
                    "key": key,
                    "cue": target(q["prompt"].split("(A)")[0]) is not None,
                    "dist": {k: distance(ts, bounds) for k, ts in groups.items()},
                }
            )
    assert len(rows) == 181

    def profile(z):
        return {
            k: [sum(r["dist"][k] <= m for r in z) for m in [0, 30, 90]]
            for k in rows[0]["dist"]
        }

    data = {
        "at": reader.now(),
        "tolerance": [0, 30, 90],
        "all": profile(rows),
        "uncued": profile([r for r in rows if not r["cue"]]),
        "rows": rows,
    }
    write(out, data)
    print(data["all"], data["uncued"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    analyze(a.src, a.out)
