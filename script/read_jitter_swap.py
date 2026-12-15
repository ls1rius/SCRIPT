"""Matched one-image interventions in the same causal W32 bank."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import (
    HEADER,
    RecentKey8,
    freeze,
    jitter,
    load,
    read,
    reader,
    top16,
    write,
)
from script_core.sealed_index import decode

DESIGN = "f6b47e13437cf22908bc8aebeac0d0000ef43e5c4ace77da8d5bb5a3dc55971e"
HIDDEN = [f"U{i}" for i in range(4)]


def select(times, scores, lo, end):
    assert len(times) == len(scores) == 192 and times == sorted(set(times))
    assert np.isfinite(scores).all() and lo < end
    bins = {int(t): t for t in times}
    assert len(bins) == 192
    outside = [i for i, t in enumerate(times) if t < lo or t >= end + 3]
    context = sorted(
        times[i] for i in sorted(outside, key=lambda i: (-scores[i], i))[:15]
    )
    assert len(context) == 15
    rank = sum(t < lo for t in context)
    choices = {}
    for i in range(4):
        t = bins[end - 1 + i]
        row = context[:rank] + [t] + context[rank:]
        assert row == sorted(set(row)) and sum(lo <= v < end for v in row) == int(
            i == 0
        )
        choices[str(i)] = row
    return {a + i: ts for a in "UT" for i, ts in choices.items()}, rank


def build(base):
    groups, prompts, gold, src = load(base)
    assert read(base / "answers_check.json")["verified"] == 281
    tasks, imgs, meta = {}, {}, {}
    for part, cases in groups.items():
        d = base / part / "gpu-32/shards/s0"
        for k, c in cases.items():
            rec = read(d / (k + ".json"))
            for u, q in c["asks"].items():
                lo, end = gold[u]["bounds"]
                n = q["start"]
                assert n == end + jitter(u)
                if n - end < 3:
                    continue
                f = d / k / f"{n}.bin"
                assert reader.sha(f) == rec["hashes"][f.name]
                b = RecentKey8.restore(f.read_bytes(), 32)
                assert b.n == n and not b.pending
                times = [HEADER.unpack_from(v)[0] / 1000 for v in b.entries.values()]
                row = rec["rows"][u]["R0"]
                assert (
                    times[-1] < n
                    and row["n"] == n
                    and top16(times, row["scores"], range(192)) == row["times"]
                )
                arms, rank = select(times, row["scores"], lo, end)
                frames = {}
                for t in {t for ts in arms.values() for t in ts}:
                    v = b.entries[int(t)]
                    stamp, size = HEADER.unpack_from(v)
                    assert stamp == round(t * 1000)
                    rgb = v[8 : 8 + size]
                    assert imgs.setdefault(k, {}).setdefault(f"{stamp}.jpg", rgb) == rgb
                    if end - 1 <= t < end + 3:
                        frames[int(t)] = np.asarray(decode(rgb), dtype=np.int16)
                assert u not in meta
                meta[u] = {
                    "key": k,
                    "rank": rank,
                    "mae": [
                        float(np.abs(frames[i] - frames[i + 1]).mean())
                        for i in (end - 1, end + 1)
                    ],
                }
                tasks.setdefault(k, {})[u] = {
                    "prompt": prompts[k][u]["prompt"],
                    "selections": arms,
                }
    assert len(meta) == 255
    buckets = [[] for _ in range(3)]
    for k in sorted(tasks, key=lambda k: (-len(tasks[k]), k)):
        min(buckets, key=lambda ks: sum(len(tasks[x]) for x in ks)).append(k)
    return buckets, tasks, imgs, meta, gold, src


def prepare(root):
    assert reader.sha(root / "design.json") == DESIGN
    base = (ROOT / read(root / "design.json")["source"]).resolve()
    parts, tasks, imgs, meta, _, src = build(base)
    archive = Path(read(src / "protocol.json")["key8"])
    write(root / "meta.json", meta)
    for i, keys in enumerate(parts):
        out = root / f"part-{i}"
        out.mkdir()
        for k in keys:
            d = out / "data" / k
            d.mkdir(parents=True)
            for f, rgb in imgs[k].items():
                (d / f).write_bytes(rgb)
        key = keys[0]
        uid = next(iter(tasks[key]))
        (f,) = archive.glob(f"part-*/shards/s0/{uid}.json")
        g = read(f)["key8"]
        (out / "gate.key8").symlink_to(src / "data" / (key + ".key8"))
        write(
            out / "gate.json",
            {"uid": uid, "key": key, "times": g["times"], "raw": g["raw"]},
        )
        write(out / "cases.json", {k: tasks[k] for k in keys})
        n = sum(len(tasks[k]) for k in keys)
        write(
            out / "protocol.json",
            {
                "model": str(reader.MODEL_7B),
                "at": reader.now(),
                "questions": n,
                "untimed_arms": HIDDEN,
                "base": str(base),
            },
        )
        freeze(out, design=DESIGN)
        print(out, n, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    prepare(p.parse_args().out.resolve())
