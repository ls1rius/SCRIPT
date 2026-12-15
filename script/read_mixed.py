"""Build three balanced reader jobs and validate fixed decisions against prior W32 archives."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import (
    HEADER,
    PHASES,
    RecentKey8,
    freeze,
    load,
    read,
    reader,
    write,
)
from script_core.age_route import probability, route
from script_core.local_read import select
from script_core.mixed_read import mixed

DESIGN = "1dce33b1578c34d051ba3e8ece94863071fd522c2ad8f605311b32b3d3598e19"
MODEL = "ba640d9b30d08d1a68591315d71d9024711f301b6ac0df8234fc066447f924c5"
CHOICES = "1dc1b19dbfcab4a3be2ecff7b3bb6d206f65f28e2f9b80e07e763c7cc967efee"


def construct(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    base = ROOT / plan["source"]
    gate = ROOT / plan["gate"]
    assert (
        reader.sha(gate / "model.json") == MODEL
        and reader.sha(gate / "choices.json") == CHOICES
    )
    params = read(gate / "model.json")
    decisions = {(r["uid"], r["phase"]): r for r in read(gate / "choices.json")}
    groups, prompts, gold, src = load(base)
    tasks, imgs, details = {}, {}, {}
    for part, cases in groups.items():
        d = base / part / "gpu-32/shards/s0"
        for k, c in cases.items():
            rec = read(d / (k + ".json"))
            for u, q in c["asks"].items():
                old = read(base / part / "qa/shards/s0" / f"{u}.json")
                arms = {}
                assert u not in details
                details[u] = {}
                for p, delay in PHASES:
                    z = rec["rows"][u][p]
                    n = q["start"] + delay
                    f = d / k / f"{n}.bin"
                    assert reader.sha(f) == rec["hashes"][f.name] and z["n"] == n
                    b = RecentKey8.restore(f.read_bytes(), 32)
                    assert b.n == n and not b.pending
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in b.entries.values()
                    ]
                    s = z["scores"]
                    options = select(times, s)
                    a = decisions.pop((u, p))
                    assert (
                        a["key"] == k
                        and a["choice"] == route(s, params)
                        and a["prob"] == probability(s, params)
                    )
                    assert (
                        options["global"]
                        == z["times"]
                        == a["global"]
                        == old[p + "_W32"]["times"]
                    )
                    assert (
                        options["uniform"]
                        == a["uniform"]
                        == old[p + "_uniform"]["times"]
                    )
                    seq = mixed(times, s)
                    reuse = next(
                        (tag for tag, v in old.items() if v["times"] == seq), None
                    )
                    details[u][p] = {
                        "key": k,
                        "part": part,
                        "times": seq,
                        "reuse": reuse,
                        "switch": a["choice"] == "uniform",
                        "overlap": len(set(seq) & set(a["global"])),
                    }
                    if reuse:
                        continue
                    arms[p] = seq
                    for t in seq:
                        v = b.entries[int(t)]
                        stamp, size = HEADER.unpack_from(v)
                        raw = v[8 : 8 + size]
                        assert (
                            stamp == round(1000 * t)
                            and imgs.setdefault(k, {}).setdefault(f"{stamp}.jpg", raw)
                            == raw
                        )
                if arms:
                    tasks.setdefault(k, {})[u] = {
                        "prompt": prompts[k][u]["prompt"],
                        "selections": arms,
                    }
    assert (
        not decisions
        and len(details) == 281
        and sum(v["switch"] for row in details.values() for v in row.values()) == 171
    )
    parts = [[] for _ in range(3)]
    for k in sorted(tasks, key=lambda k: (-len(tasks[k]), k)):
        min(parts, key=lambda keys: sum(len(tasks[j]) for j in keys)).append(k)
    return parts, tasks, imgs, details, src, gold, base


def prepare(root):
    parts, tasks, imgs, details, src, _, _ = construct(root)
    prepare_parts(root, parts, tasks, imgs, details, src, DESIGN)


def prepare_parts(root, parts, tasks, imgs, details, src, design):
    write(root / "details.json", details)
    archive = Path(read(src / "protocol.json")["key8"])
    for i, keys in enumerate(parts):
        out = root / f"part-{i}"
        out.mkdir()
        for k in keys:
            folder = out / "data" / k
            folder.mkdir(parents=True)
            for fname, rgb in imgs[k].items():
                (folder / fname).write_bytes(rgb)
        key = keys[0]
        uid = next(iter(tasks[key]))
        (f,) = archive.glob(f"part-*/shards/s0/{uid}.json")
        g = read(f)["key8"]
        (out / "gate.key8").symlink_to(src / "data" / (key + ".key8"))
        write(
            out / "gate.json",
            {"key": key, "uid": uid, "times": g["times"], "raw": g["raw"]},
        )
        write(out / "cases.json", {k: tasks[k] for k in keys})
        n = sum(len(tasks[k]) for k in keys)
        calls = sum(
            len({tuple(v) for v in q["selections"].values()})
            for k in keys
            for q in tasks[k].values()
        )
        write(
            out / "protocol.json",
            {
                "model": str(reader.MODEL_7B),
                "at": reader.now(),
                "questions": n,
                "calls": calls,
            },
        )
        freeze(out, design=design)
        print(out, n, calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    prepare(p.parse_args().out.resolve())
