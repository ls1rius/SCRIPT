"""Matched option dispersion and its displaced control for questions without clocks."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_probes import snapshot
from script.cache_prefix_probes import DESIGN as PROBE
from script.cache_prefix_probes import prepare as replay
from script.read_prefix_delay import (
    build,
    contrast,
    evidence,
    freeze,
    partitions,
    read,
    reader,
    video_interval,
    write,
)
from script_core.capacity_curve import top16
from script_core.clock_query import target
from script_core.delay_protocol import PILOT, REPLICA, profile
from script_core.prefix_probe import rank, z

DESIGN = "37ab7a965455bfe8392e085c2cc6c4eae546b9d22b79836665fa41b3b930553b"
PHASES = ("E30", "L600")
METHODS = ("solo", "spread", "offset")


def select(times, sim):
    refs = rank(times, sim)
    x = np.asarray(sim, np.float64)
    diff = z(z(x[1:5]).std(0))
    base = z(x[0])
    assert top16(times, base + diff, range(192)) == refs["spread"]
    return {
        "solo": refs["solo"],
        "spread": refs["spread"],
        "offset": top16(times, base + np.roll(diff, 96), range(192)),
    }


def inputs(probe):
    reader.clean.verify(probe)
    src = Path(read(probe / "protocol.json")["src"])
    spec = profile(src)
    assert reader.sha(probe / "design.json") == (PROBE if spec == PILOT else DESIGN)
    record = read(probe / "audit.json")
    assert record["complete"] and record["checked"] == spec.eligible * 48
    _, original, _, gold, source = build(src)
    q = read(src / "cases.json")
    tasks = {}
    images = {}
    for k, case in q.items():
        folder = probe / "shards/s0"
        rec = read(folder / (k + ".json"))
        assert rec["hashes"] == {f.name: reader.sha(f) for f in (folder / k).iterdir()}
        for u, n in case["early"].items():
            if target(case["stems"][u]) is not None:
                continue
            sel = {}
            for a, stop in zip(PHASES, (n, n + 570)):
                frames = snapshot(folder / k / f"{stop}.bin", stop)
                sim = np.load(folder / k / f"{u}-{a}.npy", allow_pickle=False)
                choices = select(list(frames), sim)
                for m, times in choices.items():
                    if m != "offset":
                        assert times == rec["rows"][u][a]["chosen"][m]
                    sel[a + "_" + m] = times
                    for t in times:
                        name = str(round(t * 1000)) + ".jpg"
                        assert (
                            images.setdefault(k, {}).setdefault(name, frames[t])
                            == frames[t]
                        )
            tasks.setdefault(k, {})[u] = {
                "prompt": original[k][u]["prompt"],
                "selections": sel,
            }
    assert (
        sum(map(len, tasks.values())) == record["stats"]["without_clock"]["L600"]["n"]
    )
    parts = partitions({k: {"early": v} for k, v in tasks.items()})
    archive = Path(read(source / "protocol.json")["key8"])
    gates = {}
    for j, keys in enumerate(parts):
        key = keys[0]
        uid = next(iter(tasks[key]))
        paths = list(archive.glob(f"part-*/shards/s0/{uid}.json"))
        assert len(paths) == 1
        gate = read(paths[0])["key8"]
        gates[j] = {"key": key, "uid": uid, "raw": gate["raw"], "times": gate["times"]}
    return parts, tasks, images, gates, source, gold, spec


def prepare(root, probe):
    assert reader.sha(root / "design.json") == DESIGN
    parts, tasks, images, gates, source, _, spec = inputs(probe)
    if spec == REPLICA:
        assert probe == root / "gpu"
        pilot = read(Path(read(root / "pilot.json")["path"]) / "cases.json")
        assert len(pilot) == PILOT.videos and not set(pilot) & set(
            read(probe / "cases.json")
        )
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        for k in keys:
            d = out / "data" / k
            d.mkdir(parents=True)
            for name, rgb in images[k].items():
                (d / name).write_bytes(rgb)
        (out / "gate.key8").symlink_to(source / "data" / (keys[0] + ".key8"))
        write(out / "gate.json", gates[j])
        write(out / "cases.json", {k: tasks[k] for k in keys})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": sum(len(tasks[k]) for k in keys),
                "probe": str(probe),
            },
        )
        freeze(out, design=DESIGN)
    print("ready", len(tasks), sum(map(len, tasks.values())))


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    probe = Path(read(root / "part-0/protocol.json")["probe"])
    parts, tasks, images, gates, _, gold, spec = inputs(probe)
    rows = []
    calls = 0
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        reader.clean.verify(out)
        folder = out / "shards/s0"
        assert (
            reader.sha(out / "design.json") == DESIGN
            and read(out / "gate.json") == gates[j]
        )
        assert read(folder / "gate.json")["delta"] <= 0.05
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        assert read(folder / "progress.json")["completed"] == sum(
            len(tasks[k]) for k in keys
        )
        total = 0
        for k in keys:
            assert images[k] == {
                p.name: p.read_bytes() for p in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                scores = read(folder / (u + ".json"))
                lo, hi = gold[u]["bounds"]
                r = {
                    "key": k,
                    "uid": u,
                    "ok": {},
                    "hits": {},
                    "credit": {},
                    "selected": q["selections"],
                }
                seen = {}
                for a, times in r["selected"].items():
                    s = scores[a]
                    assert s["times"] == times and s["image_tokens"] == 1344
                    assert seen.setdefault(tuple(times), s) == s
                    e = evidence(s["raw"], gold[u]["answer"])
                    r["ok"][a] = e["accuracy"]
                    r["credit"][a] = e["credit"]
                    r["hits"][a] = int(any(lo <= t < hi for t in times))
                rows.append(r)
                total += len(seen)
        assert total == read(folder / "progress.json")["calls"]
        calls += total
    totals = {
        f: {a: sum(r[f][a] for r in rows) for a in rows[0][f]}
        for f in ("hits", "ok", "credit")
    }
    results = {}
    for a in PHASES:
        for m in ("solo", "offset"):
            hi, lo = a + "_spread", a + "_" + m
            primary = spec == REPLICA and a == "L600" and m == "solo"
            item = {
                f: contrast(
                    [{"key": r["key"], "ok": r[f]} for r in rows],
                    {hi: 1, lo: -1},
                    primary,
                )
                for f in ("hits", "ok")
            }
            item["primary"] = primary
            item["ties"] = video_interval(
                [r["key"] for r in rows],
                [r["credit"][hi] - r["credit"][lo] for r in rows],
            )
            results[hi + "_vs_" + m] = item
            print(hi, m, [(f, item[f]["pp"], item[f]["ci_pp"]) for f in ("hits", "ok")])
    print(totals, calls)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "n": len(rows),
            "videos": len(tasks),
            "calls": calls,
            "totals": totals,
            "results": results,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["replay", "prepare", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--src", type=Path)
    p.add_argument("--pilot", type=Path)
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "replay":
        write(root / "pilot.json", {"path": str(a.pilot.resolve())})
        replay(root / "gpu", a.src.resolve(), DESIGN, REPLICA)
    elif a.cmd == "prepare":
        prepare(root, a.src.resolve())
    else:
        report(root)
