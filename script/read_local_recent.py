"""Read frozen prefix banks with time-only controls and a minimum recent quota."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_prefix_delay import (
    contrast,
    evidence,
    freeze,
    inputs,
    read,
    reader,
    video_interval,
    write,
)
from script.run_recent_video import DESIGN as BASE
from script.run_recent_video import HEADER, RecentKey8
from script_core.local_read import select

DESIGN = "85280a132e4a03f2f866af8a2d3cc9f403d31505f036b3656d358998e6556acd"
PHASES = {"E30": 0, "L600": 570}


def records(base):
    assert reader.sha(base / "design.json") == BASE
    src = base / "gpu-32"
    reader.clean.verify(src)
    assert read(src / "control/queue_status.json")["state"] == "complete"
    p = read(Path(read(src / "protocol.json")["src"]) / "protocol.json")
    _, gold, _ = inputs(Path(p["base"]), Path(p["source"]))
    cases = read(src / "cases.json")
    d = src / "shards/s0"
    reference = read(base / "report.json")
    assert (
        reference["complete"]
        and read(base / "answers_check.json")["calls"] == reference["calls"]
    )
    anchors = {r["uid"]: r for r in reference["rows"]}
    seen = set()
    for part in sorted(base.glob("part-*")):
        reader.clean.verify(part)
        assert read(part / "control/queue_status.json")["state"] == "complete"
        tasks, images, rows = {}, {}, {}
        for k, qs in read(part / "cases.json").items():
            tasks[k] = {}
            images[k] = {}
            rec = read(d / (k + ".json"))
            assert set(qs) == set(cases[k]["asks"]) == set(rec["rows"])
            for uid, q in qs.items():
                assert uid not in seen
                seen.add(uid)
                lo, hi = gold[uid]["bounds"]
                assert gold[uid]["video"] == k
                saved = read(part / "shards/s0" / (uid + ".json"))
                arms = {}
                for phase, lag in PHASES.items():
                    tag = phase + "_W32"
                    z = rec["rows"][uid][phase]
                    n = z["n"]
                    assert n == cases[k]["asks"][uid]["start"] + lag == hi + 30 + lag
                    f = d / k / f"{n}.bin"
                    assert reader.sha(f) == rec["hashes"][f.name]
                    bank = RecentKey8.restore(f.read_bytes(), 32)
                    assert not bank.pending and bank.n == n
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in bank.entries.values()
                    ]
                    sel = select(times, z["scores"])
                    assert (
                        sel["global"]
                        == z["times"]
                        == q["selections"][tag]
                        == saved[tag]["times"]
                        == anchors[uid]["times"][tag]
                    )
                    assert (
                        evidence(saved[tag]["raw"], gold[uid]["answer"])["accuracy"]
                        == anchors[uid]["ok"][tag]
                    )
                    r = {
                        "key": k,
                        "uid": uid,
                        "phase": phase,
                        "times": sel,
                        "hits": {},
                        "recent": {},
                        "reference": saved[tag],
                        "answer": gold[uid]["answer"],
                    }
                    for name, seq in sel.items():
                        assert len(seq) == len(set(seq)) == 16
                        r["hits"][name] = int(any(lo <= t < hi for t in seq))
                        r["recent"][name] = sum(t >= n - 32 for t in seq)
                        if name == "global":
                            continue
                        arms[phase + "_" + name] = seq
                        for t in seq:
                            v = bank.entries[int(t)]
                            stamp, size = HEADER.unpack_from(v)
                            assert stamp == round(1000 * t)
                            raw = v[8 : 8 + size]
                            assert images[k].setdefault(f"{stamp}.jpg", raw) == raw
                    assert not r["hits"]["last"] and r["recent"]["floor8"] >= 8
                    rows[uid, phase] = r
                tasks[k][uid] = {"prompt": q["prompt"], "selections": arms}
        yield part, tasks, images, rows
    assert seen == set(anchors) and len(seen) == 111


def prepare(root, base):
    assert reader.sha(root / "design.json") == DESIGN
    for part, tasks, images, _ in records(base):
        out = root / part.name
        out.mkdir()
        shutil.copyfile(part / "gate.json", out / "gate.json")
        (out / "gate.key8").symlink_to((part / "gate.key8").resolve())
        for k, files in images.items():
            d = out / "data" / k
            d.mkdir(parents=True)
            for name, raw in files.items():
                (d / name).write_bytes(raw)
        write(out / "cases.json", tasks)
        p = read(part / "protocol.json")
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": p["model"],
                "questions": sum(map(len, tasks.values())),
                "base": str(base),
            },
        )
        freeze(out, design=DESIGN)


def stats(rows):
    keys = rows[0]["times"]
    summary = {
        f: {k: sum(r[f][k] for r in rows) for k in keys}
        for f in ("hits", "ok", "recent", "credit")
    }
    pairs = {}
    for a, b in [
        ("floor8", "global"),
        ("local", "uniform"),
        ("last", "global"),
        ("uniform", "global"),
        ("local", "global"),
    ]:
        pairs[a + "_vs_" + b] = {
            "ok": contrast(rows, {a: 1, b: -1}),
            "credit": video_interval(
                [r["key"] for r in rows],
                [r["credit"][a] - r["credit"][b] for r in rows],
            ),
            "same": sum(r["times"][a] == r["times"][b] for r in rows),
        }
    return {"n": len(rows), "totals": summary, "pairs": pairs}


def report(root):
    base = Path(read(root / "part-0/protocol.json")["base"])
    allrows = []
    calls = 0
    for part, tasks, images, rows in records(base):
        out = root / part.name
        reader.clean.verify(out)
        assert (
            reader.sha(out / "design.json") == DESIGN
            and read(out / "control/queue_status.json")["state"] == "complete"
        )
        assert read(out / "cases.json") == tasks
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        n = 0
        for k, qs in tasks.items():
            assert images[k] == {
                f.name: f.read_bytes() for f in (out / "data" / k).iterdir()
            }
            for u, q in qs.items():
                new = read(d / (u + ".json"))
                assert set(new) == set(q["selections"])
                n += len({tuple(v["times"]) for v in new.values()})
                seen = {}
                for phase in PHASES:
                    r = rows[u, phase]
                    r.update(ok={}, credit={})
                    for name, seq in r["times"].items():
                        z = (
                            r["reference"]
                            if name == "global"
                            else new[phase + "_" + name]
                        )
                        assert z["image_tokens"] == 1344 and z["times"] == seq
                        assert z["raw"] == seen.setdefault(tuple(seq), z["raw"])
                        e = evidence(z["raw"], r["answer"])
                        r["ok"][name] = e["accuracy"]
                        r["credit"][name] = e["credit"]
                    allrows.append(r)
        assert n == read(d / "progress.json")["calls"]
        calls += n
    assert len(allrows) == 222
    results = {
        phase: stats([r for r in allrows if r["phase"] == phase]) for phase in PHASES
    }
    results["mixture"] = stats(allrows)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "calls": calls,
            "results": results,
            "rows": allrows,
        },
    )
    for phase, s in results.items():
        print(phase, s["totals"], s["pairs"]["floor8_vs_global"]["ok"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--base", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.base.resolve())
    else:
        report(a.out.resolve())
