"""Verify dense recent memory reads against the original packets and score QA."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_recent_reserve import grid
from script.read_prefix_delay import (
    build,
    contrast,
    evidence,
    partitions,
    video_interval,
)
from script.run_recent_video import (
    DESIGN,
    HEADER,
    LIMIT,
    RecentKey8,
    freeze,
    read,
    reader,
    tape,
    top16,
    write,
)
from script_core.clock_query import target
from script_core.packet_key8 import ROOM
from script_core.reserved_index import fit

PHASES = ("E30", "L600")
WRITERS = ("W0", "W8", "W32")


def audit(
    root,
    prior,
    *,
    design=DESIGN,
    phases=(("E30", 0), ("L600", 570)),
    n_questions=111,
    n_frames=54198,
    tapes=None,
):
    assert reader.sha(root / "design.json") == design
    tapes = root if tapes is None else tapes
    folders = {w: root / f"gpu-{w}" for w in (8, 32)}
    src = Path(read(folders[8] / "protocol.json")["src"])
    _, original, _, gold, source = build(src)
    probe = Path(read(prior / "part-0/protocol.json")["probe"])
    assert Path(read(probe / "protocol.json")["src"]) == src
    assert read(prior / "answers_check.json")["max_score_diff"] == 0
    sparse = read(src / "cases.json")
    cases = read(folders[8] / "cases.json")
    sources = {}
    for part in sorted(prior.glob("part-*")):
        reader.clean.verify(part)
        for k, qs in read(part / "cases.json").items():
            if k in cases:
                sources[k] = (part, qs)
    banks = {}
    for w, d in folders.items():
        reader.clean.verify(d)
        assert (
            reader.sha(d / "design.json") == design and read(d / "cases.json") == cases
        )
        assert (
            read(d / "control/queue_status.json")["state"] == "complete"
            and read(d / "protocol.json")["reserve"] == w
        )
        banks[w] = {
            "peak": 0,
            "inputs": 0,
            "committed": 0,
            "read_committed": 0,
            "pressure": 0,
        }
    images = {}
    tasks = {}
    saved = {}
    records = {}
    for k, c in cases.items():
        assert c["n"] == sparse[k]["n"]
        assert c["asks"] == {
            u: {"start": n, "stem": sparse[k]["stems"][u]}
            for u, n in sparse[k]["early"].items()
            if target(sparse[k]["stems"][u]) is None
        }
        images[k] = {}
        tasks[k] = {}
        checks = {}
        refs = {}
        snapshots = {}
        for w, d in folders.items():
            p = d / "shards/s0"
            r = read(p / (k + ".json"))
            assert r["hashes"] == {f.name: reader.sha(f) for f in (p / k).iterdir()}
            assert d.joinpath("tapes", k).samefile(tapes / (k + ".tape"))
            for field, val in r["counts"].items():
                banks[w][field] = (
                    max(val, banks[w][field])
                    if field == "peak"
                    else banks[w][field] + val
                )
            refs[w] = r["rows"]
            assert set(c["asks"]) == set(refs[w])
            for name in r["hashes"]:
                n = int(name.split(".")[0])
                x = RecentKey8.restore((p / k / name).read_bytes(), w)
                assert (
                    not x.pending
                    and x.size <= LIMIT
                    and x.n == n
                    and list(x.entries) == grid(n, w)
                )
                for site, v in x.entries.items():
                    assert checks.setdefault(site, v) == v
                snapshots[w, n] = x
        for u, q in c["asks"].items():
            part, prev = sources[k]
            prompt = original[k][u]["prompt"]
            assert prompt == prev[u]["prompt"]
            old = read(part / "shards/s0" / (u + ".json"))
            lo, hi = gold[u]["bounds"]
            sel = {}
            rec = {"uid": u, "key": k, "hits": {}, "stored": {}, "times": {}}
            saved[u] = {}
            for a, delay in phases:
                stop = q["start"] + delay
                if a in PHASES:
                    anchor = old[a + "_solo"]
                    assert anchor["times"] == prev[u]["selections"][a + "_solo"]
                    saved[u][a + "_W0"] = anchor
                    base = read(src / "shards/s0" / (k + ".json"))["cases"][u][a]
                    assert set(anchor["times"]) <= set(base["pool"])
                    rec["times"][a + "_W0"] = anchor["times"]
                    rec["stored"][a + "_W0"] = int(
                        any(lo <= t < hi for t in base["pool"])
                    )
                for w in folders:
                    tag = a + "_W" + str(w)
                    item = refs[w][u][a]
                    x = snapshots[w, stop]
                    pool = [HEADER.unpack_from(v)[0] / 1000 for v in x.entries.values()]
                    assert item["n"] == stop and item["times"] == top16(
                        pool, item["scores"], range(192)
                    )
                    rec["stored"][tag] = int(any(lo <= t < hi for t in pool))
                    rec["times"][tag] = item["times"]
                    sel[tag] = item["times"]
                    for t in item["times"]:
                        v = x.entries[int(t)]
                        stamp, length = HEADER.unpack_from(v)
                        assert round(t * 1000) == stamp
                        images[k][f"{stamp}.jpg"] = v[8 : 8 + length]
            assert rec["stored"]["E30_W32"]
            rec["hits"] = {
                a: int(any(lo <= t < hi for t in seq))
                for a, seq in rec["times"].items()
            }
            records[u] = rec
            tasks[k][u] = {"prompt": prompt, "selections": sel}
        with (tapes / (k + ".tape")).open("rb") as stream:
            for j, packet in enumerate(tape(stream)):
                if j in checks:
                    v = checks.pop(j)
                    stamp, size = HEADER.unpack_from(v)
                    assert stamp // 1000 == j and fit(packet, ROOM) == v[: 8 + size]
        assert not checks
    assert len(records) == n_questions and all(
        v["committed"] == n_frames for v in banks.values()
    )
    tasks = {k: v for k, v in tasks.items() if v}
    parts = partitions({k: {"early": v} for k, v in tasks.items()})
    return parts, tasks, images, saved, records, gold, banks, source


def prepare(root, prior):
    parts, tasks, images, _, records, _, banks, source = audit(root, prior)
    archive = Path(read(source / "protocol.json")["key8"])
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        out.mkdir()
        for k in keys:
            d = out / "data" / k
            d.mkdir(parents=True)
            for name, rgb in images[k].items():
                (d / name).write_bytes(rgb)
        uid = next(iter(tasks[keys[0]]))
        (path,) = archive.glob(f"part-*/shards/s0/{uid}.json")
        g = read(path)["key8"]
        (out / "gate.key8").symlink_to(source / "data" / (keys[0] + ".key8"))
        write(
            out / "gate.json",
            {"uid": uid, "key": keys[0], "times": g["times"], "raw": g["raw"]},
        )
        write(out / "cases.json", {k: tasks[k] for k in keys})
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "model": str(reader.MODEL_7B),
                "questions": sum(len(tasks[k]) for k in keys),
                "prior": str(prior),
            },
        )
        freeze(out, design=DESIGN)
    write(root / "verified.json", {"banks": banks, "records": records})
    print(banks)


def report(root):
    prior = Path(read(root / "part-0/protocol.json")["prior"])
    parts, tasks, images, saved, records, gold, banks, _ = audit(root, prior)
    assert read(root / "verified.json") == {
        "banks": {str(k): v for k, v in banks.items()},
        "records": records,
    }
    calls = 0
    rows = []
    for j, keys in enumerate(parts):
        out = root / f"part-{j}"
        reader.clean.verify(out)
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        calls += read(d / "progress.json")["calls"]
        for k in keys:
            assert images[k] == {
                f.name: f.read_bytes() for f in (out / "data" / k).iterdir()
            }
            for u in tasks[k]:
                rec = records[u]
                ans = {**saved[u], **read(d / (u + ".json"))}
                rec["ok"] = {}
                rec["credit"] = {}
                seen = {}
                for a, times in rec["times"].items():
                    v = ans[a]
                    assert v["times"] == times and v["image_tokens"] == 1344
                    assert seen.setdefault(tuple(times), v["raw"]) == v["raw"]
                    e = evidence(v["raw"], gold[u]["answer"])
                    rec["ok"][a] = e["accuracy"]
                    rec["credit"][a] = e["credit"]
                rows.append(rec)
    metrics = {}
    for phase in PHASES:
        for control in ("W8", "W0"):
            a, b = phase + "_W32", phase + "_" + control
            values = {
                f: contrast(
                    [{"ok": r[f], "key": r["key"]} for r in rows], {a: 1, b: -1}
                )
                for f in ("ok", "hits", "stored")
            }
            values["credit"] = video_interval(
                [r["key"] for r in rows],
                [r["credit"][a] - r["credit"][b] for r in rows],
            )
            metrics[a + "_vs_" + control] = values
    totals = {
        f: {a: sum(r[f][a] for r in rows) for a in rows[0][f]}
        for f in ("ok", "credit", "hits", "stored")
    }
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "calls": calls,
            "banks": banks,
            "totals": totals,
            "metrics": metrics,
            "rows": rows,
        },
    )
    print(totals, calls)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "report"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--prior", type=Path)
    a = p.parse_args()
    if a.cmd == "prepare":
        prepare(a.out.resolve(), a.prior.resolve())
    else:
        report(a.out.resolve())
