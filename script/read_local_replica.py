"""Independent time-only and within-tail readouts using verified replica W32 banks."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_read_timing import measure
from script.read_local_recent import (
    HEADER,
    RecentKey8,
    evidence,
    freeze,
    read,
    reader,
    select,
    write,
)
from script.run_recent_replica import DESIGN as BASE
from script.run_recent_replica import PHASES

DESIGN = "8d6d14eb20d2ae19f60e85b59c23c4d3d529896b38f0901c26a0a9c318f0d8fa"
NEW = ("last", "uniform", "local")


def records(base):
    assert reader.sha(base / "design.json") == BASE
    anchors = read(base / "verified.json")["records"]
    keys = {}
    for chunk, cfg in read(base / "plan.json").items():
        src = base / chunk / "gpu-32"
        reader.clean.verify(src)
        assert read(src / "control/queue_status.json")["state"] == "complete"
        assert (
            read(src / "cases.json") == cfg["cases"]
            and reader.sha(src / "design.json") == BASE
        )
        for k, c in cfg["cases"].items():
            assert k not in keys
            keys[k] = (src / "shards/s0", c)
    seen = set()
    for part in sorted(base.glob("part-*")):
        reader.clean.verify(part)
        assert reader.sha(part / "design.json") == BASE
        tasks, images = {}, {}
        for k, qs in read(part / "cases.json").items():
            tasks[k] = {}
            images[k] = {}
            bank_dir, c = keys[k]
            rec = read(bank_dir / (k + ".json"))
            assert set(c["asks"]) == set(qs) == set(rec["rows"])
            for uid, q in qs.items():
                assert uid not in seen and k == anchors[uid]["key"]
                seen.add(uid)
                arms = {}
                for phase, delay in PHASES:
                    tag = phase + "_W32"
                    item = rec["rows"][uid][phase]
                    n = item["n"]
                    assert n == c["asks"][uid]["start"] + delay
                    f = bank_dir / k / f"{n}.bin"
                    assert reader.sha(f) == rec["hashes"][f.name]
                    bank = RecentKey8.restore(f.read_bytes(), 32)
                    assert bank.n == n and not bank.pending
                    times = [
                        HEADER.unpack_from(v)[0] / 1000 for v in bank.entries.values()
                    ]
                    sel = select(times, item["scores"])
                    assert (
                        sel["global"]
                        == item["times"]
                        == q["selections"][tag]
                        == anchors[uid]["times"][tag]
                    )
                    for name in NEW:
                        arms[phase + "_" + name] = sel[name]
                        for t in sel[name]:
                            v = bank.entries[int(t)]
                            stamp, size = HEADER.unpack_from(v)
                            assert stamp == round(t * 1000) and n - 32 <= t < n
                            raw = v[8 : 8 + size]
                            assert images[k].setdefault(f"{stamp}.jpg", raw) == raw
                tasks[k][uid] = {"prompt": q["prompt"], "selections": arms}
        yield part, tasks, images
    assert len(seen) == 164 and seen == set(anchors)


def prepare(root, base):
    assert reader.sha(root / "design.json") == DESIGN
    for part, tasks, images in records(base):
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


def report(root):
    base = Path(read(root / "part-0/protocol.json")["base"])
    ref = read(base / "report.json")
    assert ref["complete"] and read(base / "answers_check.json")["complete"]
    old = {r["uid"]: r for r in ref["rows"]}
    c = {k: v for z in read(base / "plan.json").values() for k, v in z["cases"].items()}
    rows = []
    calls = 0
    for part, tasks, images in records(base):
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
                saved = read(part / "shards/s0" / (u + ".json"))
                assert set(new) == set(q["selections"]) and len(new) == 9
                n += len({tuple(v["times"]) for v in new.values()})
                seen = {}
                hi = c[k]["asks"][u]["start"] - 30
                lo = hi - old[u]["width"]
                for phase, _ in PHASES:
                    tag = phase + "_W32"
                    r = {
                        "key": k,
                        "uid": u,
                        "answer": old[u]["answer"],
                        "phase": phase,
                        "ok": {},
                        "credit": {},
                        "raw": {},
                        "times": {},
                        "hits": {},
                    }
                    for name in ("global", *NEW):
                        if name == "global":
                            v = saved[tag]
                            times = old[u]["times"][tag]
                        else:
                            v = new[phase + "_" + name]
                            times = q["selections"][phase + "_" + name]
                        assert (
                            v["image_tokens"] == 1344
                            and v["times"] == times == sorted(set(times))
                            and len(times) == 16
                        )
                        assert v["raw"] == seen.setdefault(tuple(times), v["raw"])
                        z = evidence(v["raw"], r["answer"])
                        r["ok"][name] = z["accuracy"]
                        r["credit"][name] = z["credit"]
                        r["raw"][name] = v["raw"]
                        r["times"][name] = times
                        r["hits"][name] = int(any(lo <= t < hi for t in times))
                    assert (
                        r["hits"]["global"] == old[u]["hits"][tag]
                        and r["ok"]["global"] == old[u]["ok"][tag]
                    )
                    assert not r["hits"]["last"]
                    if phase != "E30":
                        assert not r["hits"]["uniform"] and not r["hits"]["local"]
                    rows.append(r)
        assert n == read(d / "progress.json")["calls"]
        calls += n
    assert len(rows) == 492
    data = measure(rows, dict(PHASES))
    write(
        root / "report.json",
        {"at": reader.now(), "complete": True, "calls": calls, "rows": rows, **data},
    )
    print(data["primary"], data["meets_rule"], data["totals"])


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
