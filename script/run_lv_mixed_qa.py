"""Use only 16 images from one sealed mixed store, with exact U reuse."""

import sys, argparse, io
from pathlib import Path
from PIL import Image
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini_qa import (
    reader,
    read,
    write,
    work,
    freeze,
    LEASE,
    packets as prior,
)
from script.run_lv_mixed import inputs as source, Mixed
from script_core.lv_mixed import HEADER, SIZE, COUNT, FULL, LOG, META, BIG, TINY
from script.run_lv_linked_qa import packets as original

ENTRY = "script/run_lv_mixed_qa.py"
DESIGN = "a68a8fe2fc14b293385bc32a6b00887d374b8e305e08ba5595988af30a3745fb"


def packets(path):
    if path.name.startswith("index_"):
        return prior(path)
    assert path.stat().st_size == SIZE
    ms, entries = [], []
    with path.open("rb") as f:
        for i in range(COUNT):
            start = LOG + META.size + min(i, FULL) * BIG + max(i - FULL, 0) * TINY + 4
            f.seek(start)
            t, n = HEADER.unpack(f.read(8))
            assert 0 < n <= (BIG if i < FULL else TINY) - 780
            ms.append(t / 1000)
            entries.append((path, start + 8, n))
    return COUNT, ms, entries


def data(ref):
    path, off, n = ref
    with path.open("rb") as f:
        f.seek(off)
        b = f.read(n)
    assert len(b) == n
    return b


def frame(ref):
    if not isinstance(ref, tuple):
        return ref
    with Image.open(io.BytesIO(data(ref))) as im:
        assert im.size in ((336, 196), (144, 84))
        rgb = im.convert("RGB")
        return (
            rgb
            if rgb.width == 336
            else rgb.resize((336, 196), Image.Resampling.BILINEAR)
        )


def inputs(root):
    cfg = read(root / "design.json")
    loc = ROOT / cfg["source"]
    _, _, _, qa = source(loc)
    prev = qa / "7b"
    assert (
        qa == ROOT / cfg["baseline"]
        and reader.sha(prev / "frozen_hashes.json") == cfg["manifest"]
    )
    reader.clean.verify(prev)
    assert read(prev / "control/queue_status.json")["state"] == "complete"
    for name, key in [("report", "sha"), ("sealed", "seal"), ("audit", "audit")]:
        assert reader.sha(loc / (name + ".json")) == cfg[key]
    assert reader.sha(loc / "assignments.json") == read(loc / "report.json")["sha"]
    assert reader.sha(loc / "metrics.json") == read(loc / "sealed.json")["sha"]
    assigned = read(loc / "assignments.json")
    old = read(prev / "queries.json")
    owners = read(prev / "candidates.json")
    gate = next(iter(old))
    jobs = {gate: old[gate]}
    banks = {gate: prev / "banks" / gate}
    candidates = {}
    for k, r in read(loc / "metrics.json").items():
        oldname = "journal_" + k
        if oldname not in old:
            continue
        name = "mixed_" + k
        path = loc / "states" / k
        assert reader.sha(path) == r["sha"] and Mixed.restore(path.read_bytes()).info[0]
        _, ts, records = packets(path)
        _, ot, orec = original(prev / "banks" / oldname)
        base = dict(zip(ot, orec))
        assert set(ts[:FULL]) == set(ot) and len(set(ts)) == COUNT
        for t, b in zip(ts[:FULL], records[:FULL]):
            assert data(b) == data(base[t])
        for uid, c in old[oldname].items():
            z = assigned[uid]
            assert z["key"] == k
            u = sorted(z["times"]["U"])
            assert u == c["views"][owners[uid]["aliases"]["U"]]
            aliases = {"U": "U"}
            views = {"U": u} if not candidates else {}
            for a in "ACN":
                seq = sorted(z["times"][a])
                assert len(set(seq)) == 16 and set(seq) <= set(ts)
                aliases[a] = (
                    "U"
                    if seq == u
                    else next((b for b, v in views.items() if v == seq), a)
                )
                if aliases[a] == a:
                    views[a] = seq
            if views:
                jobs.setdefault(name, {})[uid] = dict(prompt=c["prompt"], views=views)
                banks[name] = path
            candidates[uid] = dict(key=k, aliases=aliases)
    assert len(candidates) == 1096 and candidates.keys() == assigned.keys()
    return jobs, banks, candidates, read(prev / "reference.json")


def report(root):
    from script.report_lv_coupling import per_question, stat
    from script.report_lv_path import summarize, predict, guard

    d = root / "7b"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert (
        read(d / "shards/s0/progress.json")["completed"]
        == read(d / "protocol.json")["questions"]
    )
    assert read(d / "shards/s0/gate.json")["delta"] <= 0.05
    jobs, banks, candidates, ref = inputs(root)
    assert (
        jobs == read(d / "queries.json")
        and candidates == read(d / "candidates.json")
        and ref == read(d / "reference.json")
    )
    assert all((d / "banks" / k).resolve() == p.resolve() for k, p in banks.items())
    cfg = read(root / "design.json")
    qa = ROOT / cfg["baseline"]
    prev = qa / "7b"
    anchor = guard(prev)
    assert read(d / "protocol.json")["model"] == read(prev / "protocol.json")["model"]
    owners = read(prev / "candidates.json")
    src = ROOT / read(qa / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    rows = {r["uid"]: r for r in read(ROOT / cfg["source"] / "report.json")["rows"]}
    vals = {a: [] for a in "UACN"}
    pred = {a: [] for a in vals}
    keys = []
    repeat = 0
    for uid, c in candidates.items():
        keys.append(c["key"])
        orig = read(prev / "shards/s0" / (uid + ".json"))[owners[uid]["aliases"]["U"]]
        views = jobs.get("mixed_" + c["key"], {}).get(uid, {}).get("views", {})
        raw = read(d / "shards/s0" / (uid + ".json")) if views else {}
        assert {a: v["presentation"] for a, v in raw.items()} == views
        if "U" in raw:
            repeat += 1
            assert raw["U"]["original"] == orig["original"]
        raw["U"] = orig
        assert len({v["tokens"] for v in raw.values()}) == 1
        for a, b in c["aliases"].items():
            vals[a].append(per_question(raw[b], gold[uid], None)[0])
            pred[a].append(predict(raw[b], gold[uid]))
    assert repeat == 1
    y = {a: np.stack(v) for a, v in vals.items()}
    totals = {a: float(v[:, :24].sum() / 24) for a, v in y.items()}
    assert totals["U"] == anchor["totals"]["U"]
    tests = {}
    for a in "ACN":
        t = stat(keys, y[a] - y["U"])
        s = summarize(
            keys,
            np.stack(pred[a]),
            np.stack(pred["U"]),
            np.array([gold[u] for u in candidates]),
        )
        assert np.isclose(s["net"], t["mean_rule"]["net"]) and np.isclose(
            s["p"], t["mean_rule"]["p"]
        )
        by = {}
        for i, u in enumerate(candidates):
            tag = str(rows[u][a]) + str(rows[u]["U"]) if u in rows else "unknown"
            g = by.setdefault(tag, dict(n=0, net=0.0))
            g["n"] += 1
            g["net"] += float((y[a][i, :24] - y["U"][i, :24]).mean())
        tests[a] = dict(t, detail=s, by_hit=by)
    main = tests["A"]["mean_rule"]
    write(
        root / "report.json",
        dict(
            complete=True,
            at=reader.now(),
            design=DESIGN,
            totals=totals,
            tests=tests,
            passed=main["p"] < 0.05 and main["ci"][0] > 0,
        ),
    )
    print(totals)


def prepare(root):
    jobs, banks, candidates, reference = inputs(root)
    d = root / "7b"
    (d / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (d / "banks" / k).symlink_to(p.resolve(strict=True))
    for f, o in [
        ("queries", jobs),
        ("candidates", candidates),
        ("reference", reference),
    ]:
        write(d / (f + ".json"), o)
    write(
        d / "protocol.json",
        {
            "at": reader.now(),
            "size": "7b",
            "lease": LEASE["7b"],
            "questions": sum(map(len, jobs.values())),
            "model": str(reader.MODEL_7B),
        },
    )
    freeze(d, design=DESIGN)
    print("ready", len(candidates), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "report":
        report(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE["7b"]
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=packets,
            decode_frame=frame,
        )
