"""Frozen-mask retrieval experiment on sealed LVBench miniatures."""

import sys, time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini import (
    inputs,
    reader,
    read,
    write,
    Mini,
    HEADER,
    COUNT,
    ROOM,
    SIZE,
    spread,
    DESIGN,
)
from script.report_mid_ties import inference


def select(obj, text):
    order = sorted(range(COUNT), key=obj.ordinal)
    ids = [obj.ordinal(j) for j in order]
    slots = [obj.slot(j)[4:] for j in order]
    ts = np.array([HEADER.unpack_from(x)[0] for x in slots]) / 1000
    x = np.array([np.frombuffer(b, np.int8, offset=ROOM) for b in slots], np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    anchor = np.searchsorted(ids, spread(obj.header[2], 152))
    extra = np.setdiff1d(np.arange(COUNT), anchor)
    score = text @ x.T
    f = anchor[np.argsort(-(text @ x[anchor].T), kind="stable")[:, :16]]
    d = np.argsort(-score, kind="stable")[:, :16]
    np.put_along_axis(score, f[:, :12], -np.inf, axis=1)
    h = np.column_stack([f[:, :12], np.argsort(-score, kind="stable")[:, :4]])
    control = extra[np.arange(29, 232, 58)]
    r = np.column_stack([f[:, :12], np.broadcast_to(control, (len(f), 4))])
    return ts, ts[anchor], {a: ts[v] for a, v in dict(F=f, D=d, H=h, R=r).items()}


def main(root):
    local, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    meta = read(root / "metrics.json")
    assert len(meta) == 83
    jobs = {}
    cpu = 0
    q = Counter()
    for k, v in meta.items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Mini.restore(path.read_bytes())
        assert obj.info[0]
        q.update(v["quality"])
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        t = time.process_time()
        ts, small, by_arm = select(obj, text)
        cpu += time.process_time() - t
        for i, u in enumerate(ids):
            assert u not in jobs
            jobs[u] = (k, ts, small, {a: r[i].tolist() for a, r in by_arm.items()})
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"]
    }
    anchors = {r["uid"]: r for r in read(local / "report.json")["rows"]}
    rows = []
    for uid, bounds in labels.items():
        k, ts, small, times = jobs[uid]
        assert all(len(set(x)) == 16 for x in times.values())
        if bounds is None:
            continue
        ref = anchors[uid]
        assert ref["key"] == k and ref["times"]["F"] == times["F"]
        lo, hi = bounds
        hit = lambda seq: int(any(lo <= t < hi for t in seq))
        assert hit(small) == ref["F_stored"]
        rows.append(
            dict(
                uid=uid,
                key=k,
                duration=hi - lo,
                times=times,
                small=hit(small),
                dense=hit(ts),
                **{a: hit(x) for a, x in times.items()}
            )
        )
    assert len(labels) == 1096 and len(rows) == 1089
    groups = {}
    for name, group in [
        ("all", rows),
        ("short", [r for r in rows if r["duration"] <= 8]),
        ("long", [r for r in rows if r["duration"] > 8]),
    ]:
        tests = {}
        for pair in ["DF", "HF", "HR", "DH", "dense-small"]:
            a, b = pair.split("-") if "-" in pair else pair
            diff = np.array([r[a] - r[b] for r in group])
            tests[pair] = dict(
                **inference([r["key"] for r in group], diff),
                gain=int(sum(diff > 0)),
                loss=int(sum(diff < 0))
            )
        totals = {a: sum(r[a] for r in group) for a in ["dense", "small", *"FDHR"]}
        groups[name] = dict(n=len(group), tests=tests, totals=totals)
        print(name, totals, tests["DF"]["p"])
    passed = all(
        g["p"] < 0.05 and g["ci"][0] > 0
        for g in [groups[name]["tests"]["DF"] for name in ["all", "short"]]
    )
    writer = {
        a: sum(v[a] for v in meta.values())
        for a in ["cpu", "updates", "writes", "n", "jpeg"]
    }
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            bytes=SIZE,
            read_cpu=cpu,
            writer=writer,
            quality=dict(q),
            groups=groups,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
