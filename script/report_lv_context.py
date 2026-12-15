"""Compare image and context scores using sealed state only."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_context import (
    inputs,
    Context,
    read,
    write,
    reader,
    DESIGN,
    TOTAL,
    ROOM,
    COUNT,
    HEADER,
)
from script.report_mid_ties import inference


def ranks(obj, text):
    order = sorted(range(COUNT), key=lambda j: obj.images.info(j)[0])
    pics = [obj.images.payload(j) for j in order]
    stamps = np.array([HEADER.unpack_from(p)[0] for p in pics]) / 1000
    x = np.stack([np.frombuffer(p, np.int8, offset=ROOM) for p in pics]).astype(
        np.float32
    )
    c = (
        np.unpackbits(
            np.frombuffer(obj.images.tags, np.uint8).reshape(COUNT, 96)[order], axis=1
        ).astype(np.float32)
        * 2
        - 1
    )

    def cosine(v):
        return text @ (v / np.linalg.norm(v, axis=1, keepdims=True)).T

    pic = cosine(x)
    ctx = cosine(c)
    self_score = cosine(np.where(x >= 0, np.float32(1), np.float32(-1)))
    first = np.argsort(-pic, kind="stable")[:, :12]
    out = {}
    for a, score in dict(
        H=pic + ctx,
        Q=pic + self_score,
        X=pic + np.roll(ctx, COUNT // 2, axis=1),
        T=ctx,
        F=pic,
    ).items():
        z = score.copy()
        np.put_along_axis(z, first, -np.inf, axis=1)
        last = np.argsort(-z, kind="stable")[:, :4]
        out[a] = stamps[np.column_stack([first, last])]
    return out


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
    for k, v in meta.items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Context.restore(path.read_bytes())
        assert obj.images.header[1]
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        t = time.process_time()
        ranks_by_arm = ranks(obj, text)
        cpu += time.process_time() - t
        for i, u in enumerate(ids):
            assert u not in jobs
            jobs[u] = (k, {a: r[i].tolist() for a, r in ranks_by_arm.items()})
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"]
    }
    anchors = {r["uid"]: r for r in read(local / "report.json")["rows"]}
    rows = []
    for uid in labels:
        k, times = jobs[uid]
        assert all(
            len(set(x)) == 16 and x[:12] == times["F"][:12] for x in times.values()
        )
        if labels[uid] is None:
            continue
        ref = anchors[uid]
        assert ref["key"] == k and ref["times"]["F"] == times["F"]
        lo, hi = labels[uid]
        hit = lambda seq: int(any(lo <= t < hi for t in seq))
        rows.append(
            dict(
                uid=uid,
                key=k,
                times=times,
                base=hit(times["F"][:12]),
                **{a: hit(x) for a, x in times.items()}
            )
        )
    assert len(labels) == 1096 and len(rows) == 1089
    tests = {}
    for a in "FQXT":
        diff = np.array([r["H"] - r[a] for r in rows])
        tests[a] = dict(
            **inference([r["key"] for r in rows], diff),
            gain=int(sum(diff > 0)),
            loss=int(sum(diff < 0))
        )
    totals = {a: sum(r[a] for r in rows) for a in ["base", *"HFQXT"]}
    passed = all(tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in "FQX")
    writer = {
        a: sum(v[a] for v in meta.values()) for a in ["cpu", "updates", "writes", "n"]
    }
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            bytes=TOTAL,
            read_cpu=cpu,
            writer=writer,
            tests=tests,
            totals=totals,
            rows=rows,
        ),
    )
    print(passed, totals)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
