"""Simulate eviction, materialize surviving slots, then evaluate closed states."""

import sys
from pathlib import Path
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_merge_inputs import admissions, DESIGN, read, reader, write
from script.report_mid_ties import inference
from script_core.packet_key8 import ROOM, SMALL, Key8, HEADER, fit
from script_core.event_merge import retain
from script_core.online_retention import spread

REF = ROOT / "workdirs/online-key8-20261213-r1/gpu/shards/s0"
LABELS = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"


def replay(args):
    root, k, n = args
    d = root / "gpu"
    f = d / "shards/s0" / (k + ".npz")
    with np.load(f) as r:
        idx, ts, x, text, uids = [r[a] for a in ("idx", "ts", "keys", "text", "uids")]
    ref = read(REF / (k + ".json"))
    assert list(uids) == ref["uids"] and x.shape == (len(idx), 768)
    pos = {v: i for i, v in enumerate(idx)}
    arms = {
        "K": [pos[j] for j in spread(n, 192)],
        "E": retain(ts, x, True),
        "T": retain(ts, x, False),
    }
    # Audit materialization is separate from the simulated causal writer.
    need = set().union(*arms.values())
    slots = {}
    with (d / "tapes" / k).open("rb") as stream:
        for j, (i, p) in enumerate(admissions(stream)):
            assert i == idx[j] and ts[j] == HEADER.unpack_from(p)[0]
            if j in need:
                slots[j] = fit(p, ROOM).ljust(ROOM, b"\0") + x[j].tobytes()
    assert j + 1 == len(idx) and set(slots) == need
    results = {}
    for a, indices in arms.items():
        data = n.to_bytes(4, "little") + b"".join(slots[j] for j in indices)
        assert len(data) == 1048516
        bank = Key8.restore(data)
        path = root / "banks" / (k + "." + a)
        path.write_bytes(data)
        t = bank.times()
        z = bank.matrix().astype(np.float32)
        scores = text @ (z / np.linalg.norm(z, axis=1, keepdims=True)).T
        picked = np.argsort(-scores, kind="stable")[:, :16]
        results[a] = dict(
            times=t,
            top=np.sort(picked, axis=1).tolist(),
            sha=reader.sha(path),
            gap=max(np.diff(t)),
        )
        if a == "K":
            assert t == ref["times"]
            old = np.argsort(-np.array(ref["key8"]), kind="stable")[:, :16]
            results["archive"] = dict(times=t, top=np.sort(old, axis=1).tolist())
    return k, dict(uids=uids.tolist(), inputs=reader.sha(f), **results)


def summarize(rows):
    out = {}
    keys = np.array([r["key"] for r in rows])
    for metric in ("16", "192"):
        v = {
            a: np.array([r[a][metric] for r in rows])
            for a in ["K", "E", "T", "archive"]
        }
        stats = dict(n=len(rows), hits={a: int(x.sum()) for a, x in v.items()})
        for a, b in [("E", "T"), ("E", "K"), ("T", "K"), ("K", "archive")]:
            delta = v[a] - v[b]
            stats[a + b] = dict(
                inference(keys, delta),
                gain=int(sum(delta > 0)),
                loss=int(sum(delta < 0)),
            )
        out[metric] = stats
    return out


def main(root):
    d = root / "gpu"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    assert reader.sha(root / "design.json") == DESIGN
    reader.clean.verify(d)
    records = read(d / "protocol.json")["streams"]
    (root / "banks").mkdir(exist_ok=True)
    with Pool(6) as pool:
        banks = dict(pool.imap(replay, [(root, k, m["n"]) for k, m in records.items()]))
    write(root / "routes.json", banks)
    rows = []
    for r in read(LABELS)["rows"]:
        if r["clock"] or not r["interval"]:
            continue
        k, u = r["key"], r["uid"]
        b = banks[k]
        i = b["uids"].index(u)
        lo, hi = r["interval"]
        row = dict(
            key=k,
            uid=u,
            length=hi - lo,
            changed=b["K"]["top"][i] != b["archive"]["top"][i],
        )
        for a in ["K", "E", "T", "archive"]:
            t = b[a]["times"]
            row[a] = {
                "16": int(any(lo <= t[j] < hi for j in b[a]["top"][i])),
                "192": int(any(lo <= v < hi for v in t)),
            }
        rows.append(row)
    assert len(banks) == 83 and len(rows) == len(set(z["uid"] for z in rows)) == 1089
    stats = summarize(rows)
    assert stats["16"]["hits"]["archive"] == 428 and stats["192"]["hits"]["K"] == 724
    passed = all(
        stats["16"][a]["ci"][0] > 0 and stats["16"][a]["p"] < 0.05 for a in ["ET", "EK"]
    )
    report = dict(
        at=reader.now(),
        complete=True,
        passed=passed,
        design=DESIGN,
        labels=reader.sha(LABELS),
        code={
            p.name: reader.sha(p)
            for p in [Path(__file__), ROOT / "script_core/event_merge.py"]
        },
        changed=sum(r["changed"] for r in rows),
        mean_max_gap={
            a: float(np.mean([b[a]["gap"] for b in banks.values()])) for a in "KET"
        },
        stats=stats,
        short=summarize([r for r in rows if r["length"] <= 10]),
        long=summarize([r for r in rows if r["length"] > 10]),
        rows=rows,
    )
    write(root / "report.json", report)
    print(passed, stats)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
