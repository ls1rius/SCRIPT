"""Recompute representatives independently; evaluate exact image coverage and retrieval."""

from pathlib import Path
import sys, time, io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_local import (
    sources,
    ARMS,
    COUNT,
    HEADER,
    ROOM,
    Journal,
    Local,
    SIZE,
    reader,
    read,
    write,
    DESIGN,
)
from script.report_mid_ties import inference
from script_core.online_retention import spread


def recompute(k, dense, journal):
    with np.load(dense / "gpu/shards/s0" / (k + ".npz")) as z:
        keys, ts = z["keys"], z["ts"]
    obs = Journal.restore((journal / "states" / k).read_bytes()).records()
    bits = (keys >= 0).astype(np.int16)
    raw = obs["raw"]
    state = obs["state"]
    old = np.vstack([np.zeros((1, 5), int), state[:-1]])
    previous = np.vstack([np.zeros((1, 5), int), raw[:-1]])
    new = ((state != 0) & (state != old)).sum(axis=1)
    supported = ((state != 0) & (state == raw) & (raw == previous)).sum(axis=1)
    idx = {a: [] for a in ARMS}
    for b in spread((len(ts) + 7) // 8, COUNT):
        i = b * 8
        x = bits[i : i + 8]
        m = len(x)
        ones = x.sum(axis=0)
        dist = np.where(x, m - ones, ones).sum(axis=1)
        jumps = np.count_nonzero(np.diff(x, axis=0), axis=1)
        change = np.flatnonzero(np.diff(raw[i : i + m, 3]))
        pos = dict(
            F=0,
            C=(m - 1) // 2,
            M=int(dist.argmin()),
            P=int(jumps.argmax()) if m > 1 else 0,
            D=int(jumps.argmax()) + 1 if m > 1 else 0,
            A=int(change[0]) + 1 if len(change) else 0,
            S=int((6 * new[i : i + m] + supported[i : i + m]).argmax()),
        )
        for a in ARMS:
            idx[a].append(i + pos[a])
    return ts, keys, idx


def run(root):
    dense, journal = sources(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    anchor = {r["uid"]: r for r in read(dense / "report.json")["rows"]}
    meta = read(root / "metrics.json")
    assert len(meta) == 83
    rows = []
    cpu = 0.0
    checked = 0
    positions = {a: np.zeros(8, int) for a in ARMS}
    gaps = {a: [] for a in ARMS}
    for k, v in meta.items():
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            text, ids = z["text"], z["uids"].tolist()
        ts, keys, idx = recompute(k, dense, journal)
        pick = {}
        for a in ARMS:
            p = root / "states" / (k + "." + a)
            assert reader.sha(p) == v["sha"][a]
            m = Local.restore(p.read_bytes())
            assert m.images.header == (
                a.encode(),
                True,
                v["n"],
                v["groups"],
                v["writes"],
            )
            t0 = time.process_time()
            slots = sorted((m.images.info(j)[0], j) for j in range(COUNT))
            stamps = (
                np.array([HEADER.unpack_from(m.images.payload(j))[0] for i, j in slots])
                / 1000
            )
            x = np.stack(
                [
                    np.frombuffer(m.images.payload(j), dtype=np.int8, offset=ROOM)
                    for i, j in slots
                ]
            ).astype(np.float32)
            ranking = np.argsort(
                -(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T),
                kind="stable",
            )[:, :16]
            cpu += time.process_time() - t0
            assert [i for i, j in slots] == idx[a]
            assert np.array_equal(keys[idx[a]], x) and np.array_equal(
                ts[idx[a]] / 1000, stamps
            )
            for i, j in slots:
                payload = m.images.payload(j)
                _, length = HEADER.unpack_from(payload)
                with Image.open(io.BytesIO(payload[8 : 8 + length])) as im:
                    im.load()
                    assert im.size == (336, 196)
                checked += 1
            positions[a] += np.bincount(np.array(idx[a]) % 8, minlength=8)
            gaps[a].append(
                float(np.diff(np.r_[ts[0] / 1000, stamps, ts[-1] / 1000]).max())
            )
            pick[a] = (stamps, ranking)
        for z, uid in enumerate(ids):
            if uid not in anchor:
                continue
            assert anchor[uid]["key"] == k
            r = dict(uid=uid, key=k, times={})
            lo, hi = labels[uid]
            hit = lambda times: int(any(lo <= x < hi for x in times))
            for a, (stored, ranking) in pick.items():
                r[a + "_stored"] = hit(stored)
                r["times"][a] = stored[ranking[z]].tolist()
                r[a] = hit(r["times"][a])
            assert (r["F"], r["F_stored"]) == (
                anchor[uid]["U"],
                anchor[uid]["U_stored"],
            )
            rows.append(r)
    assert len(rows) == len(
        {r["uid"] for r in rows}
    ) == 1089 and checked == 83 * COUNT * len(ARMS)
    totals = {
        a: sum(r[a] for r in rows) for a in rows[0] if a not in ("uid", "key", "times")
    }
    tests = {}
    for a, b in [("M", "C")] + [(a, "F") for a in ARMS if a != "F"]:
        for suffix in ("", "_stored"):
            delta = np.array([r[a + suffix] - r[b + suffix] for r in rows])
            tests[a + b + suffix] = dict(
                inference([r["key"] for r in rows], delta),
                gain=int(sum(delta > 0)),
                loss=int(sum(delta < 0)),
            )
    passed = all(tests[a]["p"] < 0.05 and tests[a]["ci"][0] > 0 for a in ("MF", "MC"))
    info = {
        x: sum(v[x] for v in meta.values())
        for x in ("n", "groups", "writes", "cpu", "updates_cpu")
    }
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            complete=True,
            passed=passed,
            totals=totals,
            tests=tests,
            bytes=SIZE,
            checked=checked,
            read_cpu=cpu,
            writer=info,
            positions={a: v.tolist() for a, v in positions.items()},
            gaps={a: float(np.median(v)) for a, v in gaps.items()},
            rows=rows,
        ),
    )
    print(passed, totals, tests["MF"], tests["MC"])


if __name__ == "__main__":
    run(Path(sys.argv[1]).resolve())
