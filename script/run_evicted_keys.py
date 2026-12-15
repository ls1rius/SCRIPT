"""Store compact historical time codes inside K padding, localization only."""

import json, sys, heapq, struct, hashlib
from pathlib import Path
from collections import deque
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_merge_inputs import admissions
from script_core.nested_memory import rank
from script_core.packet_key8 import ROOM, fit, Key8
from script_core.slot_notes import region
from script.report_mid_ties import inference


def replay(args):
    root, src, k = args
    d = src / "gpu"
    with np.load(d / "shards/s0" / (k + ".npz")) as z:
        idx, x, ts = z["idx"], z["keys"], z["ts"]
    live = []
    history = deque()
    free = 0
    with (d / "tapes" / k).open("rb") as stream:
        for j, (i, p) in enumerate(admissions(stream)):
            assert i == idx[j]
            room = ROOM - len(fit(p, ROOM))
            free += room
            if len(live) == 192:
                _, space, record = heapq.heappop(live)
                free -= space
                history.append(record)
            # Live records are derived on demand from resident slot timestamp and key.
            code = struct.pack("<I", int(ts[j])) + np.packbits(x[j] >= 0).tobytes()
            heapq.heappush(live, (-rank(i), room, code))
            while history and 4 + 100 * len(history) > free:
                history.popleft()
    original = (src / "banks" / (k + ".K")).read_bytes()
    data = bytearray(original)
    parts = [region(data, j) for j in range(192)]
    assert free == sum(s.stop - s.start for s in parts)
    blob = (
        struct.pack("<I", len(history)) + b"".join(history) if free >= 4 else b""
    ).ljust(free, b"\0")
    pos = 0
    for s in parts:
        size = s.stop - s.start
        data[s] = blob[pos : pos + size]
        pos += size
    assert len(data) == 1048516
    (root / "states" / k).write_bytes(data)
    return k, dict(
        count=len(history),
        free=free,
        removed=len(idx) - 192,
        sha=hashlib.sha256(data).hexdigest(),
    )


def restore(data):
    parts = [region(data, j) for j in range(192)]
    blob = b"".join(data[s] for s in parts)
    clean = bytearray(data)
    for s in parts:
        clean[s] = bytes(s.stop - s.start)
    bank = Key8.restore(bytes(clean))
    n = int.from_bytes(blob[:4], "little")
    assert 4 + 100 * n <= len(blob) and not any(blob[4 + 100 * n :])
    a = np.frombuffer(
        blob, dtype=[("ms", "<u4"), ("sign", "u1", 96)], count=n, offset=4
    )
    order = np.argsort(a["ms"])
    times = a["ms"][order] / 1000
    assert len(set(times) | set(bank.times())) == 192 + n
    return bank, times, np.unpackbits(a["sign"][order], axis=1).astype(float) * 2 - 1


def main(root, src):
    read = lambda p: json.loads(p.read_text())
    base = read(src / "routes.json")
    (root / "states").mkdir(exist_ok=True)
    with Pool(6) as pool:
        metrics = dict(pool.imap(replay, [(root, src, k) for k in base]))
    labels = {
        r["uid"]: r["interval"]
        for r in read(
            ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
        )["rows"]
        if not r["clock"] and r["interval"]
    }
    rows = []
    for k, b in base.items():
        bank, t, h = restore((root / "states" / k).read_bytes())
        assert bank.storage == (src / "banks" / (k + ".K")).read_bytes()
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            text = z["text"]
        x = bank.matrix().astype(np.float32)
        top = np.argsort(
            -(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T), kind="stable"
        )[:, :16]
        assert np.sort(top, axis=1).tolist() == b["K"]["top"]
        extra = np.argsort(-(text @ h.T), kind="stable")[:, :4]
        for i, u in enumerate(b["uids"]):
            if u not in labels:
                continue
            lo, hi = labels[u]
            hit = lambda seq: int(any(lo <= v < hi for v in seq))
            orig = np.array(bank.times())[top[i]]
            first = orig[: 16 - len(extra[i])]
            rows.append(
                dict(
                    key=k,
                    uid=u,
                    K=hit(orig),
                    stored=hit(bank.times()),
                    history=hit(t),
                    hybrid=hit(first) or hit(t[extra[i]]),
                    shift=hit(first) or hit(np.roll(t, len(t) // 2)[extra[i]]),
                )
            )
    assert len(rows) == 1089 and sum(r["K"] for r in rows) == 430
    totals = {
        a: sum(r[a] for r in rows)
        for a in ["K", "stored", "history", "hybrid", "shift"]
    }
    tests = {}
    for a in ["K", "shift"]:
        x = np.array([r["hybrid"] - r[a] for r in rows])
        tests[a] = dict(
            inference(np.array([r["key"] for r in rows]), x),
            gain=int(sum(x > 0)),
            loss=int(sum(x < 0)),
        )
    missing = [r for r in rows if not r["stored"]]
    report = dict(
        complete=True,
        passed=all(v["ci"][0] > 0 and v["p"] < 0.05 for v in tests.values()),
        totals=totals,
        tests=tests,
        recovered={
            a: sum(r[a] for r in missing) for a in ["history", "hybrid", "shift"]
        },
        metrics=metrics,
        rows=rows,
    )
    (root / "report.json").write_text(json.dumps(report, indent=2))
    print(totals, tests, report["recovered"])


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
