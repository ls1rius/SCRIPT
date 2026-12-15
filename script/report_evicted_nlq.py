"""Frozen LVBench eviction-history rule on 3 Hz Ego4D NLQ overlap."""

from pathlib import Path
import sys
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.cache_evicted_nlq import DESIGN, inputs, read, write, reader
from script.run_evicted_keys import restore
from script.check_evicted_controls import extend, rank, inference
from script_core.evicted_stream import HistoryWriter
from script_core.stream_merge import slot, admit, HEADER
from script_core.live_index import tape
from script_core.online_retention import spread


def replay(task):
    root, k = task
    d = root / "gpu"
    f = d / "shards/s0" / (k + ".npz")
    with np.load(f) as z:
        ts, keys, idx = z["ts"], z["keys"], z["idx"]
    assert len(idx) == 390 and np.array_equal(ts, idx * 1000)
    state = HistoryWriter()
    drops = j = 0
    with (d / "tapes" / k).open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert p and i * 1000 == HEADER.unpack_from(p)[0]
            packet = None
            if admit(i):
                assert idx[j] == i
                packet = slot(p, keys[j])
                j += 1
            drops += state.push(packet)
            assert len(state.storage) == 1048516 and state.n == i + 1
            if state.n in (192, 193, 300, 540):
                state = HistoryWriter.restore(bytes(state.storage))
    assert state.n == 540 and j == 390
    output = root / "states" / k
    output.write_bytes(state.storage)
    bank, t, h = restore(output.read_bytes())
    assert bank.times() == spread(540, 192)
    assert np.array_equal(bank.matrix(), keys[np.searchsorted(idx, bank.times())])
    assert (
        len(t) == 198 - drops and not set(t) & set(bank.times()) and set(t) <= set(idx)
    )
    assert np.array_equal(keys[np.searchsorted(idx, t)] >= 0, h > 0)
    return k, dict(state=reader.sha(output), cache=reader.sha(f), drops=drops)


def routes(bank, t, h, text):
    live = np.array(bank.times())
    x = bank.matrix().astype(np.float32)
    top = rank(text @ (x / np.linalg.norm(x, axis=1, keepdims=True)).T)
    ext = rank(text @ h.T)
    assert len(t) >= 4
    for order, prev in zip(top, ext, strict=True):
        base = order[:12].tolist()
        targets = t[prev[:4]]
        v = dict(
            K=sorted(live[order[:16]].tolist()),
            M=sorted(live[base].tolist() + targets.tolist()),
        )
        for name, times in [
            ("A", live[order[:4]]),
            ("N", targets),
            ("S", np.roll(t, len(t) // 2)[prev[:4]]),
        ]:
            chosen = extend(live, base, times)
            v[name] = sorted(live[chosen].tolist())
            assert set(v[name]) <= set(live)
        assert all(len(set(q)) == 16 for q in v.values())
        yield v


def stats(rows):
    keys = np.array([r["video"] for r in rows])
    totals = {
        k: sum(r[k] for r in rows) for k in ["K", "M", "N", "A", "S", "live", "both"]
    }
    tests = {}
    for a in "KSA":
        x = np.array([r["N"] - r[a] for r in rows])
        tests[a] = dict(inference(keys, x), gain=int(sum(x > 0)), loss=int(sum(x < 0)))
    return dict(n=len(rows), sources=len(set(keys)), totals=totals, tests=tests)


def report(root):
    d = root / "gpu"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    _, cases, items, _ = inputs(root)
    out = d / "shards/s0"
    assert read(out / "progress.json")["calls"] == 39390
    (root / "states").mkdir(exist_ok=True)
    with Pool(6) as pool:
        metrics = dict(pool.imap(replay, [(root, k) for k in cases]))
    selected = {}
    coverage = {}
    for k, c in cases.items():
        bank, t, h = restore((root / "states" / k).read_bytes())
        coverage[k] = (bank.times(), list(t))
        with np.load(out / (k + ".npz")) as z:
            uids = z["uids"].tolist()
            assert set(uids) == set(c["asks"])
            for u, v in zip(uids, routes(bank, t, h, z["text"]), strict=True):
                assert u not in selected
                selected[u] = v
    assert len(selected) == 444
    write(root / "routes.json", selected)
    rows = []
    for item in items:
        k, u, lo, hi = [item[a] for a in ["clip", "id", "lo", "hi"]]

        def hit(times):
            return int(any(lo <= a / 3 < hi for a in times))

        live, past = coverage[k]
        hits = {a: hit(t) for a, t in selected[u].items()}
        rows.append(
            dict(
                uid=u,
                clip=k,
                video=item["video"],
                length=hi - lo,
                live=hit(live),
                both=hit(live + past),
                **hits
            )
        )
    s = stats(rows)
    assert s["sources"] == 60
    passed = all(s["tests"][a]["ci"][0] > 0 and s["tests"][a]["p"] < 0.05 for a in "KS")
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            passed=passed,
            design=DESIGN,
            metrics=metrics,
            stats=s,
            short=stats([r for r in rows if r["length"] <= 10]),
            long=stats([r for r in rows if r["length"] > 10]),
            rows=rows,
        ),
    )
    print(passed, s)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
