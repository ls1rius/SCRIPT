"""Query a closed LV journal: no tape, external visual features, or expired image."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_journal import paths, reader, read, write, DESIGN, Journal
from script_core.lv_journal import CUTS, COUNT, ROOM, HEADER, unit, SIZE
from script.check_evicted_controls import extend, inference


def moments(ms, scores):
    x = scores.copy()
    ids = []
    for _ in range(4):
        j = int(np.argmax(x))
        if not np.isfinite(x[j]):
            raise ValueError("not enough separated observations")
        ids.append(j)
        x[np.abs(ms - ms[j]) < 15000] = -np.inf
    return ids


def queries(state, text):
    assert state.images.header[1]
    seq = sorted((state.images.info(j)[0], j) for j in range(COUNT))
    t = (
        np.array([HEADER.unpack_from(state.images.payload(j))[0] for _, j in seq])
        / 1000
    )
    m = np.stack(
        [np.frombuffer(state.images.payload(j), np.int8, offset=ROOM) for _, j in seq]
    )
    assert np.all(np.diff(t) > 0)
    base = np.argsort(-(text @ unit(m).T), kind="stable")
    data = state.records()
    ms = data["ms"].astype(np.int64)
    sim = text.astype(float) @ state.matrix().astype(float).T
    scores = {a: np.zeros((len(text), len(ms))) for a in ("state", "raw")}
    for j, (a, b) in enumerate(zip(CUTS, CUTS[1:])):
        centered = sim[:, a:b] - sim[:, a + 1 : b].mean(axis=1, keepdims=True)
        centered[:, 0] = 0
        for field in scores:
            scores[field] += centered[:, data[field][:, j]]
    rows = []
    for i, order in enumerate(base):
        s = moments(ms, scores["state"][i])
        r = moments(ms, scores["raw"][i])
        targets = dict(S=s, R=r, X=[(x + len(ms) // 2) % len(ms) for x in s])
        selected = dict(U=sorted(t[order[:16]].tolist()))
        for a, idx in targets.items():
            ids = extend(t, order[:12], ms[idx] / 1000)
            assert len(set(ids)) == 16 and ids[:12] == order[:12].tolist()
            selected[a] = sorted(t[ids].tolist())
        rows.append(
            dict(
                selected=selected,
                targets={a: (ms[v] / 1000).tolist() for a, v in targets.items()},
            )
        )
    return rows, t


def report(root):
    src = paths(root)
    meta = read(root / "metrics.json")
    assert len(meta) == 83
    cfg = read(src / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    ref = {r["uid"]: r for r in read(ROOT / cfg["history"] / "nearest.json")["rows"]}
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    rows = []
    elapsed = 0.0
    for k, v in meta.items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        state = Journal.restore(path.read_bytes())
        qfile = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(qfile) == routes[k]["inputs"]
        with np.load(qfile) as z:
            text, uids = z["text"], z["uids"].tolist()
        t = time.process_time()
        choices, stored = queries(state, text)
        elapsed += time.process_time() - t
        for uid, choice in zip(uids, choices, strict=True):
            if uid not in ref:
                continue
            assert ref[uid]["key"] == k
            lo, hi = labels[uid]
            hit = lambda seq: int(any(lo <= v < hi for v in seq))
            values = {a: hit(seq) for a, seq in choice["selected"].items()}
            values.update(
                {a + "_time": hit(seq) for a, seq in choice["targets"].items()}
            )
            rows.append(dict(uid=uid, key=k, stored=hit(stored), **values, **choice))
    assert len(rows) == len(ref) == len({r["uid"] for r in rows}) == 1089
    stats = {
        a: sum(r[a] for r in rows)
        for a in ("S", "R", "X", "U", "stored", "S_time", "R_time", "X_time")
    }
    tests = {}
    for a, b in [
        ("S", "R"),
        ("S", "X"),
        ("S", "U"),
        ("S_time", "R_time"),
        ("S_time", "X_time"),
    ]:
        diff = np.array([r[a] - r[b] for r in rows])
        tests[a + "-" + b] = dict(
            inference([r["key"] for r in rows], diff),
            gain=int(sum(diff > 0)),
            loss=int(sum(diff < 0)),
        )
    passed = all(tests[k]["p"] < 0.05 and tests[k]["ci"][0] > 0 for k in ("S-R", "S-X"))
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            design=DESIGN,
            passed=passed,
            bytes=SIZE,
            query_cpu=elapsed,
            stats=stats,
            tests=tests,
            rows=rows,
        ),
    )
    print(stats, tests, flush=True)


if __name__ == "__main__":
    report(Path(sys.argv[1]).resolve())
