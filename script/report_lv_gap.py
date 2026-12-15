"""Independent run reconstruction and temporal and retrieval outcomes for sealed stores."""

import sys, io, time
from pathlib import Path
from collections import Counter
from multiprocessing import Pool
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_gap import (
    inputs,
    reader,
    read,
    write,
    AsOf,
    ARMS,
    LIVE,
    SIZE,
    HEADER,
    ROOM,
    DESIGN,
)
from script.report_mid_ties import inference


def simulate(raw, jumps, arm):
    n = len(raw)
    bounds = np.r_[0, np.flatnonzero(np.diff(raw)) + 1, n]
    run = np.repeat(np.arange(len(bounds) - 1), np.diff(bounds))
    live = []
    for lo in range(0, n, 4):
        hi = min(lo + 4, n)
        new = lo
        if arm[0] == "A":
            new = next((k for k in range(lo, hi) if not k or raw[k] != raw[k - 1]), lo)
        if arm[0] == "N":
            new += int(np.argmax(jumps[lo:hi]))
        live.append(new)
        if len(live) <= LIVE:
            continue
        ids = np.array(live)
        gaps = np.diff(np.r_[0, ids // 4])
        codes = run[ids]
        first = np.flatnonzero(np.r_[True, codes[1:-1] != codes[:-2]])
        loss = np.zeros(LIVE, int)
        loss[first] = np.minimum(bounds[codes[first] + 1], ids[first + 1]) - ids[first]
        limit = 2 * (lo // 4) // LIVE
        assert np.max(gaps) <= limit
        loss[gaps[:-1] + gaps[1:] > limit] = n + 1
        assert loss.min() <= n
        penalty = gaps[:-1] * gaps[1:]
        penalty[loss != loss.min()] = np.iinfo(np.int64).max
        live.pop(LIVE - 1 - int(np.argmin(penalty[::-1])))
    return live, bounds


def check(job):
    root, k, meta, f, sha = job
    assert reader.sha(f) == sha
    with np.load(f) as z:
        text, ids = z["text"], z["uids"].tolist()
    data = {}
    read_time = 0
    for a in ARMS:
        path = root / "states" / (k + "." + a)
        assert reader.sha(path) == meta["sha"][a]
        s = AsOf.restore(path.read_bytes())
        assert s.info == (True, meta["writes"])
        if not data:
            events = s.records()
            raw = events["raw"][:, 3]
            assert len(raw) == meta["n"]
            ts = events["ms"].astype(float) / 1000
        sites, bounds = simulate(raw, events["delta"], a)
        assert sites == sorted(s.sites()) and len(sites) == LIVE
        slots = [s.slot(j)[4:] for j in np.argsort(s.sites())]
        for i, p in zip(sites, slots):
            ms, length = HEADER.unpack_from(p)
            assert ms == events["ms"][i]
            with Image.open(io.BytesIO(p[8 : 8 + length])) as im:
                im.load()
                assert im.size == (144, 84)
        clock = time.process_time()
        x = np.stack([np.frombuffer(p, np.int8, offset=ROOM) for p in slots]).astype(
            np.float32
        )
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        rank = np.argsort(-(text @ x.T), kind="stable")[:, :16]
        times = ts[sites]
        top = times[rank]
        read_time += time.process_time() - clock
        # Most recent live timestamp at or before each queried time, constrained to same run.
        last = np.full(len(raw), -1)
        last[sites] = sites
        last = np.maximum.accumulate(last)
        starts = np.repeat(bounds[:-1], np.diff(bounds))
        ok = last >= starts
        ends = bounds[1:] - 1
        live = ok[ends]
        for i in sorted(set([0, len(raw) - 1, *range(3, len(raw), 101)])):
            hit = s.evidence_at(i)
            if ok[i]:
                assert (
                    hit[0] == last[i]
                    and HEADER.unpack_from(hit[1])[0] == events["ms"][last[i]]
                )
            else:
                assert hit is None
        data[a] = dict(
            sites=sites,
            timed=int(ok.sum()),
            held=int(live.sum()),
            last=int(ok[-1]),
            positive_timed=int(ok[raw != 0].sum()),
            positive_held=int(live[raw[ends] != 0].sum()),
            single=int(live[np.diff(bounds) == 1].sum()),
            times=times.tolist(),
            top=top.tolist(),
        )
    return dict(
        key=k,
        ids=ids,
        arms=data,
        n=len(raw),
        versions=len(ends),
        positive_n=int((raw != 0).sum()),
        positive_versions=int((raw[ends] != 0).sum()),
        single_n=int((np.diff(bounds) == 1).sum()),
        read_time=read_time,
    )


def compare(keys, delta):
    t = inference(keys, delta)
    return dict(
        **t, gain=int(np.maximum(delta, 0).sum()), loss=int(np.maximum(-delta, 0).sum())
    )


def run(root):
    mini, dense, journal = inputs(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    meta = read(root / "metrics.json")
    assert len(meta) == 83
    jobs = [
        (root, k, v, base / "gpu/shards/s0" / (k + ".npz"), routes[k]["inputs"])
        for k, v in meta.items()
    ]
    with Pool(5) as pool:
        checks = list(pool.imap(check, jobs))
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"] is not None
    }
    rows = []
    for r in checks:
        for i, u in enumerate(r["ids"]):
            if u not in labels:
                continue
            lo, hi = labels[u]
            hit = lambda seq: int(any(lo <= t < hi for t in seq))
            row = dict(uid=u, key=r["key"], duration=hi - lo, times={})
            for a, v in r["arms"].items():
                row["times"][a] = v["top"][i]
                row[a] = hit(v["top"][i])
                row[a + "_stored"] = hit(v["times"])
            rows.append(row)
        for v in r["arms"].values():
            del v["top"], v["times"]
    assert len(rows) == len(set(r["uid"] for r in rows)) == 1089
    totals = {
        k: sum(r[k] for r in checks)
        for k in [
            "n",
            "versions",
            "positive_n",
            "positive_versions",
            "single_n",
            "read_time",
        ]
    }
    totals.update(
        {
            k: sum(v[k] for v in meta.values())
            for k in ["cpu", "resize", "resumed", "writes"]
        }
    )
    stats = {}
    for a in ARMS:
        d = {
            k: sum(r["arms"][a][k] for r in checks)
            for k in [
                "timed",
                "held",
                "last",
                "positive_timed",
                "positive_held",
                "single",
            ]
        }
        d.update(cpu=sum(v["update"][a] for v in meta.values()))
        for suffix in ("", "_stored"):
            d["hit" + suffix] = sum(r[a + suffix] for r in rows)
            d["short" + suffix] = sum(r[a + suffix] for r in rows if r["duration"] <= 8)
        stats[a] = d
    prior = read(ROOT / read(root / "design.json")["prior"] / "report.json")
    assert prior["bytes"] == SIZE
    old = {v["key"]: v for v in prior["checks"]}
    for r in checks:
        ref = old[r["key"]]
        assert all(r[k] == ref[k] for k in r if k not in ("read_time", "arms"))
        r["arms"].update(ref["arms"])
    questions = {v["uid"]: v for v in prior["rows"]}
    for r in rows:
        ref = questions[r["uid"]]
        assert r["duration"] == ref["duration"] and r["key"] == ref["key"]
        r["times"].update(ref["times"])
        r.update({k: v for k, v in ref.items() if k != "times"})
    stats.update(prior["stats"])
    tests = {}
    for a, b in [("AG", "AT"), ("AG", "AW"), ("FG", "FT"), ("NG", "NT"), ("AG", "FG")]:
        for metric, denom in [
            ("timed", "n"),
            ("held", "versions"),
            ("positive_timed", "positive_n"),
            ("positive_held", "positive_versions"),
        ]:
            # Cluster counts are sufficient for the paired bootstrap and sign flip.
            keys = np.repeat(np.arange(len(checks)), [r[denom] for r in checks])
            diff = np.zeros(len(keys), int)
            idx = np.cumsum([r[denom] for r in checks]) - 1
            assert all(r[denom] > 0 for r in checks)
            diff[idx] = [r["arms"][a][metric] - r["arms"][b][metric] for r in checks]
            tests[a + b + metric] = inference(keys, diff)
        for suffix in ("", "_stored"):
            for name, group in [
                ("hit", rows),
                ("short", [r for r in rows if r["duration"] <= 8]),
            ]:
                tests[a + b + name + suffix] = compare(
                    [r["key"] for r in group],
                    np.array([r[a + suffix] - r[b + suffix] for r in group]),
                )
    win = lambda k: tests[k]["ci"][0] > 0 and tests[k]["p"] < 0.05
    internal = win("AGATtimed")
    storage = win("AGAWhit_stored")
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            bytes=SIZE,
            complete=True,
            internal=internal,
            localization=win("AGAWhit"),
            storage=storage,
            passed=internal and storage and win("AGAWhit"),
            stats=stats,
            totals=totals,
            tests=tests,
            checks=checks,
            rows=rows,
        ),
    )
    print(internal, win("AGAWhit"), totals, stats)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
