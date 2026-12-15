"""Freeze label-blind features, then fit supervised probes split by source video."""

import sys, time, resource
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, write, reader, Expanded
from script_core.lv_rankfit import split, features, transform, fit, orders
from script.report_lv_change_pairs import test


def setup(d):
    assert (
        reader.sha(d / "design.json")
        == "59b724ef02de5cb4b6b17f95e69531a785c152874f52cbe01cbc9b8599b731c7"
    )
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    return cfg, src, read(dense / "design.json")


def prepare(d):
    cfg, src, ds = setup(d)
    base = ROOT / ds["source"]
    assert reader.sha(base / "routes.json") == ds["routes_sha"]
    assert (
        reader.sha(src / "sealed.json")
        == "139f6a3d129fbbdec03a824ab302ce21a4812615cbd86db1bf6d649190b1ba31"
    )
    routes = read(base / "routes.json")
    sealed = read(src / "sealed.json")["results"]
    folds = split(sealed)
    out = d / "features"
    out.mkdir()
    records = {}
    for k, v in sealed.items():
        p = src / "states" / k
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(p) == v["sha"] and reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            uids = z["uids"]
            queries = z["text"]
        tick = time.process_time()
        obj = Expanded.restore(p.read_bytes())
        ids = np.array(sorted(obj.images.ordinal(j) for j in range(169)))
        journal = obj.records()
        ts = journal["ms"][ids] / 1000
        keys = np.stack([np.frombuffer(obj.evidence(i)[-768:], np.int8) for i in ids])
        order, vis, state, vnames, snames = features(
            keys, queries, ids, journal, obj.matrix()
        )
        cpu = time.process_time() - tick
        path = out / (k + ".npz")
        np.savez(path, uids=uids, order=order, v=vis, s=state, ts=ts)
        records[k] = dict(sha=reader.sha(path), fold=folds[k], cpu=cpu, n=len(uids))
    write(
        d / "manifest.json",
        dict(
            v=vnames,
            s=snames,
            records=records,
            code=reader.sha(ROOT / "script_core/lv_rankfit.py"),
        ),
    )
    print(
        len(records),
        sum(v["n"] for v in records.values()),
        sum(v["cpu"] for v in records.values()),
    )


def run(d):
    cfg, src, ds = setup(d)
    manifest = read(d / "manifest.json")
    assert manifest["code"] == reader.sha(ROOT / "script_core/lv_rankfit.py")
    assert (
        reader.sha(ROOT / ds["labels"])
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / ds["labels"])["rows"]
        if not r["clock"] and r["interval"]
    }
    live = read(ROOT / cfg["bound"] / "bound.json")["rows"]
    prev = read(src / "assignments.json")
    vs, ss, ys, es, rows, folds, keys = [], [], [], [], [], [], []
    for k, m in manifest["records"].items():
        p = d / "features" / (k + ".npz")
        assert reader.sha(p) == m["sha"]
        with np.load(p) as z:
            ids = z["uids"].tolist()
            keep = [i for i, u in enumerate(ids) if u in labels]
            vs.append(z["v"][keep])
            ss.append(z["s"][keep])
            es.append(z["order"][keep])
            ts = z["ts"]
            for i, order in zip(keep, es[-1]):
                u = ids[i]
                lo, hi = labels[u]
                mask = (ts >= lo) & (ts < hi)
                assert (
                    prev[u]["key"] == k
                    and ts[order[:16]].tolist() == prev[u]["times"]["E"]
                )
                assert [int(mask.any()), int(mask[order[:16]].any())] == live[u][
                    "stages"
                ][2:4]
                keys.append(k)
                ys.append(mask)
                folds.append(m["fold"])
                rows.append(dict(uid=u, key=k))
    assert len(rows) == len(labels) == len(set(r["uid"] for r in rows)) == 1089
    v, s, e = map(np.concatenate, (vs, ss, es))
    y = np.array(ys)
    folds = np.array(folds)
    eligible = y.any(1)
    assert sum(eligible) == 703
    models = {}
    cost = {}
    loss = {}
    ordering = {"E": e}
    for a in "VSX":
        x = transform(v, s, a)
        o = np.full_like(e, -1)
        ls = []
        models[a] = []
        tick = time.process_time()
        for h in range(5):
            train = (folds != h) & eligible
            evaluate = folds == h
            w, val = fit(x[train], y[train])
            o[evaluate] = orders(x[evaluate], w, e[evaluate])
            use = evaluate & eligible
            z = x[use] @ w
            ls.extend(
                (logsumexp(z, axis=1) - (z * y[use]).sum(1) / y[use].sum(1)).tolist()
            )
            models[a].append(
                dict(fold=h, weights=w.tolist(), train=int(train.sum()), objective=val)
            )
        assert np.all(np.sort(o, axis=1) == np.arange(169))
        cost[a] = time.process_time() - tick
        loss[a] = float(np.mean(ls))
        ordering[a] = o
        print(a, cost[a], loss[a], flush=True)
    write(d / "models.json", models)
    stats = {}
    hits = {}
    for a, o in ordering.items():
        match = np.take_along_axis(y, o, axis=1)
        first = np.where(eligible, match.argmax(1) + 1, 170)
        hits[a] = (first <= 16).astype(int)
        stats[a] = {
            str(n): int(sum(first <= n))
            for n in (1, 4, 8, 16, 24, 32, 48, 64, 96, 128, 169)
        }
        for r, i, seq in zip(rows, first, o):
            r[a] = dict(rank=int(i), top=seq[:16].tolist())
    tests = {
        a + b: test(keys, hits[a] - hits[b]) for a, b in ("SV", "SX", "SE", "VE", "XE")
    }
    print(stats)
    print([(a, t["gain"], t["loss"], t["p"]) for a, t in tests.items()])
    write(
        d / "report.json",
        dict(
            stats=stats,
            tests=tests,
            loss=loss,
            cpu=cost,
            rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    {"prepare": prepare, "fit": run}[sys.argv[2]](Path(sys.argv[1]))
