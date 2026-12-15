"""Fixed 16-image readouts on the sealed mixed-resolution bank."""

import sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mixed import (
    inputs,
    reader,
    read,
    write,
    Mixed,
    HEADER,
    FULL,
    COUNT,
    DESIGN,
)
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def select(obj, text):
    if not obj.info[0]:
        raise ValueError("unsealed")
    ids = sorted(range(COUNT), key=obj.ordinal)
    big = np.array(ids) < FULL
    slots = [obj.slot(j) for j in ids]
    ms = np.array([HEADER.unpack_from(b, 4)[0] for b in slots])
    keys = np.stack([np.frombuffer(b[-768:], np.int8) for b in slots]).astype(
        np.float32
    )
    keys /= np.linalg.norm(keys, axis=1, keepdims=True)
    scores = text @ keys.T
    anchor = np.flatnonzero(big)
    u = anchor[np.argsort(-(text @ keys[anchor].T), kind="stable")[:, :16]]
    views = []
    for first, order in zip(u, np.argsort(-scores, kind="stable")):
        choices = dict(U=first.tolist(), A=order[:16].tolist())
        for a in "CN":
            picked = first[:14].tolist()
            for j in order.tolist():
                if j in picked:
                    continue
                if (
                    a == "N"
                    and not big[j]
                    and any(big[k] and abs(ms[j] - ms[k]) <= 8000 for k in picked)
                ):
                    continue
                picked.append(j)
                if len(picked) == 16:
                    break
            choices[a] = picked
        views.append(choices)
    return ms / 1000, big, views


def run(root):
    mini, dense, journal, qa = inputs(root)
    sealed = read(root / "sealed.json")
    assert sealed["design"] == DESIGN and sealed["sha"] == reader.sha(
        root / "metrics.json"
    )
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    jobs = {}
    seconds = 0
    for k, v in read(root / "metrics.json").items():
        path = root / "states" / k
        assert reader.sha(path) == v["sha"]
        obj = Mixed.restore(path.read_bytes())
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"]
        start = time.process_time()
        ts, big, views = select(obj, text)
        seconds += time.process_time() - start
        for uid, chosen in zip(ids, views, strict=True):
            assert uid not in jobs
            jobs[uid] = (k, ts, big, chosen)
    ref = {r["uid"]: r for r in read(mini / "report.json")["rows"]}
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    rows = []
    assignments = {}
    before = read(qa / "7b/queries.json")
    owners = read(qa / "7b/candidates.json")
    for r in read(labels)["rows"]:
        if r["clock"]:
            continue
        uid = r["uid"]
        k, ts, big, ch = jobs[uid]
        times = {a: ts[v].tolist() for a, v in ch.items()}
        assert all(len(set(seq)) == 16 for seq in times.values())
        assert (
            sorted(times["U"])
            == before["journal_" + k][uid]["views"][owners[uid]["aliases"]["U"]]
        )
        assignments[uid] = dict(key=k, times=times)
        if not r["interval"]:
            continue
        lo, hi = r["interval"]
        good = (lo <= ts) & (ts < hi)
        hits = {a: int(good[v].any()) for a, v in ch.items()}
        assert ref[uid]["F"] == hits["U"] and ref[uid]["small"] == int(good[big].any())
        count = {a: int((~big[v]).sum()) for a, v in ch.items()}
        for a, v in ch.items():
            assert len(set(v) & set(ch["U"])) == 16 - count[a]
        rows.append(
            dict(
                uid=uid,
                key=k,
                stored=int(good.any()),
                base=int(good[big].any()),
                thumbs=count,
                **hits
            )
        )
    assert len(rows) == 1089 and len(assignments) == 1096
    totals = {a: sum(r[a] for r in rows) for a in ["stored", "base", *"UACN"]}
    keys = [r["key"] for r in rows]
    stats = {}
    for a in "ACN":
        delta = np.array([r[a] - r["U"] for r in rows])
        stat = inference(keys, delta)
        verify(keys, delta, 1, stat)
        stats[a] = dict(
            stat,
            gain=int(sum(delta > 0)),
            loss=int(sum(delta < 0)),
            changed=sum(r["thumbs"][a] > 0 for r in rows),
            thumbs=sum(r["thumbs"][a] for r in rows),
            fresh=sum(r[a] for r in rows if not r["base"]),
        )
        print(a, stats[a])
    write(root / "assignments.json", assignments)
    write(
        root / "report.json",
        dict(
            design=DESIGN,
            sha=reader.sha(root / "assignments.json"),
            totals=totals,
            seconds=seconds,
            tests=stats,
            passed=stats["A"]["p"] < 0.05 and stats["A"]["ci"][0] > 0,
            rows=rows,
        ),
    )
    print(totals, seconds)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
