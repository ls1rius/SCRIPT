"""Score returned object-change intervals, all within-clip mismatches and size controls."""

import argparse
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_state_pair import events
from script.report_mid_ties import inference
from script.run_state_pair_query import (
    ARMS,
    DESIGN,
    PairBank,
    read,
    reader,
    tasks,
    validate,
    write,
)


def fractional(keys, values):
    _, g = np.unique(keys, return_inverse=True)
    sums = np.bincount(g, weights=values)
    count = np.bincount(g)
    ix = np.random.default_rng(1213).integers(len(sums), size=(10000, len(sums)))
    boot = 100 * sums[ix].sum(1) / count[ix].sum(1)
    rng = np.random.default_rng(1213)
    extreme = 0
    for _ in range(100):
        v = rng.integers(2, size=(1000, len(sums))) * 2 - 1
        extreme += int(np.sum(abs(v @ sums) >= abs(sums.sum()) - 1e-10))
    return {
        "n": len(keys),
        "videos": len(sums),
        "pp": 100 * float(np.mean(values)),
        "ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        "p": (1 + extreme) / 100001,
    }


def score(starts, scores, events, index, distinct):
    starts = np.asarray(starts) * 10
    scores = np.asarray(scores)
    if (
        scores.ndim != 2
        or scores.shape[1] != 60
        or not np.isfinite(scores).all()
        or len(starts) != 30
        or (np.diff(starts) <= 0).any()
    ):
        raise ValueError("invalid paired scores")
    order = np.argsort(-scores.reshape(-1, 30, 2).mean(2), kind="stable")
    pnr = np.array([f for f, _ in events])
    exact = np.array([same for _, same in events], bool)
    hits = (starts[:, None] < pnr) & (pnr <= starts[:, None] + 30)
    z = hits[order]
    out = {str(n): int(z[index, :n].any()) for n in (1, 4, 8, 30)}
    own = z[index, :8].any(0)
    out.update(
        event=int(own.sum()),
        uid_event=int(own[exact].sum()),
        present=int(hits.any(0).sum()),
        first=int(own[0]),
        random=1 - math.comb(30 - int(hits.any(1).sum()), 8) / math.comb(30, 8),
    )
    if exact.any():
        out["uid"] = int(own[exact].any())
    if len(order) > 1:
        result = z[:, :8].any((1, 2))
        out["other"] = float(np.delete(result, index).mean())
        if distinct:
            out["distinct"] = float(result[distinct].mean())
    return out


def summarize(rows):
    names = ("1", "4", "8", "30", "event", "present", "uid_event", "first", "random")
    keys = np.array([r["video"] for r in rows])
    diff = np.array([r["learned"]["8"] - r["motion"]["8"] for r in rows])
    matched = {}
    for tag in ("other", "distinct"):
        pool = [r for r in rows if tag in r["learned"]]
        ks = [r["video"] for r in pool]
        if len(set(ks)) < 2:
            continue
        margins = {a: np.array([r[a]["8"] - r[a][tag] for r in pool]) for a in ARMS}
        matched[tag] = {a: fractional(ks, v) for a, v in margins.items()}
        matched[tag]["interaction"] = fractional(
            ks, margins["learned"] - margins["motion"]
        )
    return {
        "n": len(rows),
        "events": sum(r["count"] for r in rows),
        "matched_uid": sum(r["same"] for r in rows),
        "videos": len(set(keys)),
        "totals": {a: {n: sum(r[a][n] for r in rows) for n in names} for a in ARMS},
        "motion": inference(keys, diff),
        "gains": int((diff == 1).sum()),
        "losses": int((diff == -1).sum()),
        "matches": matched,
    }


def report(root):
    source, jobs, targets = tasks(root)
    d = root / "gpu"
    reader.clean.verify(d)
    out = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(out / "progress.json")["completed"] == 128
    )
    assert read(out / "gate.json")["repeat"] and read(d / "queries.json") == jobs
    meta = read(d / "protocol.json")
    rec = events(source)
    rows = []
    for k, g in jobs.items():
        z = read(out / (k + ".json"))
        assert z["nouns"] == list(g)
        results = z["result"]
        for a in ARMS:
            path = d / a / k
            assert reader.sha(path) == meta["banks"][k][a]
            assert [
                validate(x) for x, _ in PairBank.restore(path.read_bytes()).read()
            ] == results[a]["starts"]
            assert len(results[a]["scores"]) == len(g)
        for i, n in enumerate(g):
            ev = sorted(targets[k][n])
            distinct = [j for j, t in enumerate(g.values()) if t != g[n]]
            v = {
                "video": rec[k]["video"],
                "clip": k,
                "noun": n,
                "count": len(ev),
                "same": sum(s for _, s in ev),
            }
            for a, r in results.items():
                v[a] = score(r["starts"], r["scores"], ev, i, distinct)
            rows.append(v)
    stats = {
        "all": summarize(rows),
        "single": summarize([r for r in rows if r["count"] == 1]),
        "repeated": summarize([r for r in rows if r["count"] > 1]),
    }
    main = stats["all"]
    assert main["n"] == 797 and main["events"] == 3522
    both = [main["motion"], main["matches"]["other"]["learned"]]
    passed = all(q["ci"][0] > 0 and q["p"] < 0.05 for q in both)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "passed": passed,
            "complete": True,
            "stats": stats,
            "rows": rows,
        },
    )
    print("passed", passed, both, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
