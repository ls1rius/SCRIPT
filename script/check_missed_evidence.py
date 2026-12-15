"""Reconstruct the 296 lists and score all priorities using integer arithmetic."""

import argparse
import itertools
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_missed_large import subgroup_diff
from script.run_missed_evidence import DESIGN, read, reader, write


def votes(data, gold):
    z = data["original"]
    winners = [i for i, v in enumerate(z) if v == max(z)]
    rules = [
        int(next(i for i in order if i in winners) == gold)
        for order in itertools.permutations(range(4))
    ]
    rules.append(int(max(winners, key=lambda i: data["projected"][i]) == gold))
    return rules


def exact(values):
    c = Counter({0: 1})
    for v in values:
        d = Counter()
        for x, n in c.items():
            d[x + v] += n
            d[x - v] += n
        c = d
    return sum(n for x, n in c.items() if abs(x) >= abs(sum(values))) / sum(c.values())


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    p = read(src / "design.json")
    labels = {
        r["uid"]: r["gold"] for r in read(ROOT / p["eq"] / "7b_report.json")["rows"]
    }
    bounds = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    d = root / "7b"
    reader.clean.verify(d)
    meta = read(d / "selection.json")
    routes = read(src / "7b/routes.json")
    raw = ROOT / p["index"] / "gpu/shards/s0"
    old = read(root / "report.json")["stats"]["all"]["tests"]["target-placebo"]
    obs = []
    detail = []
    cache = {}
    for u, r in routes.items():
        if r["clock"] or not bounds[u]:
            continue
        k = r["key"]
        if k not in cache:
            cache[k] = read(raw / (k + ".json"))
        z = cache[k]
        t = np.array(z["times"])
        s = np.asarray(z["key8"][z["uids"].index(u)])
        order = np.argsort(-s, kind="stable")
        a, b = bounds[u]
        hit = (t >= a) & (t < b)
        if not hit.any() or hit[order[:16]].any():
            continue
        assert u in meta and hit.sum() == meta[u]["stored"]
        best = int(np.flatnonzero(hit[order])[0])
        i = order[best]
        other = np.setdiff1d(np.flatnonzero(~hit), order[:16])
        keep = t[order[:15]]
        slots = (keep < t[:, None]).sum(1)
        gap = np.abs(slots - slots[i])
        priority = np.lexsort(
            (t[other], np.abs(t[other] - t[i]), np.abs(s[other] - s[i]), gap[other])
        )
        j = other[priority[0]]
        assert (
            t[i] == meta[u]["target"]
            and t[j] == meta[u]["placebo"]
            and gap[j] == meta[u]["gap"]
        )
        cases = {
            "target": sorted([*keep, t[i]]),
            "placebo": sorted([*keep, t[j]]),
            "base": sorted(t[order[:16]]),
        }
        assert cases["base"] == r["routed"]["K"]
        o = read(d / "shards/s0" / (u + ".json"))
        assert all(o[name]["presentation"] == v for name, v in cases.items())
        obs.append([votes(o[name], labels[u]) for name in cases])
        detail.append(
            {
                "uid": u,
                "key": k,
                "rank": best + 1,
                "single": bool(hit.sum() == 1),
                "score_gap": float(abs(s[i] - s[j])),
            }
        )
    assert len(obs) == len(meta) == 296
    with np.load(root / "paired.npz") as ref:
        assert [v["uid"] for v in detail] == ref["uids"].tolist() and np.array_equal(
            obs, ref["answers"]
        )
    x = np.array(obs)
    keys = np.array([r["key"] for r in detail])
    single = np.array([r["single"] for r in detail])
    ranks = np.array([r["rank"] for r in detail])
    delta = x[:, 0, :24] - x[:, 1, :24]
    per_video = [int(delta[keys == k].sum()) for k in sorted(set(keys))]
    p = exact(per_video)
    assert p == old["mean_rule"]["p"]
    sorted_net = sorted(delta.sum(axis=0).tolist())
    assert [sorted_net[0], sorted_net[-1]] == old["range"]
    counts = {}
    for n in (32, 64, 96, 128, 192):
        mask = ranks <= n
        counts[str(n)] = {
            "n": int(mask.sum()),
            "single": int((mask & single).sum()),
            "net": float(delta[mask].sum() / 24),
        }
    summary = {
        "at": reader.now(),
        "verified": len(x),
        "sign_p": p,
        "net": sorted_net,
        "subgroup": subgroup_diff(keys, x, single),
        "rank_cumulative": counts,
        "default_flips": dict(Counter(delta[:, 0].tolist())),
        "gap": np.quantile([v["score_gap"] for v in detail], [0.5, 0.9, 1]).tolist(),
    }
    print(summary)
    write(root / "checked.json", {**summary, "rows": detail})


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
