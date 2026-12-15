"""Independent validation of calibrated rankings, pair optimality and all mixed views."""

import argparse
import sys
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.encode_query_center import source
from script.fit_slot_rank import banks, lv_banks
from script.run_reciprocal import DESIGN, read, reader, write


def optimal(links):
    # Cardinality only. No networkx or edge weights.
    @lru_cache(None)
    def solve(vertices):
        if not vertices:
            return 0
        v = min(vertices)
        rest = vertices - {v}
        best = solve(rest)
        for w in links[v] & rest:
            best = max(best, 1 + solve(rest - {w}))
        return best

    return solve(frozenset(links))


def verify(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    d = ROOT / cfg["center"]
    c, _, _ = source(d)
    emb = np.load(d / "train_embeddings.npy").astype(float)
    mu = np.load(d / "background.npy")
    assert emb.shape == (1067, 768)
    counts = {}
    for name, stream in (
        ("lv", lv_banks(ROOT / c["lv"])),
        ("nlq", banks(ROOT / c["val"], False)),
    ):
        chosen = read(d / (name + "_readouts.json"))
        m = 0
        err = 0.0
        for k, us, x, _, s in stream:
            y = x.astype(float)
            y /= np.linalg.norm(y, axis=1)[:, None]
            # Average individual similarities without forming a centroid.
            prior = (emb @ y.T).mean(axis=0)
            err = max(err, float(np.abs(y @ mu - prior).max()))
            for i, u in enumerate(us):
                z = s[i] - prior
                r = sorted(range(192), key=lambda j: (-z[j], j))[:32]
                targets = chosen[u]["ranks"]["center"]
                delta = s[i] - y @ mu
                assert targets == sorted(range(192), key=lambda j: (-delta[j], j))[:32]
                m += int(set(r[:16]) != set(targets[:16]))
        counts[name] = {"n": len(chosen), "max_roundoff": err, "sets_changed": m}
    src = ROOT / cfg["source"] / "7b"
    plan = read(src / "routes.json")
    times = {u: q["semantic"]["K"] for u, q in plan.items()}
    ann = read(ROOT / cfg["labels"])["rows"]
    intervals = {r["uid"]: r["interval"] for r in ann}
    groups = defaultdict(list)
    for u, v in plan.items():
        if not v["clock"] and intervals[u]:
            groups[v["key"]].append(u)

    def owned(i, j):
        a, b = intervals[j]
        return {t for t in times[i] if a <= t < b}

    pairs = read(root / "7b/pairs.json")
    expected = Counter(p["key"] for p in pairs)
    eligible = set()
    for k, us in groups.items():
        links = defaultdict(set)
        for u, v in combinations(us, 2):
            if max(intervals[u][0], intervals[v][0]) < min(
                intervals[u][1], intervals[v][1]
            ):
                continue
            if owned(u, v) or owned(v, u):
                continue
            if 0 < len(owned(u, u)) == len(owned(v, v)):
                eligible.add(frozenset((u, v)))
                links[u].add(v)
                links[v].add(u)
        assert optimal(links) == expected[k]
    assert len(eligible) == read(root / "retrieval.json")["lv"]["equal_hits"]
    seen = set()
    jobs = read(root / "7b/queries.json")
    for p in pairs:
        u, v = p["uids"]
        assert frozenset((u, v)) in eligible and not {u, v} & seen
        seen.update([u, v])
        for i, j in ((u, v), (v, u)):
            entry = jobs["index_pair_" + p["key"]][i]
            assert entry["prompt"] == plan[i]["prompt"]
            own, other = owned(i, i), owned(j, j)
            assert p["m"] == len(own)
            assert entry["views"] == {
                "PO": sorted((set(times[i]) - own) | other),
                "OP": sorted((set(times[j]) - other) | own),
                "PP": times[j],
            }
    assert len(seen) == 2 * len(pairs)
    result = {
        "design": DESIGN,
        "at": reader.now(),
        "centering": counts,
        "pairs": len(pairs),
        "eligible": len(eligible),
        "videos": len(expected),
        "new_lists": len(seen) * 3,
    }
    write(root / "checked.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    verify(p.parse_args().out.resolve())
