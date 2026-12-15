"""Recompute linked image selections from direct confirmation runs and audit hit bottlenecks."""

from pathlib import Path
import sys
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_linked import source, paths, load, read, write, reader
from script_core.lv_journal import CUTS, HEADER, ROOM


def confirm(records, lookup):
    maps = {a: np.zeros((152, 5), int) for a in "LM"}
    for j in range(5):
        state = records["state"][:, j]
        raw = records["raw"][:, j]
        bounds = np.r_[0, np.flatnonzero(np.diff(state)) + 1, len(state)]
        for lo, hi in zip(bounds, bounds[1:]):
            if not state[lo]:
                continue
            assert lo > 0
            pairs = [i for i in range(lo, hi) if raw[i - 1] == raw[i] == state[lo]]
            assert pairs[0] == lo
            for a, ids in [("L", pairs), ("M", pairs[-1:])]:
                live = [lookup[x] for i in ids for x in (i - 1, i) if x in lookup]
                if live:
                    p = max(live)
                    assert maps[a][p, j] == 0
                    maps[a][p, j] = int(state[lo])
    return maps


def run(root):
    src = source(root)
    cfg = read(paths(src) / "design.json")
    base = ROOT / cfg["source"]
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    ref = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    counts = Counter()
    for k in read(src / "metrics.json"):
        state = load(src, k)
        seq = state.images.read(state.images.data)
        lookup = {m[0]: i for i, (m, p) in enumerate(seq)}
        stamps = np.array([HEADER.unpack_from(p)[0] for m, p in seq]) / 1000
        mat = np.stack([np.frombuffer(p, np.int8, offset=ROOM) for m, p in seq]).astype(
            float
        )
        links = confirm(state.records(), lookup)
        with np.load(base / "gpu/shards/s0" / (k + ".npz")) as z:
            text, ids = z["text"], z["uids"]
        raw = (text.astype(float) @ mat.T) / np.linalg.norm(mat, axis=1)
        sim = text.astype(float) @ state.matrix().astype(float).T
        for uid, scores, z in zip(ids, raw, sim):
            if uid not in ref:
                continue
            r = ref[uid]
            lo, hi = labels[uid]
            target = {i for i, t in enumerate(stamps) if lo <= t < hi}
            order = sorted(range(152), key=lambda i: -scores[i])
            first = order[:12]
            assert r["ids"]["U"] == order[:16]
            counts["n"] += 1
            counts["stored"] += bool(target)
            counts["base"] += bool(target.intersection(first))
            for arm in "LMGX":
                mapping = links["M" if arm == "M" else "L"]
                pool = [i for i in range(152) if i not in first and mapping[i].any()]

                def value(i):
                    if arm == "G":
                        return scores[i]
                    index = pool[pool.index(i) - len(pool) // 2] if arm == "X" else i
                    return sum(
                        z[a + v] - np.mean(z[a + 1 : b])
                        for v, a, b in zip(mapping[index], CUTS, CUTS[1:])
                        if v
                    )

                chosen = first + sorted(pool, key=value, reverse=True)[:4]
                assert len(chosen) == 16 and r["ids"][arm] == chosen, (k, uid, arm)
                assert r[arm] == bool(target.intersection(chosen))
                if not target.intersection(first):
                    counts[arm + "_eligible"] += bool(target.intersection(pool))
                    counts[arm + "_hit"] += r[arm]
            counts["U_hit"] += bool(
                not target.intersection(first) and target.intersection(order[:16])
            )
            counts["checked"] += 5
    assert counts["n"] == len(ref) == 1089
    print(counts)
    write(
        root / "independent.json",
        dict(
            at=reader.now(),
            report=reader.sha(root / "report.json"),
            counts=dict(counts),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
