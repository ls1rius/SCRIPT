"""Rebuild all four assignments from the sealed records, without scoring."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_diverse_qa import (
    read,
    write,
    reader,
    DESIGN,
    Mini,
    mini_inputs,
    packets,
)
from script_core.lv_mini import ROOM, COUNT


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    baseline = ROOT / cfg["baseline"]
    mini = ROOT / read(baseline / "design.json")["mini"]
    _, dense, _ = mini_inputs(mini)
    src = ROOT / read(dense / "design.json")["source"]
    d = root / "7b"
    reader.clean.verify(d)
    prior = read(baseline / "7b/queries.json")
    jobs = read(d / "queries.json")
    gate = next(iter(jobs))
    assert jobs[gate] == prior[gate] and gate.startswith("index_")
    info = read(d / "candidates.json")
    counts = Counter()
    seen = set()
    for k, meta in read(mini / "metrics.json").items():
        name = "mini_" + k
        if name not in prior:
            continue
        f = mini / "states" / k
        assert reader.sha(f) == meta["sha"]
        if name in jobs:
            assert reader.sha(d / "banks" / name) == meta["sha"]
        state = Mini.restore(f.read_bytes())
        rec = state.records()
        ids = sorted(state.ordinal(i) for i in range(COUNT))
        ts = rec["ms"][ids] / 1000
        assert sorted(packets(f)[1]) == ts.tolist()
        tags = [
            tuple(r["state"]) if np.count_nonzero(r["state"]) >= 3 else (-1, *r["raw"])
            for r in rec[ids]
        ]
        mat = np.array(
            [np.frombuffer(state.evidence(i), np.int8, offset=ROOM) for i in ids],
            np.float32,
        )
        mat /= np.linalg.norm(mat, axis=1, keepdims=True)
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as data:
            ranks = np.argsort(-(data["text"] @ mat.T), kind="stable")
            uids = data["uids"].tolist()
        for u, order in zip(uids, ranks, strict=True):
            if u not in prior[name]:
                continue
            assert u not in seen and info[u]["key"] == k
            seen.add(u)
            q = prior[name][u]
            views = {"D": q["views"]["D"]}
            if u in jobs.get(name, {}):
                j = jobs[name][u]
                assert j["prompt"] == q["prompt"] and not set(views) & set(j["views"])
                views.update(j["views"])
                counts["questions"] += 1
            assert len(set(map(tuple, views.values()))) == len(views)
            ch = {"D": order[:16].tolist()}
            for a, shift in [("S", 0), ("X", 192)]:
                unique = {}
                for i in order:
                    unique.setdefault(tags[(i + shift) % COUNT], i)
                ch[a] = list(
                    dict.fromkeys(
                        order[:8].tolist() + list(unique.values()) + order.tolist()
                    )
                )[:16]
            v = order[:8].tolist()
            for i in order[8:]:
                if (mat[v] @ mat[i]).max() < np.float32(0.90):
                    v.append(i)
                if len(v) == 16:
                    break
            ch["V"] = list(dict.fromkeys(v + order.tolist()))[:16]
            alias = info[u]["aliases"]
            assert set(alias.values()) == set(views)
            for a, idx in ch.items():
                assert sorted(ts[idx].tolist()) == views[alias[a]], (k,u,a)
                counts[a] += int(alias[a] != "D")
            counts["new_views"] += len(views) - 1
    assert len(seen) == len(info) == 1096
    assert (
        counts["questions"] + 1
        == sum(map(len, jobs.values()))
        == read(d / "protocol.json")["questions"]
    )
    print(counts)
    write(
        root / "assignments.json",
        dict(n=len(seen), counts=counts, queries=reader.sha(d / "queries.json")),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
