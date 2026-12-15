"""Overlap between proxy category replacements, evidence availability and real questions."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_change_spare import (
    inputs,
    read,
    reader,
    write,
    Spare,
    HEADER,
    FULL,
    transitions,
)


def run(root):
    _, prior, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    base = ROOT / cfg["source"]
    assert reader.sha(base / "routes.json") == cfg["routes_sha"]
    routes = read(base / "routes.json")
    labels = ROOT / cfg["labels"]
    assert (
        reader.sha(labels)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    iv = {
        r["uid"]: r["interval"]
        for r in read(labels)["rows"]
        if not r["clock"] and r["interval"]
    }
    original = {r["u"]: r for r in read(prior / "report.json")["rows"]}
    new = {r["uid"]: r for r in read(root / "report.json")["local"]}
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["sha"]
    rows = []
    for k, v in read(root / "metrics.json").items():
        banks = {}
        for a in "SX":
            path = root / "states" / (k + "_" + a)
            assert reader.sha(path) == v["sha"][a]
            banks[a] = Spare.restore(path.read_bytes())
        bank = banks["S"]
        mapping = bank.live_slots()
        masks = {a: set(obj.live_slots()) for a, obj in banks.items()}
        masks["J"] = {i for i, j in mapping.items() if j < FULL + 20}
        masks["U"] = {i for i, j in mapping.items() if j < FULL}
        assert masks["J"] <= masks["X"] and masks["U"] <= masks["J"]
        events = [(bank.at(i)[0] / 1000, x, y) for _, i, x, y, _ in transitions(bank)]
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids, text = z["uids"].tolist(), z["text"].astype(float)
        jobs = {u: dict(k=k, u=u) for u in ids if u in iv}
        for a, live in masks.items():
            obj = banks["X"] if a == "X" else bank
            slots = obj.live_slots()
            si = sorted(live)
            keys = np.stack(
                [np.frombuffer(obj.slot(slots[i])[-768:], np.int8) for i in si]
            ).astype(float)
            scores = text @ keys.T / np.linalg.norm(keys, axis=1)
            for u, line in zip(ids, scores, strict=True):
                if u not in jobs:
                    continue
                chosen = {
                    si[j] for j in sorted(range(len(si)), key=lambda j: -line[j])[:16]
                }
                lo, hi = iv[u]
                relevant = [(x, y) for t, x, y in events if lo <= t < hi]

                def complete(mask):
                    return any(x & mask and y & mask for x, y in relevant)

                r = jobs[u]
                r["switch"] = bool(relevant)
                hit = any(lo <= obj.at(i)[0] / 1000 < hi for i in chosen)
                assert hit == (new if a in "SX" else original)[u][a]
                r[a] = dict(
                    stored=complete(live),
                    read=complete(chosen),
                    hit=hit,
                    ids=sorted(chosen),
                    extra=len(chosen - masks["U"]),
                )
        rows.extend(jobs.values())
    assert len(rows) == 1089
    groups = {}
    for name, g in [
        ("all", rows),
        ("switch", [r for r in rows if r["switch"]]),
        ("none", [r for r in rows if not r["switch"]]),
    ]:
        c = Counter(n=len(g))
        for r in g:
            for a in "UJSX":
                for m in ["stored", "read", "hit", "extra"]:
                    c[a + "_" + m] += int(r[a][m])
            for a, b in ["SJ", "SU", "SX", "JU"]:
                c[a + b + "_changed"] += r[a]["ids"] != r[b]["ids"]
                c[a + b + "_gain"] += r[a]["hit"] and not r[b]["hit"]
                c[a + b + "_loss"] += not r[a]["hit"] and r[b]["hit"]
        groups[name] = dict(c)
    print(groups)
    write(
        root / "overlap.json",
        dict(
            sha=reader.sha(root / "report.json"),
            design=reader.sha(root / "overlap_design.json"),
            groups=groups,
            rows=rows,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
