"""Pair-level and timestamp-level coverage, plus audit of the offline bounds."""

from pathlib import Path
import sys
from collections import Counter, defaultdict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_lv_change_evict import (
    inputs,
    read,
    reader,
    write,
    Paired,
    History,
    ARMS,
    FULL,
)


def run(root):
    inputs(root)
    cp = ROOT / read(root / "design.json")["source"]
    result = read(root / "report.json")
    assert result["sealed"] == reader.sha(root / "sealed.json")
    meta = read(root / "metrics.json")
    assert read(root / "sealed.json")["sha"] == reader.sha(root / "metrics.json")
    bounds = read(root / "bound.json")
    assert bounds["design"] == reader.sha(root / "design.json")
    strata = defaultdict(Counter)
    overlap = Counter()
    for k, m in meta.items():
        entries = [e for e in result["events"] if e["k"] == k]
        ids = sorted({r["i"] for r in entries})
        live = {}
        pairs = {}
        for a in ARMS:
            p = (cp if a == "H" else root) / "states" / (k + "_" + a)
            assert reader.sha(p) == m["sha"][a]
            obj = (Paired if a == "H" else History).restore(p.read_bytes())
            live[a] = set(obj.live_slots())
            pairs[a] = {obj.ordinal(j) for j in range(FULL + 1, obj.used(), 2)}
            assert pairs[a] <= set(ids) and len(pairs[a]) == min(10, len(ids))
            if a in "BE":
                assert set(ids[-5:]) <= pairs[a]
            overlap[a] += len(pairs[a] & pairs["H"])
        full = {obj.ordinal(j) for j in range(FULL)}
        endpoints = {}
        truth = []
        for r in sorted(entries, key=lambda e: list(obj.words()).index(e["field"])):
            i = r["i"]
            j = list(obj.words()).index(r["field"])
            prior = obj.at(i - 1)[j + 6]
            old = set()
            for t in range(i - 1, 0, -1):
                rec = obj.at(t)
                if rec[-1] or rec[6 + j] != prior:
                    break
                if rec[1 + j] == obj.at(t - 1)[1 + j] == prior:
                    old.update([t - 1, t])
            endpoints.setdefault(i, max(old))
            new = {i - 1, i}
            truth.append((old, new))
            for a in ARMS:
                assert r[a] == bool(old & live[a] and new & live[a])
            group = (
                "recent" if i in ids[-5:] else "middle" if i in ids[-10:] else "early"
            )
            c = strata[group]
            c["gain"] += int(r["E"] > r["H"])
            c["loss"] += int(r["E"] < r["H"])
        for a in ARMS:
            reconstructed = full | pairs[a] | {endpoints[t] for t in pairs[a]}
            assert live[a] == reconstructed
            strata["distinct_switches"][a] += len({r["i"] for r in entries if r[a]})
        for n in (0, 5, 10):
            b = bounds["rows"][k][str(n)]
            chosen = set(b["chosen"])
            assert len(chosen) == min(10, len(ids)) and (
                not n or set(ids[-n:]) <= chosen
            )
            inv = full | chosen | {endpoints[t] for t in chosen}
            assert (
                sum(bool(x & inv and y & inv) for x, y in truth)
                == b["covered"]
                == b["bound"]
            )
            for a in ("HGBE" if not n else "HBE" if n == 5 else "H"):
                assert sum(r[a] for r in entries) <= b["bound"]
    print(dict(strata), overlap)
    write(
        root / "checked.json",
        dict(
            sha=reader.sha(root / "report.json"),
            bound=reader.sha(root / "bound.json"),
            strata=dict(strata),
            common_fifo=dict(overlap),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
