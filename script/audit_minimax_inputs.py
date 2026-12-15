"""Label-free overlap, displacement and indistinguishability on paired inputs."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_minimax import CAPS, read, reader, spec, target, write


def compare(a, b, tag):
    n = a["n"]
    assert n == b["n"]
    indices = [v["i"] for v in a[tag]]
    assert indices == [v["i"] for v in b[tag]]
    assert len(indices) == 8
    raw = [v["raw"] == w["raw"] for v, w in zip(a[tag], b[tag], strict=True)]
    pixel = [v["sha"] == w["sha"] for v, w in zip(a[tag], b[tag], strict=True)]
    goal = set(target(n))
    hits = len(set(indices) & goal)
    greedy = len({v["i"] for v in a["G"]} & goal)
    return {
        "hits": hits,
        "better": int(hits > greedy),
        "worse": int(hits < greedy),
        "all": int(hits == 8),
        "position_error": float(np.mean(np.abs(np.subtract(indices, target(n)))) / n),
        "last": indices[-1] / n,
        "distinct": 8 - sum(raw),
        "identical_source": int(all(raw)),
        "identical_decoded": int(all(pixel)),
        "created_differences": sum(
            r and not p for r, p in zip(raw, pixel, strict=True)
        ),
        "lost_differences": sum(p and not r for r, p in zip(raw, pixel, strict=True)),
    }


def run(root):
    spec(root)
    audit = read(root / "audit.json")
    assert audit["complete"]
    rows = {}
    for uid, h in audit["rows"].items():
        f = root / "rows" / (uid + ".json")
        assert reader.sha(f) == h
        rows[uid] = read(f)
    pairs = {}
    for k, a in rows.items():
        if k.endswith("_A"):
            b = rows[k[:-1] + "B"]
            pairs[k[:-2]] = {tag: compare(a, b, tag) for tag in CAPS}
    assert len(pairs) == 350
    totals = {}
    for tag in CAPS:
        items = [v[tag] for v in pairs.values()]
        totals[tag] = {k: sum(v[k] for v in items) for k in items[0]}
        for k in ("hits", "position_error", "last", "distinct"):
            totals[tag][k] /= len(pairs)
        assert totals[tag]["hits"] == audit["stats"][tag]["mean"]
    write(
        root / "overlap.json",
        {"audit": reader.sha(root / "audit.json"), "totals": totals, "pairs": pairs},
    )
    print(totals)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
