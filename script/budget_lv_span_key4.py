"""Within-candidate read budget decomposition."""

import sys
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, sources


def run(d):
    assert (
        reader.sha(d / "budget_design.json")
        == "2d8579d7749676ea22eac695215e1d310881cd4779ba7dc4ccf9e1c3fe3bee14"
    )
    _, _, dense = sources(ROOT / read(d / "design.json")["source"])
    cfg = read(dense / "design.json")
    data = read(d / "choices.json")
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"]
    }
    out = {}
    for a in "SW":
        totals = Counter()
        rows = []
        for u, (lo, hi) in labels.items():
            row = data["chosen"][u]
            k = row["key"]
            c = data["catalogs"][k][a]
            rank = dict(zip(c["times"], row[a]["scores"], strict=True))
            pool = list(
                dict.fromkeys(c["times"][i] for pair in c["pairs"] for i in pair)
            )
            best = sorted(pool, key=lambda t: -rank[t])[:2]
            e = row[a]["selected"]["E"]
            pair = row[a]["selected"]["K"]
            assert best[0] in pair[-2:]
            gate = rank[best[0]] > rank[e[-1]]
            picks = dict(
                E=e,
                K=pair,
                One=e[:15] + best[:1],
                Two=e[:14] + best,
                Gate=pair if gate else e,
            )
            assert all(len(set(t)) == 16 for t in picks.values())
            hits = {
                m: int(any(lo <= t < hi for t in times)) for m, times in picks.items()
            }
            totals.update(hits)
            totals["gated"] += gate
            for m in ("One", "Two", "E"):
                totals["win_vs_" + m] += hits["K"] > hits[m]
                totals["loss_vs_" + m] += hits["K"] < hits[m]
            rows.append(dict(uid=u, key=k, gate=gate, hits=hits, selected=picks))
        assert len(rows) == 1089
        print(a, totals)
        out[a] = dict(totals=totals, rows=rows)
    write(d / "budget.json", out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
