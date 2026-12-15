"""Compare inclusion at common byte ceilings, preserving the two diagonal scores."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_scale import paired
from script.report_twin_capacity_order import interval, metrics, normalized
from script.run_prefix_factor import BASE, DESIGN, ORDER, data, read, reader, write


def effects(f, g, w, u):
    return {
        "tight_time": f - u,
        "wide_time": w - g,
        "time": ((f - u) + (w - g)) / 2,
        "tighten": ((f - w) + (u - g)) / 2,
        "fixed_delta": f - g,
        "interaction": (f - u) - (w - g),
        "exact_tighten": f - w,
        "greedy_tighten": u - g,
    }


def table(keys, x, margin):
    # Columns are frame selection x quota cells. Ties shared across all cells.
    assert x.shape == (len(keys), 4, 720) and margin.shape == (len(keys), 4)
    c = effects(*np.moveaxis(x, 1, 0))
    m = effects(*margin.T)
    assert np.array_equal(c["time"] + c["tighten"], c["fixed_delta"])
    out = {}
    for name, y in c.items():
        avg = y.mean(axis=1)
        stats = paired(keys, 2 * avg)
        stats["mean"] /= 2
        for k in ("ci95", "ci975", "leave_stem_out"):
            stats[k] = [v / 2 for v in stats[k]]
        scores = y.sum(axis=0)
        out[name] = {
            "common_rule": stats,
            "default": interval(keys, y[:, 0]),
            "margin": interval(keys, m[name]),
            "range": [float(scores.min()), float(scores.max())],
        }
    return out


def analyze(root, mode):
    prior, prev, tasks, routes, groups, meta = data(root, mode)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    p = read(d / "protocol.json")
    assert p["parent"] == reader.sha(prior / (mode + "_report.json"))
    assert p["previous"] == reader.sha(prev / "frozen_hashes.json")
    assert tasks == read(d / "cases.json") and routes == read(d / "routes.json")
    assert read(d / "control/queue_status.json")["state"] == "complete"
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == len(tasks) == p["questions"]
    anchor = next(iter(tasks))
    gate = read(f / (anchor + ".json"))
    assert all(gate[a]["raw"] == tasks[anchor]["archived"][a]["raw"] for a in "NB")
    earlier = read(prev.parent / "report.json")
    assert earlier["complete"] and earlier["design"] == reader.sha(
        prev.parent / "design.json"
    )
    old = {r["uid"]: r for r in earlier["rows"]}
    changes = {m: {"N": 0, "B": 0} for m in ORDER}
    rows = []
    rules = []
    for g, ids in groups.items():
        for pair in ids:
            q = meta[pair]
            y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            row = {"uid": pair, "group": g, "stem": normalized(q)}
            arms = []
            for b in "AB":
                u = pair + "_" + b
                v = read(prior / mode / "shards/s0" / (u + ".json"))
                scores = {}
                for tag in ORDER:
                    source, key = routes[u][tag]["route"]
                    if source != "raw":
                        folder = prev if source == "old" else d
                        got = read(folder / "shards/s0" / (key + ".json"))
                    for a in "NB":
                        ref = v[BASE[tag] + a]
                        r = v[key + a] if source == "raw" else got[a]
                        assert (
                            ref["tokens"] == r["tokens"]
                            and r["image_tokens"] == 672
                            and len(r["raw"]) == len(q["options"])
                        )
                        scores[tag + a] = r["raw"]
                        changes[tag][a] += int(
                            np.argmax(r["raw"]) != np.argmax(ref["raw"])
                        )
                arms.append(scores)
            votes = []
            for a in "NB":
                cut = []
                for tag in ORDER:
                    k = tag + a
                    row[k], v = metrics(arms[0][k], arms[1][k], y, z)
                    if tag in ("F", "G"):
                        assert row[k] == old[pair][k]
                    cut.append(v)
                votes.append(cut)
            rows.append(row)
            rules.append(votes)
    keys = [r["stem"] for r in rows]
    assert len(rows) == 350 and len(set(keys)) == 329
    x = np.array(rules, int)
    margin = np.array(
        [[[r[t + a]["signed"] for t in ORDER] for a in "NB"] for r in rows]
    )
    stats = {a: table(keys, x[:, j], margin[:, j]) for j, a in enumerate("NB")}
    stats["order"] = table(keys, x[:, 0] - x[:, 1], margin[:, 0] - margin[:, 1])
    main = stats["N"]["tight_time"]["common_rule"]
    total = {
        t + a: {k: sum(r[t + a][k] for r in rows) for k in ("first", "common_rule")}
        for t in ORDER
        for a in "NB"
    }
    write(
        root / (mode + "_report.json"),
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "passed": main["ci95"][0] > 0 and main["sign_p"] < 0.05,
            "totals": total,
            "answer_changes": changes,
            "stats": stats,
            "rows": rows,
        },
    )
    print(total, main, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    prev = ROOT / read(root / "design.json")["qa" if a.mode == "7b" else "large"]
    if a.watch:
        while not (prev / "report.json").is_file():
            if read(prev / a.mode / "control/queue_status.json")["state"] == "failed":
                raise RuntimeError("diagonal failed")
            time.sleep(20)
    analyze(root, a.mode)
