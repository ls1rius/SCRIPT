"""Keep the original outcome intact while testing alternative tie decisions."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np
from scipy.special import softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_double_grid import inputs
from script.report_reference_mask import contrast
from script.run_credit_ties import CLASSES, assemble, read, reader, tied, write
from script.run_equal_ties import choose


def cluster(rows, field, other):
    groups = {}
    for r in rows:
        d = r[field]["target"] - r[field][other]
        item = groups.setdefault(r["key"], [0.0, 0])
        item[0] += d
        item[1] += 1
    g = np.array(list(groups.values()))
    draw = np.random.default_rng(1213).integers(len(g), size=(10000, len(g)))
    b = g[draw].sum(axis=1)
    return {
        "mean": g[:, 0].sum() / g[:, 1].sum(),
        "ci": np.quantile(b[:, 0] / b[:, 1], [0.025, 0.975]).tolist(),
    }


def rules(rows):
    totals = {}
    for order in itertools.permutations(range(4)):
        name = "".join("ABCD"[i] for i in order)
        totals[name] = {
            a: sum(
                next(i for i in order if i in r["tops"][a]) == r["gold"] for r in rows
            )
            for a in CLASSES
        }
    return totals


def analyze(rows):
    totals = rules(rows)
    counts = {a: sum(r["ok"][a] for r in rows) for a in CLASSES}
    ties = {a: sum(len(r["tops"][a]) > 1 for r in rows) for a in CLASSES}
    frac = {a: sum(x[a] for x in totals.values()) / 24 for a in CLASSES}
    assert all(
        abs(frac[a] - sum(r["fraction"][a] for r in rows)) < 1e-8 for a in CLASSES
    )
    result = {
        "n": len(rows),
        "priorities": totals,
        "projected": counts,
        "ties": ties,
        "fractional": frac,
    }
    for b in ("uniform", "greedy"):
        diffs = [z["target"] - z[b] for z in totals.values()]
        strict = [r for r in rows if len(r["tops"]["target"]) == len(r["tops"][b]) == 1]
        main = contrast(rows, {"target": 1, b: -1})
        no_tie = contrast(strict, {"target": 1, b: -1})
        result[b] = {
            "min": min(diffs),
            "max": max(diffs),
            "positive": sum(d > 0 for d in diffs),
            "strict": no_tie,
            "ties_default_net": diffs[0] - no_tie["net"],
            "ties_projected_net": main["net"] - no_tie["net"],
            "projected": main,
            **{f: cluster(rows, f, b) for f in ["margin", "fraction", "probability"]},
        }
    return result


def run(root, mode, static):
    data, cases = assemble(root, mode)
    out = root / mode
    reader.clean.verify(out)
    assert cases == read(out / "cases.json") and data == read(
        root / (mode + "_raw.json")
    )
    p = read(root / "design.json")
    src = ROOT / p["source"]
    prev = ROOT / read(src / "design.json")["source"]
    refs = inputs(ROOT / read(prev / "design.json")["source"])
    labels = {
        u: g
        for d in {part for _, part, _ in refs.values()}
        for u, g in read(
            Path(read(d / "protocol.json")["old"]) / "evaluation.json"
        ).items()
    }
    folder = out / "shards/s0"
    if not static:
        assert read(out / "control/queue_status.json")["state"] == "complete"
        assert read(folder / "progress.json")["completed"] == sum(
            map(len, cases.values())
        )
    rows = []
    replayed = {}
    residual_ties = 0
    for u, d in data.items():
        y = "ABCD".index(labels[u]["answer"])
        assert labels[u]["video"] == d["key"]
        tops = {a: tied(v) for a, v in d["raw"].items()}
        ok = {}
        for a, v in d["raw"].items():
            sel = min(tops[a])
            if len(tops[a]) > 1 and not static:
                name = u + "." + d["lookup"][a] + ".json"
                z = read(folder / name)
                replayed[name] = z
                assert z["delta"] <= 0.05 and tied(z["original"]) == tops[a]
                proj = z["projected"]
                assert np.isfinite(proj).all()
                sel = choose(v, proj)
                residual_ties += sum(proj[j] == proj[sel] for j in tops[a]) > 1
            ok[a] = int(sel == y)
        rows.append(
            {
                "uid": u,
                "key": d["key"],
                "gold": y,
                "tops": tops,
                "ok": ok,
                "fraction": {a: float(y in t) / len(t) for a, t in tops.items()},
                "margin": {
                    a: v[y] - max(v[:y] + v[y + 1 :]) for a, v in d["raw"].items()
                },
                "probability": {a: float(softmax(v)[y]) for a, v in d["raw"].items()},
            }
        )
    res = analyze(rows)
    if static:
        for b in ("uniform", "greedy"):
            print(
                b,
                {
                    k: res[b][k]
                    for k in [
                        "min",
                        "max",
                        "positive",
                        "ties_default_net",
                        "margin",
                        "fraction",
                        "probability",
                    ]
                },
            )
        return
    assert len(replayed) == sum(map(len, cases.values()))
    res.update(
        at=reader.now(),
        complete=True,
        mode=mode,
        rows=rows,
        roundtrip_exceptions=sum(
            z["roundtrip"] != z["original"] for z in replayed.values()
        ),
        remaining_ties=residual_ties,
        unique=len(replayed),
        delta=max(z["delta"] for z in replayed.values()),
    )
    write(root / (mode + "_report.json"), res)
    print(res["projected"], res["uniform"]["projected"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    p.add_argument("--static", action="store_true")
    a = p.parse_args()
    run(a.out.resolve(), a.mode, a.static)
