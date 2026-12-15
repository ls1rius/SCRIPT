"""Paired, same-device actual answer credit. Gold labels only after all outputs."""

from pathlib import Path
import sys, hashlib, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import read, write, reader, sources
from script.report_twin_repeat import credit, contrast, normalized


def run(d):
    cases = read(d / "cpu_inputs.json")
    scores = d / "cpu_scores"
    assert len(cases) == 22 and {f.stem for f in scores.glob("*.json")} == cases.keys()
    assert read(d / "cpu_progress.json")["done"] == len(cases)
    cfg = read(d / "cpu_design.json")
    assert reader.sha(d / "pin_report.json") == cfg["pin_report"]
    pin = {r["uid"]: r for r in read(d / "pin_report.json")["rows"] if r["V"]}
    linked = ROOT / read(d / "pin_design.json")["linked"]
    tw, _, _, meta = sources(linked)
    prev = read(tw / "7b/cases.json")
    costs = []
    deltas = []
    changes = []
    rows = []
    for u, row in pin.items():
        q = meta[u]
        results = []
        for b in "AB":
            k = u + "_" + b
            c = cases[k]
            assert c["question"] == q["question"] and c["options"] == q["options"]
            out = read(scores / (k + ".json"))
            assert (
                list(out) == list("LZRO")
                and len({v["tokens"] for v in out.values()}) == 1
            )
            old = read(tw / "7b/shards/s0" / (k + ".json"))["PL"]
            assert out["L"]["tokens"] == old["tokens"]
            pix = np.load(tw / "7b/frames" / (k + ".npy"))
            assert [
                hashlib.sha256(pix[j].tobytes()).hexdigest()
                for j in prev[k]["arms"]["PL"]
            ] == out["L"]["hashes"]
            deltas.append(
                max(
                    abs(x - y) for x, y in zip(out["L"]["raw"], old["raw"], strict=True)
                )
            )
            changes.append(int(np.argmax(out["L"]["raw"]) != np.argmax(old["raw"])))
            for a in "LZ":
                expected = row["arms"][b][a]
                assert (
                    out[a]["hashes"] == expected["images"]
                    and [i for i, j in c["arms"][a]] == expected["ids"]
                )
            assert out["R"]["hashes"] == out["Z"]["hashes"][::-1]
            cache = {}
            side = {}
            for a, r in out.items():
                assert r["image_tokens"] == 168 and len(r["raw"]) == len(q["options"])
                assert cache.setdefault(tuple(r["hashes"]), r["raw"]) == r["raw"]
                costs.append(r["seconds"])
                side[a] = credit(r["raw"], ord(q["answer_" + b.lower()]) - 65)
            results.append(side)
        x, y = results
        both = {a: x[a] * y[a] for a in x}
        # Independent exact result from shared tie priority on the actual options.
        n = len(q["options"])
        for a in both:
            top = []
            for b in "AB":
                z = read(scores / (u + "_" + b + ".json"))[a]["raw"]
                top.append({i for i, v in enumerate(z) if v == max(z)})
            gold = [ord(q["answer_" + b]) - 65 for b in "ab"]
            ok = [
                all(next(j for j in perm if j in t) == g for t, g in zip(top, gold))
                for perm in itertools.permutations(range(n))
            ]
            assert abs(float(np.mean(ok)) - both[a].mean()) < 1e-12
        rows.append(
            dict(
                uid=u,
                task=q["task"],
                stem=normalized(q),
                both=both,
                single={a: float((x[a] + y[a]).mean() / 2) for a in x},
            )
        )
    stats = {}
    for task in ("HSR", "EOR"):
        g = [r for r in rows if r["task"] == task]
        m = {a: np.stack([r["both"][a] for r in g]) for a in "LZRO"}
        stats[task] = dict(
            n=len(g),
            totals={a: float(v.sum() / 720) for a, v in m.items()},
            strict={a: int(v.all(1).sum()) for a, v in m.items()},
            single={a: sum(r["single"][a] * 2 for r in g) for a in m},
        )
        if task == "HSR":
            assert len(g) == 10
            stats[task]["tests"] = {
                a: contrast([r["stem"] for r in g], m["Z"] - m[a]) for a in "LRO"
            }
    for r in rows:
        r["both"] = {a: float(v.mean()) for a, v in r["both"].items()}
    print(stats, len(costs), sum(costs), max(deltas), sum(changes))
    write(
        d / "cpu_report.json",
        dict(
            stats=stats,
            rows=rows,
            calls=len(costs),
            seconds=sum(costs),
            gpu_anchor_max=max(deltas),
            anchor_flips=sum(changes),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
