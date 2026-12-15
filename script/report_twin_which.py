"""Factorial pointer intervention. Exact inference uses normalized stems as clusters."""

from pathlib import Path
import itertools, sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import sources, read, write
from script.report_twin_repeat import normalized, credit


def paired(keys, values):
    clusters = sorted(set(keys))
    size = np.array([keys.count(k) for k in clusters])
    z = np.array([sum(v for k, v in zip(keys, values) if k == s) for s in clusters])
    null = np.array(list(itertools.product([-1, 1], repeat=len(z)))) @ z
    draws = np.random.default_rng(1214).integers(len(z), size=(20000, len(z)))
    rates = z[draws].sum(1) / size[draws].sum(1)
    return dict(
        net=float(z.sum()),
        stems=len(z),
        nonzero=int(np.count_nonzero(z)),
        p=float(np.mean(abs(null) >= abs(z.sum()))),
        ci95=np.quantile(rates, [0.025, 0.975]).tolist(),
    )


def run(d):
    src = ROOT / read(d / "design.json")["source"]
    _, _, _, meta = sources(ROOT / read(src / "pin_design.json")["linked"])
    jobs = {
        k: v for k, v in read(src / "cpu_inputs.json").items() if len(v["options"]) == 2
    }
    assert len(jobs) == 14 == read(d / "progress.json")["done"]
    assert {f.stem for f in (d / "scores").glob("*.json")} == jobs.keys()
    pins = {v["uid"]: v for v in read(src / "pin_report.json")["rows"]}
    modes = {"true": ["Z1", "R2"], "false": ["Z2", "R1"], "neutral": ["Z", "R"]}
    rows = []
    costs = []
    for u in sorted({k[:-2] for k in jobs}):
        q = meta[u]
        assert q["task"] == "HSR" and set([q["answer_a"], q["answer_b"]]) == {"A", "B"}
        row = dict(
            uid=u, stem=normalized(q), gain=pins[u]["hit"]["Z"] > pins[u]["hit"]["L"]
        )
        results = {}
        for b in "AB":
            k = u + "_" + b
            gold = ord(q["answer_" + b.lower()]) - 65
            old = read(src / "cpu_scores" / (k + ".json"))
            out = read(d / "scores" / (k + ".json"))
            assert len(set(x["tokens"] for x in out.values())) == 1
            for a, x in out.items():
                assert x["hashes"] == old[a[0]]["hashes"] and x["image_tokens"] == 168
                assert x["prompt"]["prompts"][0].startswith(
                    "The "
                    + ("first" if a[1] == "1" else "second")
                    + " frame shows the start of the video.\n"
                    + q["question"]
                )
                costs.append(x["seconds"])
            results[b] = {}
            for a, x in dict(out, Z=old["Z"], R=old["R"]).items():
                v = x["raw"]
                results[b][a] = (v[gold] - v[1 - gold], credit(v, gold))
        for a in results["A"]:
            (x, c), (y, h) = [results[b][a] for b in "AB"]
            both = float((c * h).mean())
            assert both == (
                0.5 if min(x, y) == 0 and max(x, y) > 0 else float(min(x, y) > 0)
            )
            row[a] = dict(
                margins=[x, y],
                both=both,
                strict=int(min(x, y) > 0),
                single=float((c + h).mean()),
                margin=(x + y) / 2,
                same=int(x * y < 0),
            )
        rows.append(row)
    assert sum(r["gain"] for r in rows) == 5

    def aggregate(group):
        return {
            m: {
                f: sum(r[a][f] for a in arms for r in group)
                / len(arms)
                / (len(group) if f == "margin" else 1)
                for f in ["both", "strict", "single", "margin", "same"]
            }
            for m, arms in modes.items()
        }

    summaries = {
        s: aggregate(g)
        for s, g in [("all", rows), ("gain", [r for r in rows if r["gain"]])]
    }
    delta = [
        (r["Z1"]["both"] + r["R2"]["both"] - r["Z2"]["both"] - r["R1"]["both"]) / 2
        for r in rows
    ]
    test = paired([r["stem"] for r in rows], delta)
    assert (
        test["net"]
        == summaries["all"]["true"]["both"] - summaries["all"]["false"]["both"]
    )
    write(
        d / "report.json",
        dict(
            summaries=summaries,
            test=test,
            calls=len(costs),
            seconds=sum(costs),
            rows=rows,
        ),
    )
    print(summaries, test)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
