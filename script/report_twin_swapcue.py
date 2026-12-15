"""Audit option order and identify letter vs semantic persistence at fixed evidence."""

from pathlib import Path
from collections import Counter
import sys, math

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import sources, read, write


def classify(x, y):
    if not x or not y:
        return "tie"
    return "letter" if x * y > 0 else "semantic"


def run(d):
    src = ROOT / read(d / "design.json")["source"]
    _, _, _, meta = sources(ROOT / read(src / "pin_design.json")["linked"])
    jobs = {
        k: v for k, v in read(src / "cpu_inputs.json").items() if len(v["options"]) == 2
    }
    assert len(jobs) == 14 == read(d / "progress.json")["done"]
    assert {f.stem for f in (d / "scores").glob("*.json")} == jobs.keys()
    pins = {v["uid"]: v for v in read(src / "pin_report.json")["rows"]}
    rows = []
    costs = []
    tokens = []
    for u in sorted({k[:-2] for k in jobs}):
        q = meta[u]
        assert {q["answer_a"], q["answer_b"]} == {"A", "B"}
        for a in "ZR":
            row = dict(uid=u, order=a, gain=pins[u]["hit"]["Z"] > pins[u]["hit"]["L"])
            for b in "AB":
                k = u + "_" + b
                gold = ord(q["answer_" + b.lower()]) - 65
                old = read(src / "cpu_scores" / (k + ".json"))[a]
                out = read(d / "scores" / (k + ".json"))[a]
                assert (
                    out["hashes"] == old["hashes"]
                    and out["image_tokens"] == old["image_tokens"] == 168
                )
                assert out["prompt"]["prompts"] == [
                    q["question"]
                    + "\nA. "
                    + q["options"][1]
                    + "\nB. "
                    + q["options"][0]
                ]
                costs.append(out["seconds"])
                tokens.append(out["tokens"] - old["tokens"])
                x, y = [v["raw"][gold] - v["raw"][1 - gold] for v in (old, out)]
                assert math.isfinite(x + y)
                row[b] = dict(
                    original=x, swapped=-y, mean=(x - y) / 2, decision=classify(x, y)
                )
            rows.append(row)

    def summarize(g):
        s = Counter(r[b]["decision"] for r in g for b in "AB")
        result = dict(decisions=dict(s))
        for m in ("original", "swapped", "mean"):
            pairs = [(r["A"][m], r["B"][m]) for r in g]
            result[m] = dict(
                both=sum(min(x, y) > 0 for x, y in pairs),
                same=sum(x * y < 0 for x, y in pairs),
                ties=sum(x * y == 0 for x, y in pairs),
                both_wrong=sum(max(x, y) < 0 for x, y in pairs),
            )
            assert sum(result[m].values()) == len(pairs)
        return result

    assert len(rows) == 14 and sum(r["gain"] for r in rows) == 10
    summary = dict(all=summarize(rows), gain=summarize([r for r in rows if r["gain"]]))
    print(summary, sum(costs), set(tokens))
    write(
        d / "report.json",
        dict(summary=summary, rows=rows, seconds=sum(costs), token_difference=tokens),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
