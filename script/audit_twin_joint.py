"""Check standardized fusion and ties independently, including exact binary cancellations."""

import sys, itertools, math
from fractions import Fraction
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_joint import source, reader, read, write, metadata
from script.audit_twin_scale import paired


def contrast(x):
    v = [Fraction(t) for t in x]
    m = sum(v) / len(v)
    u = [t - m for t in v]
    return u, sum(t * t for t in u) / len(v)


def exact_max(v, s):
    x, vx = contrast(v)
    y, vy = contrast(s)

    def cmp(i, j):
        a = x[i] - x[j]
        b = y[i] - y[j]
        sign = lambda t: int(t > 0) - int(t < 0)
        if not a:
            return sign(b)
        if not b or sign(a) == sign(b):
            return sign(a)
        return sign(a) * sign(a * a * vy - b * b * vx)

    return {i for i in range(len(x)) if all(cmp(i, j) >= 0 for j in range(len(x)))}


def winners(v):
    return {i for i, t in enumerate(v) if t == max(v)}


def joint(pair, targets):
    return (
        sum(
            all(next(i for i in p if i in tops) == g for tops, g in zip(pair, targets))
            for p in itertools.permutations(range(6))
        )
        / 720
    )


def standard(v):
    x, var = contrast(v)
    return np.array([float(t) / math.sqrt(float(var)) if var else 0.0 for t in x])


def run(root):
    src = source(root)
    base = {r["uid"]: r for r in read(src / "report.json")["rows"]}
    block = {r["uid"]: r for r in read(src / "blocks.json")["rows"]}
    meta = metadata(src)
    report = read(root / "report.json")
    assert report["complete"] and len(report["rows"]) == len(meta) == 142
    rows = []
    for row in report["rows"]:
        k = row["uid"]
        q = meta[k]
        targets = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        v = [
            read(root / "7b/shards/s0" / (k + "_" + b + ".json"))["V"]["raw"]
            for b in "AB"
        ]
        r = dict(
            uid=k,
            stem=row["stem"],
            task=row["task"],
            compound=row["compound"],
            fixed={},
            changed={},
        )
        for a, m in row["results"].items():
            tops = []
            raw = []
            for j, x in enumerate(v):
                if a == "V":
                    assert x == m["raw"][j]
                    top = winners(x)
                else:
                    s = (
                        base[k][a]["raw"][j]
                        if a in base[k]
                        else block[k]["branches"][j][a]["scores"]
                    )
                    np.testing.assert_allclose(
                        standard(x) + standard(s), m["raw"][j], atol=1e-10, rtol=0
                    )
                    top = exact_max(x, s)
                tops.append(top)
                raw.append(winners(m["raw"][j]))
            assert abs(joint(raw, targets) - m["common_rule"]) < 1e-12
            r["fixed"][a] = joint(tops, targets)
            r["changed"][a] = sum(x != y for x, y in zip(tops, raw))
        rows.append(r)
    stats = {}
    for task in ["EOR", "HSR"]:
        sub = [r for r in rows if r["task"] == task]
        vals = {
            key: {a: sum(r[key][a] for r in sub) for a in sub[0][key]}
            for key in ("fixed", "changed")
        }
        vals["tests"] = {
            a: paired(
                [r["stem"] for r in sub],
                [r["fixed"]["full"] - r["fixed"][a] for r in sub],
            )
            for a in ["V", "reverse", "live"]
        }
        stats[task] = vals
        print(
            task,
            vals["fixed"],
            vals["changed"],
            [(a, t["mean"], t["ci95"], t["sign_p"]) for a, t in vals["tests"].items()],
        )
    write(
        root / "exact.json",
        dict(
            at=reader.now(),
            stats=stats,
            rows=rows,
            report=reader.sha(root / "report.json"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
