"""Reduced-alphabet tie enumeration, including mixed orientations."""

from pathlib import Path
import sys, itertools, hashlib, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_orientation import inputs, read, write, reader
from script.audit_lv_answers import verify


def rules(x, gold):
    n = len(x)
    tied = {i for i, s in enumerate(x) if s == max(x)}
    return np.array(
        [
            int(next(i for i in order if i in tied) == gold)
            for order in itertools.permutations(range(n))
        ]
    )


def independent(raw):
    q = np.array(raw)
    z = np.rint((q - q.max()) * 256).astype(int)
    assert abs(q - q.max() - z / 256).max() < 1e-6
    assert list(q == q.max()) == list(z == 0)
    return z


def check(root):
    src, meta, cases = inputs(root)
    d = read(root / "report.json")
    new = []
    for r in d["rows"]:
        u = r["uid"]
        q = meta[u]
        sides = []
        for b in "AB":
            k = u + "_" + b
            path = src / "7b/shards/s0" / (k + ".json")
            assert reader.sha(path) == d["scores"][k]
            raw = read(path)
            scores = {a: independent(v["raw"]) for a, v in raw.items()}
            scores.update(anti=scores["P"] - scores["B"], sym=scores["P"] + scores["B"])
            rgb = np.load(src / "7b/frames" / (k + ".npy"))
            order = cases[k]["arms"]["P"]
            scores["hash"] = scores[
                (
                    "P"
                    if order
                    == sorted(order, key=lambda i: hashlib.sha256(rgb[i]).hexdigest())
                    else "B"
                )
            ]
            gold = ord(q["answer_" + b.lower()]) - 65
            sides.append({a: rules(v, gold) for a, v in scores.items()})
        x, y = sides
        p = {a: float(np.mean(x[a] * y[a])) for a in x}
        indiv = {a: float(np.mean(x[a] + y[a]) / 2) for a in x}
        p["random"] = (
            sum(np.mean(x[a] * y[b]) for a, b in itertools.product("PB", repeat=2)) / 4
        )
        p["shared"] = (p["P"] + p["B"]) / 2
        indiv["shared"] = indiv["random"] = (indiv["P"] + indiv["B"]) / 2
        for f, v in [("both", p), ("branch", indiv)]:
            assert v.keys() == r[f].keys()
            assert all(abs(t - r[f][k]) < 1e-10 for k, t in v.items())
        new.append((q["task"], r["stem"], p))
    for task, v in d["summary"].items():
        keys, answers = zip(*[(s, p) for t, s, p in new if t == task])
        for name, z in v["tests"].items():
            a, b = name.split("-")
            x = np.rint([2880 * (p[a] - p[b]) for p in answers]).astype(int)
            div = math.gcd(2880, *map(int, x))
            verify(
                keys,
                x // div,
                2880 // div,
                dict(net=z["net"], p=z["sign_p"], ci=np.array(z["ci95"]) * 100),
            )
    print(len(new), len(d["scores"]))
    write(
        root / "checked.json",
        dict(
            report=reader.sha(root / "report.json"),
            pairs=len(new),
            branches=len(d["scores"]),
        ),
    )


if __name__ == "__main__":
    check(Path(sys.argv[1]))
