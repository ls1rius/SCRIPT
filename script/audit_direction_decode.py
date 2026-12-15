"""Order contrast for each branch independently. Pair labels are for evaluation only."""

import argparse
import itertools
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_ties import normalized, video_interval
from script.report_twin_factor import collect as checked_twin
from script.run_capacity_scale import collect as lv_inputs
from script.run_twin_factor import GROUPS, read, reader, source, write

DESIGN = "1f7eaac170c2a60c19f9a3d1d081b56d972cf173c9cad3fa982e1fa7d82d3afc"
ARMS = ("natural", "reverse", "contrast", "pool", "direction")
RULES = {n: np.asarray(list(itertools.permutations(range(n)))) for n in [4, 6]}


def decide(x, y, n):
    a, b = np.asarray(x, float), np.asarray(y, float)
    if (
        a.ndim != 1
        or a.shape != b.shape
        or not 2 <= len(a) <= n
        or not np.isfinite([a, b]).all()
    ):
        raise ValueError("invalid scores")
    a = a - a[0]
    b = b - b[0]
    rules = RULES[n]
    out = {}
    for name, z in zip(ARMS, [a, b, 2 * a - b, (a + b) / 2, a - b], strict=True):
        top = np.flatnonzero(z.max() - z <= 1e-5)
        out[name] = rules[np.arange(len(rules)), np.isin(rules, top).argmax(1)]
    return out


def twin(root):
    rows = []
    for g in GROUPS:
        prev = checked_twin(root, g)
        _, ids, meta = source(root, g)
        cases = read(root / g / "cases.json")
        for u, orig in zip(ids, prev, strict=True):
            assert u == orig["id"]
            m = meta[u]
            truth = [m["answer_a"], m["answer_b"]]
            assert truth[0] != truth[1]
            branches = []
            hits = []
            for br, y in zip("AB", truth, strict=True):
                uid = u + "_" + br
                obs = read(root / g / "shards/s0" / (uid + ".json"))
                branches.append(
                    {
                        tag: p == "ABCDEF".index(y)
                        for tag, p in decide(
                            obs["N"]["raw"], obs["B"]["raw"], 6
                        ).items()
                    }
                )
                c = cases[uid]
                bounds = m.get("evidence_intervals")
                if bounds:
                    hits.append(
                        any(
                            a <= c["times"][i] < b
                            for i in c["arms"]["N"]
                            for a, b in bounds[br]
                        )
                    )
            pair = {a: (branches[0][a] & branches[1][a]).astype(float) for a in ARMS}
            single = {
                a: (branches[0][a].astype(float) + branches[1][a]) / 2 for a in ARMS
            }
            for name, tag in [("natural", "N"), ("reverse", "B")]:
                assert np.array_equal(pair[name], orig["rules"][tag])
            rows.append(
                {
                    "id": u,
                    "key": normalized(m),
                    "n": len(m["options"]),
                    "group": g,
                    "hits": sum(hits) if hits else None,
                    "both": pair,
                    "single": single,
                }
            )
    assert len(rows) == 350
    return rows


def summary(rows, metric):
    keys = [r["key"] for r in rows]
    mat = {a: np.stack([r[metric][a] for r in rows]) for a in ARMS}
    res = {
        "n": len(keys),
        "clusters": len(set(keys)),
        "mean": {a: float(x.mean()) for a, x in mat.items()},
        "first": {a: float(x[:, 0].sum()) for a, x in mat.items()},
    }
    for l, r in [
        ("contrast", "natural"),
        ("contrast", "pool"),
        ("direction", "natural"),
        ("natural", "reverse"),
    ]:
        delta = mat[l] - mat[r]
        test = video_interval(keys, 100 * delta.mean(axis=1))
        del test["per_video_sum"]
        diff = delta.sum(0)
        test.update(
            net_range=[float(diff.min()), float(diff.max())],
            positive=int((diff > 0).sum()),
        )
        res[l + "_" + r] = test
    return res


def binary(rows):
    # With opposite binary labels, two correct or two wrong iff predictions differ.
    data = [r for r in rows if r["n"] == 2]
    res = {}
    for a in ARMS:
        both = np.stack([r["both"][a] for r in data])
        correct = 2 * np.stack([r["single"][a] for r in data])
        wrong = 1 - correct + both
        same = 1 - both - wrong
        assert np.all((same == 0) | (same == 1)) and np.all((wrong == 0) | (wrong == 1))
        res[a] = {
            k: float(v.sum(0).mean())
            for k, v in [
                ("both", both),
                ("swapped", wrong),
                ("identical", same),
                ("single", correct / 2),
            ]
        }
    return res


def lv(root):
    inputs, sources = lv_inputs(root)
    original = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    rows = {"7b": [], "32b": []}
    for d in sorted(root.glob("qa-*")):
        reader.clean.verify(d)
        for k, qs in read(d / "queries.json").items():
            assert qs == inputs[k]
            _, small = sources[k]
            labels = read(small / "evaluation.json")
            for u, q in qs.items():
                y = "ABCD".index(labels[u]["answer"])
                assert original[u]["key"] == k and y == original[u]["gold"]
                for mode, src, tag, suffix in [
                    ("7b", small, "natural", "_7"),
                    ("32b", d, "matched", ""),
                ]:
                    z = read(src / "shards/s0" / (u + ".json"))
                    for name, m in [(tag, "matched"), ("middle_rev", "middle_rev")]:
                        assert (
                            z[name]["presentation"] == q["views"][m]
                            and z[name]["image_tokens"] == 1344
                        )
                    p = decide(z[tag]["raw"], z["middle_rev"]["raw"], 4)
                    ok = {a: (x == y).astype(float) for a, x in p.items()}
                    assert ok["natural"][0] == original[u]["ok"]["matched" + suffix]
                    assert ok["reverse"][0] == original[u]["ok"]["middle_rev" + suffix]
                    rows[mode].append({"key": k, "id": u, "single": ok})
    assert all(len(v) == len({r["id"] for r in v}) == 1274 for v in rows.values())
    return {mode: summary(r, "single") for mode, r in rows.items()}


def run(out):
    assert reader.sha(out / "design.json") == DESIGN
    cfg = read(out / "design.json")
    t = twin(ROOT / cfg["twin"])
    groups = {
        "all": t,
        "binary": [r for r in t if r["n"] == 2],
        "multi": [r for r in t if r["n"] > 2],
    }
    for g in GROUPS:
        groups[g] = [r for r in t if r["group"] == g]
    for h in [0, 1, 2, None]:
        rows = [r for r in t if r["hits"] == h]
        if rows:
            groups["covered_" + str(h)] = rows
    result = {
        k: {m: summary(rows, m) for m in ("both", "single")}
        for k, rows in groups.items()
    }
    main = result["all"]["both"]
    test = all(main["contrast_" + a]["ci"][0] > 0 for a in ("natural", "pool"))
    details = [
        {
            **{k: r[k] for k in ("id", "n", "group", "hits")},
            **{
                m: {a: float(p.mean()) for a, p in r[m].items()}
                for m in ("both", "single")
            },
        }
        for r in t
    ]
    write(
        out / "report.json",
        {
            "at": reader.now(),
            "twin": result,
            "primary": test,
            "binary": binary(t),
            "lv": lv(ROOT / cfg["lv"]),
            "rows": details,
        },
    )
    print(main, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
