"""Reconstruct paired decisions using all priorities, including a fixed half subtraction."""

from pathlib import Path
import sys, itertools, math
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_eight_diff import inputs, reader, read, write, DESIGN, verify
from script.run_order_extension import verify as study
from script.report_mid_ties import exact_flip

HALF = "d277fb646e5420591f562672956fe64f495cf492e625992f31bd74d328f871d2"
PRIORITIES = np.argsort(list(itertools.permutations(range(6))), axis=1)


def ballot(x, gold):
    ranks = PRIORITIES[:, : len(x)]
    return (np.where(x == x.max(), ranks, 7).argmin(1) == gold).astype(int)


def gaps(v):
    x = np.array(v["raw"])
    y = (x - x[0]) * 256
    assert abs(y - y.round()).max() < 0.0003
    return y.round().astype(int)


def audit(pair, y):
    results = {}
    for a, b in dict(
        N=2 * pair[:, 0],
        B=2 * pair[:, 1],
        D=pair[:, 0] - pair[:, 1],
        S=pair[:, 0] + pair[:, 1],
        H=2 * pair[:, 0] - pair[:, 1],
    ).items():
        l, r = [ballot(x, g) for x, g in zip(b, y)]
        strict = int(
            all(sum(x == x.max()) == 1 and x.argmax() == g for x, g in zip(b, y))
        )
        results[a] = dict(pair=int(l @ r), single=int(l.sum() + r.sum()), strict=strict)
        if b.shape[1] == 2:
            same = int((l != r).sum())
            wrong = int((1 - l) @ (1 - r))
            results[a].update(same=same, inverted=wrong)
            assert results[a]["pair"] + same + wrong == 720
            if a in ["N", "D"]:
                z = b[:, 0] - b[:, 1]
                results[a].update(
                    separation=float((z[0] - z[1]) * (1 - 2 * y[0]) / 1024),
                    bias=float(abs(z.sum()) / 1024),
                )
    return results


def stats(rows):
    keys, idx = np.unique([r["stem"] for r in rows], return_inverse=True)
    counts = np.bincount(idx)
    sample = np.random.default_rng(1213).integers(len(keys), size=(10000, len(keys)))
    totals = {
        a: {f: sum(r[a][f] for r in rows) / 720 for f in ["pair", "single"]}
        for a in "NDH"
    }
    tests = {}
    for a in "ND":
        vals = np.array([r["H"]["pair"] - r[a]["pair"] for r in rows])
        g = math.gcd(720, *map(int, vals))
        z = np.bincount(idx, weights=vals // g).astype(int)
        scale = 720 // g
        boot = 100 * z[sample].sum(1) / counts[sample].sum(1) / scale
        v = dict(
            net=int(z.sum()) / scale,
            p=exact_flip(z.tolist()),
            ci=np.percentile(boot, [2.5, 97.5]).tolist(),
        )
        verify([r["stem"] for r in rows], vals // g, scale, v)
        tests[a] = v
    return dict(
        n=len(rows),
        totals=totals,
        tests=tests,
        passed=all(v["p"] < 0.05 and v["ci"][0] > 0 for v in tests.values()),
    )


def run(root):
    assert (
        reader.sha(root / "design.json") == DESIGN
        and reader.sha(root / "half_design.json") == HALF
    )
    assert reader.sha(root / "report.json") == read(root / "half_design.json")["report"]
    ref = read(root / "report.json")
    cfg = read(root / "design.json")
    cap = ROOT / cfg["source"]
    src = ROOT / read(cap / "design.json")["source"]
    meta = study(ROOT / read(src / "design.json")["study"])[2]
    old = ROOT / cfg["focus"]
    small = inputs(old)[0]
    digests = read(old / "report.json")["scores"]
    excluded = {r["stem"] for r in ref["rows"]["2"]}
    out = {}
    for mode, items in ref["rows"].items():
        rows = []
        for r in items:
            uid = r["uid"]
            q = meta[uid]
            y = [ord(q["answer_" + a]) - 65 for a in "ab"]
            data = []
            for b in "AB":
                k = uid + "_" + b
                if mode == "2":
                    path = small / "7b/shards/s0" / (k + ".json")
                    names = "PB"
                    digest = digests[k]
                else:
                    path = cap / mode[:-1] / "shards/s0" / (k + ".json")
                    names = [mode[-1] + t for t in "NB"]
                    digest = ref["digests"][mode[:-1] + k]
                assert reader.sha(path) == digest
                views = read(path)
                data.append([gaps(views[n]) for n in names])
            v = audit(np.array(data), y)
            for a in "NBDS":
                for f, x in v[a].items():
                    scale = 1 if f in ["strict", "bias", "separation"] else 720
                    assert abs(x / scale - r[a][f]) < 1e-8
            rows.append(
                dict(
                    uid=uid,
                    stem=r["stem"],
                    task=q["task"],
                    binary=len(q["options"]) == 2,
                    **v
                )
            )
        groups = dict(
            all=rows,
            outside=[r for r in rows if r["stem"] not in excluded],
            EOR=[r for r in rows if r["task"] == "EOR"],
            EOR2=[r for r in rows if r["task"] == "EOR" and r["binary"]],
        )
        summary = {k: stats(part) for k, part in groups.items() if part}
        for k, s in summary.items():
            print(
                mode,
                k,
                [round(s["totals"][a]["pair"], 2) for a in "NDH"],
                [round(t["p"], 5) for t in s["tests"].values()],
            )
        out[mode] = dict(summary=summary, rows=rows)
    write(
        root / "half.json",
        dict(
            complete=True,
            design=HALF,
            passed=all(out[m]["summary"]["all"]["passed"] for m in out if m != "2"),
            results=out,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
