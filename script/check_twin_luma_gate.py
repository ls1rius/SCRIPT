"""Compare abstention rules at identical coverage with independent action proxy labels."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_luma_history import (
    inputs,
    read,
    reader,
    write,
    History,
    Small,
    DESIGN,
)


def low(scores, count):
    weights = np.zeros(len(scores))
    if count:
        cut = np.sort(scores)[count - 1]
        weights[scores < cut] = 1
        weights[scores == cut] = (count - weights.sum()) / (scores == cut).sum()
    return weights


def policies(age, distance, accepted):
    _, i = np.unique(age, return_inverse=True)
    groups = np.bincount(i, weights=accepted) / np.bincount(i)
    k = int(accepted.sum())
    weights = dict(
        G=accepted.astype(float), A=low(age, k), I=low(distance, k), R=groups[i]
    )
    assert all(abs(x.sum() - k) < 1e-7 for x in weights.values())
    np.testing.assert_allclose(
        np.bincount(i, weights=weights["R"]), np.bincount(i, weights=accepted)
    )
    return weights


def run(root):
    assert (
        reader.sha(root / "gate-design.json")
        == "9f1160cf5d0050a9a7bee26969ac30c1ad2adb9c78e8831991ee44d670b30444"
    )
    assert read(root / "gate-design.json")["parent"] == DESIGN
    inputs(root)
    assert reader.sha(root / "sealed.json") == read(root / "report.json")["sealed"]
    assert reader.sha(root / "records.json") == read(root / "sealed.json")["records"]
    cfg = read(root / "design.json")
    sm = ROOT / cfg["action"]
    assert reader.sha(sm / "records.json") == cfg["action_sha"]
    labels = read(sm / "records.json")
    records = read(root / "records.json")
    rows = read(root / "report.json")["rows"]
    out = {}
    for a in ["BW", "FT"]:
        results = []
        for r in rows:
            k = r["key"]
            n = r["n"]
            f = root / "states" / (k + "_" + a)
            assert reader.sha(f) == records[k]["arms"][a]["sha"]
            s = History.restore(f.read_bytes())
            sites = s.sites() + [i for i, t, v in s.core.winners()]
            at = np.full(n, -1)
            at[sites] = sites
            last = np.maximum.accumulate(at)
            now = np.flatnonzero(last >= 0)
            prev = last[now]
            jump = np.array([s.core.at(j)[1] for j in range(n)])
            distance = np.cumsum(jump)
            version = np.cumsum(jump >= 24 * 336 * 196)
            keep = version[prev] == version[now]
            age = now - prev
            weights = policies(age, distance[now] - distance[prev], keep)
            # The action model is an evaluator only.
            path = sm / "states" / (k + "_P.bin")
            assert reader.sha(path) == labels[k]["arms"]["P"]["sha"]
            ref = Small.restore(path.read_bytes())
            obs = np.array([ref.at(i)[2] for i in range(n)])
            runs = np.cumsum(np.r_[True, obs[:-1] != obs[1:]])
            good = runs[now] == runs[prev]
            credit = {name: float(w @ good) for name, w in weights.items()}
            old = r["arms"][a + "69"]
            assert keep.sum() == old["available"] and credit["G"] == old["aligned"]
            results.append(
                dict(
                    key=k,
                    stem=r["stem"],
                    n=n,
                    possible=len(now),
                    direct=int((age == 0).sum()),
                    returned=int(keep.sum()),
                    prior=int(good.sum()),
                    withheld_cross=int((~keep & ~good).sum()),
                    credit=credit,
                )
            )
        _, i = np.unique([r["stem"] for r in results], return_inverse=True)
        counts = np.bincount(i, weights=[r["n"] for r in results])
        draws = np.random.default_rng(1213).integers(
            len(counts), size=(10000, len(counts))
        )
        tests = {}
        for b in "RAI":
            net = np.bincount(
                i, weights=[r["credit"]["G"] - r["credit"][b] for r in results]
            )
            boot = 100 * net[draws].sum(1) / counts[draws].sum(1)
            tests[b] = dict(
                delta=float(net.sum()),
                pp=float(100 * net.sum() / counts.sum()),
                ci=np.percentile(boot, [2.5, 97.5]).tolist(),
            )
        totals = {
            name: sum(r[name] for r in results)
            for name in ["possible", "direct", "returned", "prior", "withheld_cross"]
        }
        totals.update({b: sum(r["credit"][b] for r in results) for b in "GRAI"})
        print(a, totals, tests)
        out[a] = dict(totals=totals, tests=tests, rows=results)
    write(
        root / "gate.json",
        dict(
            complete=True,
            report=reader.sha(root / "report.json"),
            design=reader.sha(root / "gate-design.json"),
            passed=out["BW"]["tests"]["R"]["ci"][0] > 0,
            results=out,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
