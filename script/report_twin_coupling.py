"""Expected TwinPast pair accuracy, integrating independent path coins and common priorities."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_ties import metrics, normalized, verify
from script.check_frame_coupling import check
from script.report_state_pair_query import fractional
from script.run_twin_coupling import ARMS, DESIGN, read, reader, write


def outcomes(a, b, y, z):
    rules = []
    gap = []
    for x in a:
        for w in b:
            v, both = metrics(x, w, y, z)
            rules.append(both)
            gap.append(v["signed"])
    votes = np.mean(rules, axis=0)
    branch = []
    for scores, gold in [(a, y), (b, z)]:
        for s in scores:
            branch.append(int(s[gold] == max(s)) / s.count(max(s)))
    return {
        "common": float(votes.mean()),
        "default": float(votes[0]),
        "branch": float(np.mean(branch)),
        "margin": float(np.mean(gap)),
    }


def summarize(rows, primary=False):
    keys = [r["stem"] for r in rows]
    out = {"pairs": len(rows), "stems": len(set(keys))}
    for field in ("common", "default", "branch", "margin"):
        x, y = [np.array([v[m][field] for v in rows]) for m in "CD"]
        vals = {
            "C": float(x.mean()),
            "D": float(y.mean()),
            "net": float((y - x).mean()),
            "positive": int((y > x).sum()),
            "negative": int((y < x).sum()),
        }
        if primary and field == "common":
            vals["test"] = fractional(keys, y - x)
            test = vals["test"]
            vals["passed"] = bool(
                test["p"] < 0.05 and test["ci"][0] * test["ci"][1] > 0
            )
        out[field] = vals
    return out


def report(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    check(root)
    seen = read(root / "audit.json")["rows"]
    src = ROOT / cfg["source"]
    _, _, meta = verify(ROOT / read(src / "design.json")["study"])
    d = root / "7b"
    dest = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(dest / "progress.json")["completed"] == 700
    )
    cases = read(d / "cases.json")
    result = []
    for pair in sorted({k[:-2] for k in cases}):
        q = meta[pair]
        scores = []
        active = False
        for branch in "AB":
            u = pair + "_" + branch
            c = cases[u]
            active |= seen[u]["active"]
            assert (
                c["n"] >= 16
                and c["times"][-1] < q["t_query"]
                and all(c[k] == q[k] for k in ("question", "options"))
            )
            z = read(dest / (u + ".json"))
            assert list(z) == ARMS and len({v["tokens"] for v in z.values()}) == 1
            assert all(
                v["image_tokens"] == 672
                and len(v["raw"]) == len(q["options"])
                and np.isfinite(v["raw"]).all()
                for v in z.values()
            )
            scores.append(z)
        y, w = ["ABCDEF".index(q["answer_" + k]) for k in "ab"]
        r = {"uid": pair, "task": q["task"], "stem": normalized(q), "active": active}
        for m in "CD":
            a, b = [[z[m + str(i)]["raw"] for i in range(2)] for z in scores]
            r[m] = outcomes(a, b, y, w)
        if not active:
            assert r["D"] == r["C"]
        result.append(r)
    assert len(result) == 350
    stats = {"all": summarize(result, True)}
    for task in sorted({r["task"] for r in result}):
        stats[task] = summarize([r for r in result if r["task"] == task])
    if any(r["active"] for r in result):
        stats["active"] = summarize([r for r in result if r["active"]])
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "stats": stats,
            "rows": result,
        },
    )
    print(stats["all"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
