"""Question-stem held-out, unlabeled scale normalization of two reader paths."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_twin_joint import metadata, read, write, source, reader, joint, paired
from script.report_twin_ledger import normalized


def center(v):
    x = np.asarray(v, dtype=float)
    return x - x.mean()


def scales(cases, held):
    samples = [
        [float(np.mean(center(branch[a]) ** 2)) for a in ("V", "full")]
        for stem, branches in cases.values()
        if stem != held
        for branch in branches
    ]
    sd = np.sqrt(np.mean(samples, axis=0))
    assert np.all(np.isfinite(sd)) and np.all(sd > 0)
    return sd


def predictions(case, sd):
    v = center(case["V"]) / sd[0]
    out = {}
    for arm in ("V", "full", "reverse"):
        x = v if arm == "V" else v + center(case[arm]) / sd[1]
        out[arm] = np.flatnonzero(x.max() - x <= 1e-12).tolist()
    return out


def run(root):
    assert (
        reader.sha(root / "calibration_design.txt")
        == "4f38640c5f276c4ff2de6d892fbea2cf87f4b32d7ba3cb66df9f4ebc0de5d93c"
    )
    src = source(root)
    meta = metadata(src)
    vis = {
        r["uid"]: r["results"]["V"]["raw"] for r in read(root / "report.json")["rows"]
    }
    cases = {}
    for r in read(src / "report.json")["rows"]:
        k = r["uid"]
        assert normalized(meta[k]) == r["stem"]
        cases[k] = (
            r["stem"],
            [
                dict(
                    V=vis[k][j],
                    full=r["full"]["raw"][j],
                    reverse=r["reverse"]["raw"][j],
                )
                for j in range(2)
            ],
        )
    folds = {s: scales(cases, s) for s, _ in cases.values()}
    rows = []
    for k, (stem, branches) in cases.items():
        sd = folds[stem]
        pred = [predictions(b, sd) for b in branches]
        q = meta[k]
        targets = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        row = dict(uid=k, stem=stem, task=q["task"], sd=sd.tolist(), choices=pred)
        for a in pred[0]:
            row[a] = joint([set(b[a]) for b in pred], targets)
        rows.append(row)
    stats = {}
    for t in ("EOR", "HSR"):
        sub = [r for r in rows if r["task"] == t]
        totals = {a: sum(r[a] for r in sub) for a in pred[0]}
        ties = {
            a: sum(any(len(b[a]) > 1 for b in r["choices"]) for r in sub)
            for a in pred[0]
        }
        tests = {
            a: paired([r["stem"] for r in sub], [r["full"] - r[a] for r in sub])
            for a in ("V", "reverse")
        }
        print(
            t,
            totals,
            ties,
            [(a, v["mean"], v["ci95"], v["sign_p"]) for a, v in tests.items()],
        )
        stats[t] = dict(totals=totals, ties=ties, tests=tests)
    passed = all(
        t["ci95"][0] > 0 and t["sign_p"] < 0.05 for t in stats["EOR"]["tests"].values()
    )
    write(
        root / "calibration.json",
        dict(at=reader.now(), stats=stats, rows=rows, passed=passed),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
