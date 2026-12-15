"""Supplementary mechanism analysis for two-frame forward and reverse reads."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_twin_eight_diff import audit, gaps, stats
from script.report_twin_eight_diff import cross, normalized
from script.run_twin_reverse import baseline, read, write, reader, sources, DESIGN, ARMS
from script.report_twin_orientation import inputs

CFG = "1a675195947b86e702e41eb2426cd5474df27c7de4322bae4854b8f5ef4c64a8"


def analyze(meta, arms, get):
    groups = {}
    for uid, q in meta.items():
        sides = [get(uid + "_" + b) for b in "AB"]
        y = [ord(q["answer_" + a]) - 65 for a in "ab"]
        for arm in arms:
            v = audit(np.array([[gaps(f[arm]), gaps(r[arm])] for f, r in sides]), y)
            groups.setdefault(arm, []).append(
                dict(
                    uid=uid,
                    stem=normalized(q),
                    task=q["task"],
                    binary=len(q["options"]) == 2,
                    **v
                )
            )
    result = {}
    for arm, rows in groups.items():
        summary = {}
        for task in ["EOR", "HSR"]:
            part = [r for r in rows if r["task"] == task]
            binary = [r for r in part if r["binary"]]
            other = [r for r in part if not r["binary"]]
            b = [
                {
                    k: {
                        f: z
                        / (720 if f in ("pair", "single", "same", "inverted") else 1)
                        for f, z in r[k].items()
                    }
                    for k in "ND"
                }
                for r in binary
            ]
            summary[task] = dict(
                all=stats(part),
                binary=stats(binary),
                multi=stats(other),
                mechanism=cross(b),
            )
        result[arm] = dict(summary=summary, rows=rows)
    return result


def run(root):
    assert (
        reader.sha(root / "diagnostic_design.json") == CFG
        and reader.sha(root / "design.json") == DESIGN
    )
    old = baseline(root)
    _, meta = sources(old)
    ref = read(root / "report.json")
    assert ref["complete"] and ref["design"] == DESIGN
    for p in [old, root]:
        assert read(p / "7b/control/queue_status.json")["state"] == "complete"
    digests = {}

    def get(k):
        paths = [d / "7b/shards/s0" / (k + ".json") for d in [old, root]]
        digests[k] = [reader.sha(p) for p in paths]
        return [read(p) for p in paths]

    result = analyze(meta, ARMS, get)
    refs = {r["uid"]: r for r in ref["rows"]}
    for arm, d in result.items():
        for row in d["rows"]:
            r = refs[row["uid"]]
            for a, suffix in [("N", ""), ("D", "d"), ("B", "r"), ("S", "s")]:
                for m, n in [("pair", "both"), ("single", "single")]:
                    assert abs(row[a][m] - 720 * r[n][arm + suffix]) < 1e-7
    passed = all(result[a]["summary"]["EOR"]["all"]["passed"] for a in "PQ")
    write(
        root / "diagnostic.json",
        dict(
            complete=True,
            design=CFG,
            passed=passed,
            report=reader.sha(root / "report.json"),
            results=result,
            digests=digests,
        ),
    )
    print(passed)


def selftest(root):
    assert (
        reader.sha(root / "half.json")
        == read(Path(sys.argv[3]) / "diagnostic_design.json")["prior"]
    )
    old = ROOT / read(root / "design.json")["focus"]
    src, meta, _ = inputs(old)

    def get(k):
        v = read(src / "7b/shards/s0" / (k + ".json"))
        return v, dict(P=v["B"])

    d = analyze(meta, "P", get)["P"]
    assert d["rows"] == read(root / "half.json")["results"]["2"]["rows"]
    for task in ["EOR", "HSR"]:
        assert (
            d["summary"][task]["mechanism"]
            == read(root / "report.json")["summary"]["2"][task]["binary"]
        )
    print("verified 142 archived pairs")


if __name__ == "__main__":
    {"selftest": selftest, "run": run}[sys.argv[1]](Path(sys.argv[2]))
