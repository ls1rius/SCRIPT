"""Validate inverse 7B answers and compare two balanced orientations across readers."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_codec_cross import projection_boundary
from script.report_inverse_donor import analyze, choices, validate
from script.run_inverse_small import DESIGN, inputs, read, reader, write

FIELDS = ("ok", "fp")
ARMS = ("mid", "compact", "donor64", "donor_compact", "inv_mid", "inv_compact")


def estimate(rows):
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == 83 and len(rows) == 1274
    return {k: analyze(keys, rows, k) for k in FIELDS}


def differences(small, large):
    lookup = {r["uid"]: r for r in large}
    out = []
    for r in small:
        z = lookup.pop(r["uid"])
        assert r["key"] == z["key"]
        out.append(
            {
                "uid": r["uid"],
                "key": r["key"],
                **{k: {a: z[k][a] - r[k][a] for a in ARMS} for k in FIELDS},
            }
        )
    assert not lookup
    return out


def verify(root):
    eq, jobs, banks, anchors = inputs(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert read(d / "queries.json") == jobs and read(d / "anchors.json") == anchors
    for key, path in banks.items():
        assert (d / "banks" / key).resolve(strict=True) == path
    src = ROOT / read(root / "design.json")["source"]
    r = read(src / "report.json")
    assert r["complete"] and r["design"] == read(root / "design.json")["design_sha"]
    prior = read(eq / "7b_report.json")["rows"]
    print("verified schedules", len(prior), flush=True)
    return jobs, anchors, prior, r["rows"]


def report(root, checked, partial):
    jobs, anchors, prior, large = checked
    d = root / "7b"
    f = d / "shards/s0"
    count = read(f / "progress.json")["completed"]
    if not partial:
        assert (
            count == 2550
            and read(d / "control/queue_status.json")["state"] == "complete"
        )
    assert read(f / "gate.json")["delta"] == 0
    for arm, a in anchors.items():
        z = read(f / (a["uid"] + ".json"))
        validate(z, jobs[arm + "_control"][a["uid"]])
        assert z["matched"]["raw"] == a["raw"]
    cases = {r["uid"]: r for r in prior}
    out = {
        u: {"uid": u, "key": r["key"], **{k: r[k].copy() for k in FIELDS}}
        for u, r in cases.items()
    }
    exceptions = []
    seen = 0
    costs = {}

    def checked_answer(uid, q):
        file = f / (uid + ".json")
        data = read(file)

        def audit(arm, v):
            exceptions.append(
                {
                    "uid": uid,
                    "arm": arm,
                    "sha": reader.sha(file),
                    **projection_boundary(v),
                }
            )

        validate(data, q, projection_audit=audit)
        return data["inverse"]

    for group, members in jobs.items():
        if "_control" in group:
            continue
        arm, k = group.split("_video_", 1)
        for uid, q in members.items():
            if seen >= count - 2:
                break
            u = uid.removeprefix(arm + "_")
            assert k == cases[u]["key"]
            v = checked_answer(uid, q)
            assert v["tokens"] == costs.setdefault(u, v["tokens"])
            result = choices(v["raw"], v["projected"], cases[u]["gold"])
            for name, i in zip(FIELDS, [0, -1], strict=True):
                out[u][name]["inv_" + arm] = int(result[i])
            seen += 1
    assert seen == count - 2
    print("verified scores", count, "exceptions", len(exceptions), flush=True)
    if partial:
        return
    rows = list(out.values())
    stats = estimate(rows)
    large_stats = estimate(large)
    diff = estimate(differences(rows, large))
    for field in FIELDS:
        for term, v in stats[field].items():
            assert (
                diff[field][term]["net"] == large_stats[field][term]["net"] - v["net"]
            )
    assert stats["ok"]["direct"]["net"] == 9 and stats["ok"]["forward"]["net"] == -24
    primary = stats["ok"]["average_interaction"]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "passed": primary["ci"][0] > 0 and primary["p"] < 0.05,
            "stats": stats,
            "large": large_stats,
            "difference": diff,
            "rows": rows,
            "exceptions": exceptions,
        },
    )
    print(primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    checked = verify(root)
    while not a.check:
        state = read(root / "7b/control/queue_status.json")["state"]
        if state == "failed":
            raise RuntimeError(state)
        if state == "complete":
            break
        time.sleep(20)
    report(root, checked, a.check)
