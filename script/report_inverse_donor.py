"""Pair actual inverse-donor scores with both archived arms, without tuning the rotation."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_equal_scale import validate
from script.report_mid_ties import choices, inference
from script.run_inverse_donor import DESIGN, archive, inputs, read, reader, write


def effects(own, forward, back):
    return {
        "direct": own,
        "forward": forward,
        "inverse": back,
        "forward_interaction": own - forward,
        "inverse_interaction": own - back,
        "donor_difference": back - forward,
        "twice_average_interaction": 2 * own - forward - back,
    }


def analyze(keys, rows, field):
    def delta(row):
        v = row[field]
        return (
            v["compact"] - v["mid"],
            v["donor_compact"] - v["donor64"],
            v["inv_compact"] - v["inv_mid"],
        )

    vals = np.array([delta(row) for row in rows], int)
    stats = {}
    for term, series in effects(*vals.T).items():
        r = inference(keys, series)
        if term.startswith("twice_"):
            for k in ("net", "pp", "equal_video_pp"):
                r[k] /= 2
            for k in ("ci", "leave_one_range", "equal_ci"):
                r[k] = [v / 2 for v in r[k]]
            term = term[6:]
        stats[term] = r
    return stats


def check(root):
    eq, jobs, banks, anchors = inputs(root)
    d = root / "32b"
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert read(d / "anchors.json") == anchors and read(d / "queries.json") == jobs
    prior = read(eq / "32b_report.json")["rows"]
    keys = {row["uid"]: row["key"] for row in prior}
    dup = 0
    for k, qs in jobs.items():
        path = d / "banks" / k
        assert path.resolve() == banks[k]
        slots, times, images = archive(path)
        assert len(times) == len(images) == slots and times == sorted(set(times))
        available = set(times)
        for name, q in qs.items():
            seq = next(iter(q["views"].values()))
            assert len(seq) == 16 and set(seq) <= available
            if "_video_" in k:
                arm, key = k.split("_video_", 1)
                assert keys[name.removeprefix(arm + "_")] == key
        if k.startswith("mid_video_") and len(qs) == 2:
            dup += 2
    print("checked", len(keys), "same donors", dup, flush=True)
    return prior, jobs, anchors, dup


def report(root, verified):
    prior, jobs, anchors, dup = verified
    f = root / "32b/shards/s0"
    assert (
        read(f / "progress.json")["completed"] == 2550
        and read(f / "gate.json")["delta"] == 0
    )
    for a, r in anchors.items():
        z = read(f / (r["uid"] + ".json"))
        validate(z, jobs[a + "_control"][r["uid"]])
        assert z["matched"]["raw"] == r["raw"]
    rows = []
    for row in prior:
        k, u = row["key"], row["uid"]
        r = {"key": k, "uid": u, "ok": row["ok"].copy(), "fp": row["fp"].copy()}
        for arm in ("mid", "compact"):
            uid = arm + "_" + u
            z = read(f / (uid + ".json"))
            validate(z, jobs[arm + "_video_" + k][uid])
            v = z["inverse"]
            scores = choices(v["raw"], v["projected"], row["gold"])
            r["ok"]["inv_" + arm] = int(scores[0])
            r["fp"]["inv_" + arm] = int(scores[-1])
        rows.append(r)
    keys = [r["key"] for r in rows]
    assert len(keys) == 1274 and len(set(keys)) == 83
    stats = {field: analyze(keys, rows, field) for field in ("ok", "fp")}
    assert stats["ok"]["direct"]["net"] == 27 and stats["ok"]["forward"]["net"] == -34
    main = stats["ok"]["inverse_interaction"]
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "stats": stats,
            "rows": rows,
            "same_donors": dup,
            "passed": main["ci"][0] > 0 and main["p"] < 0.05,
        },
    )
    print(main, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    verified = check(root)
    if not a.check:
        while True:
            state = read(root / "32b/control/queue_status.json")["state"]
            if state == "complete":
                report(root, verified)
                break
            if state == "failed":
                raise RuntimeError(state)
            time.sleep(20)
