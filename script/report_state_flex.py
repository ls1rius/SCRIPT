"""Evaluate the fixed and global policies with paired source-level uncertainty."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_state_pair_query import inference, score
from script.run_state_flex import (
    ARMS,
    DESIGN,
    Flex,
    read,
    reader,
    tasks,
    validate,
    write,
)


def compare(rows):
    keys = [r["video"] for r in rows]
    y = {a: np.array([r[a] for r in rows], int) for a in ("fixed", "learned", "motion")}
    ans = {
        "n": len(keys),
        "videos": len(set(keys)),
        "totals": {a: int(v.sum()) for a, v in y.items()},
    }
    for a in ("fixed", "motion"):
        diff = y["learned"] - y[a]
        ans[a] = dict(
            inference(keys, diff),
            gain=int((diff > 0).sum()),
            loss=int((diff < 0).sum()),
        )
    return ans


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    old = ROOT / read(root / "design.json")["readout"]
    src, jobs, targets = tasks(old)
    d = root / "gpu"
    reader.clean.verify(d)
    out = d / "shards/s0"
    assert (
        read(d / "control/queue_status.json")["state"] == "complete"
        and read(out / "progress.json")["completed"] == 128
        and read(out / "gate.json")["repeat"]
    )
    assert jobs == read(d / "queries.json")
    meta = read(d / "protocol.json")
    starts = {}
    for k, info in meta["banks"].items():
        starts[k] = {}
        for arm in ARMS:
            p = d / arm / k
            assert reader.sha(p) == info[arm]
            starts[k][arm] = [
                validate(a) for a, b in Flex.restore(p.read_bytes()).read()
            ]
            assert len(starts[k][arm]) == 30
    blocks = {
        a: float(np.mean([len({t // 18 for t in v[a]}) for v in starts.values()]))
        for a in ARMS
    }
    events = []
    for r in read(src / "report.json")["rows"]:
        k, p = r["clip"], r["pnr"]
        row = {
            "video": r["video"],
            "clip": k,
            "pnr": p,
            "fixed": r["hits"]["learned"] // 15,
        }
        for a in ARMS:
            row[a] = int(any(10 * t < p <= 10 * t + 30 for t in starts[k][a]))
        events.append(row)
    records = {k: read(out / (k + ".json")) for k in jobs}
    rows = []
    for r in read(old / "report.json")["rows"]:
        k, n = r["clip"], r["noun"]
        z = records[k]
        assert z["nouns"] == list(jobs[k])
        row = {key: r[key] for key in ("clip", "video", "noun", "count", "same")}
        row["fixed"] = r["learned"]
        for a in ARMS:
            result = z["result"][a]
            assert result["starts"] == starts[k][a]
            row[a] = score(
                starts[k][a],
                result["scores"],
                sorted(targets[k][n]),
                z["nouns"].index(n),
                [],
            )
        rows.append(row)

    def metric(selection, key="8"):
        return compare(
            [
                {"video": r["video"], **{a: r[a][key] for a in ("fixed", *ARMS)}}
                for r in selection
            ]
        )

    stats = {
        "events": compare(events),
        "query": metric(rows),
        "bank": metric(rows, "30"),
        "single": metric([r for r in rows if r["count"] == 1]),
        "repeat": metric([r for r in rows if r["count"] > 1]),
        "uid": metric([r for r in rows if r["same"]], "uid"),
    }
    assert (
        stats["events"]["totals"]["fixed"] == 936
        and stats["query"]["totals"]["fixed"] == 201
    )
    passed = all(
        stats[q]["fixed"]["ci"][0] > 0 and stats[q]["fixed"]["p"] < 0.05
        for q in ("events", "query")
    )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "passed": passed,
            "stats": stats,
            "blocks": blocks,
            "events": events,
            "rows": rows,
        },
    )
    print("passed", passed, blocks, stats["events"]["fixed"], stats["query"]["fixed"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    report(p.parse_args().out.resolve())
