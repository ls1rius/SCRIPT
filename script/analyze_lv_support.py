"""Attribute localization losses to sampling, block retention, representative and ranking."""

from pathlib import Path
import sys, json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_context import (
    inputs,
    reader,
    read,
    write,
    Context,
    COUNT,
    ROOM,
    HEADER,
)
from script_core.online_retention import spread


def main(root):
    local, dense, _ = inputs(root)
    cfg = read(dense / "design.json")
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    refs = {r["uid"]: r for r in read(root / "report.json")["rows"]}
    prior = {r["uid"]: r for r in read(local / "report.json")["rows"]}
    rows = []
    slack = []
    for k, v in read(root / "metrics.json").items():
        p = root / "states" / k
        assert reader.sha(p) == v["sha"]
        obj = Context.restore(p.read_bytes())
        ids = np.array(sorted(obj.images.info(i)[0] for i in range(COUNT)))
        assert np.all(ids % 8 == 0)
        slack.append(
            sum(
                ROOM - 8 - HEADER.unpack_from(obj.images.payload(i))[1]
                for i in range(COUNT)
            )
        )
        ms = obj.records()["ms"]
        assert len(ms) == v["n"]
        ts = ms.astype(float) / 1000
        plans = {n: ts[spread(len(ts), n)] for n in (152, 256, 384, 512, 768)}
        assert np.array_equal(plans[152], ts[ids])
        for uid, r in refs.items():
            if r["key"] != k:
                continue
            lo, hi = labels[uid]
            hits = np.flatnonzero((lo <= ts) & (ts < hi))
            blocks = np.unique(hits // 8)
            live = np.intersect1d(blocks, ids // 8)
            stored = prior[uid]["F_stored"]
            cap = {str(n): int(np.any((lo <= t) & (t < hi))) for n, t in plans.items()}
            assert stored == cap["152"] and r["H"] <= stored <= bool(len(live))
            reason = (
                "absent"
                if not len(hits)
                else (
                    "block"
                    if not len(live)
                    else (
                        "representative"
                        if not stored
                        else "ranking" if not r["H"] else "hit"
                    )
                )
            )
            rows.append(
                dict(
                    uid=uid,
                    key=k,
                    duration=hi - lo,
                    blocks=len(blocks),
                    reason=reason,
                    cap=cap,
                )
            )
    assert len(rows) == 1089
    groups = {}
    for name, data in [
        ("all", rows),
        ("short", [r for r in rows if r["duration"] <= 8]),
        ("long", [r for r in rows if r["duration"] > 8]),
    ]:
        groups[name] = dict(
            n=len(data),
            stages={
                k: sum(r["reason"] == k for r in data)
                for k in ["absent", "block", "representative", "ranking", "hit"]
            },
            ceilings={k: sum(r["cap"][k] for r in data) for k in rows[0]["cap"]},
        )
    stats = dict(
        exploratory=True,
        groups=groups,
        slack=np.percentile(slack, [0, 50, 100]).tolist(),
    )
    print(stats)
    write(root / "support.json", dict(**stats, rows=rows))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
