"""Fixed-delay replication with no fitted-video overlap for any decision."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_mix_cross import DESIGN, construct, read, reader, write
from script.report_mixed import evidence, stats, tied, watch


def analyze(rows):
    pairs = {}
    for a, b in [
        ("adaptive", "W32"),
        ("adaptive", "W8"),
        ("mix", "W32"),
        ("adaptive", "mix"),
    ]:
        z = stats(rows, {a: 1, b: -1})
        diff = Counter()
        for r in rows:
            diff[r["key"]] += r["ok"][a] - r["ok"][b]
        assert exact(list(diff.values())) == z["ok"]["video_sign_flip_p"]
        z["drop_one"] = [
            sum(diff.values()) - max(diff.values()),
            sum(diff.values()) - min(diff.values()),
        ]
        pairs[a + "_" + b] = z
    return {
        "n": len(rows),
        "switched": sum(r["switch"] for r in rows),
        "total": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "pairs": pairs,
    }


def report(root):
    parts, tasks, imgs, details, _, models, gold, old = construct(root)
    assert models == read(root / "models.json") and details == read(
        root / "details.json"
    )
    rows = []
    for i, keys in enumerate(parts):
        part = root / f"part-{i}"
        reader.clean.verify(part)
        assert (
            reader.sha(part / "design.json") == DESIGN
            and read(part / "control/queue_status.json")["state"] == "complete"
        )
        assert {k: tasks[k] for k in keys} == read(part / "cases.json")
        d = part / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        count = 0
        for k in keys:
            assert (
                k not in models[k]["train_keys"] and len(models[k]["train_keys"]) == 38
            )
            assert imgs[k] == {
                f.name: f.read_bytes() for f in (part / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                mix = read(d / f"{u}.json")
                assert set(mix) == set(q["selections"])
                for p, z in mix.items():
                    assert (
                        z["times"] == q["selections"][p]
                        and z["image_tokens"] == 1344
                        and np.isfinite(z["raw"]).all()
                    )
                    count += 1
                    item = details[u][p]
                    r = {
                        **item,
                        "uid": u,
                        "phase": p,
                        "ok": {},
                        "prob": {},
                        "age_prob": item["prob"],
                        "answer": gold[u]["answer"],
                        "ties": {},
                        "credit": {},
                    }
                    arms = {a: old[u][p + "_" + a] for a in ["W8", "W32"]}
                    arms.update(mix=z, adaptive=z if r["switch"] else arms["W32"])
                    for a, v in arms.items():
                        assert v["image_tokens"] == 1344 and len(v["times"]) == 16
                        s = evidence(v["raw"], r["answer"])
                        r["ok"][a] = s["accuracy"]
                        r["ties"][a] = tied(v["raw"])
                        for field in ["credit", "prob"]:
                            r[field][a] = s[field]
                    rows.append(r)
        assert (
            count
            == read(part / "protocol.json")["calls"]
            == read(d / "progress.json")["calls"]
        )
    assert len(rows) == len({(r["uid"], r["phase"]) for r in rows}) == 714
    assert len({r["key"] for r in rows}) == 39 and len({r["uid"] for r in rows}) == 275
    plan = read(root / "design.json")
    for i, src in enumerate(plan["sources"]):
        prev = read(ROOT / src / "report.json")
        ref = {r["uid"]: r for r in prev["rows"]}
        for r in rows:
            if r["source"] == i:
                for a in ["W8", "W32"]:
                    assert ref[r["uid"]]["ok"][r["phase"] + "_" + a] == r["ok"][a]
    allrows = analyze(rows)
    result = {
        "complete": True,
        "at": reader.now(),
        "all": allrows,
        "phases": {
            p: analyze([r for r in rows if r["phase"] == p])
            for p in ["E30", "M60", "L600"]
        },
        "sources": {
            str(i): analyze([r for r in rows if r["source"] == i]) for i in range(2)
        },
        "common": analyze([r for r in rows if r["phase"] != "M60"]),
        "switched": analyze([r for r in rows if r["switch"]]),
        "rows": rows,
    }
    write(root / "report.json", result)
    print(allrows["total"], allrows["pairs"]["adaptive_W32"]["ok"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    args = p.parse_args()
    root = args.out.resolve()
    if args.watch:
        watch(root, report)
    else:
        report(root)
