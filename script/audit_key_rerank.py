"""Replay a two-stage readout and measure the losses before and after filtering."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fit_slot_rank import contrast, read, reader, write
from script_core.capacity_curve import rotate
from script_core.key_rerank import controls, expected
from script_core.packet_key8 import Key8

DESIGN = "781d7ffda33a4575771a3bbe14c53102398e9672a0ee1a50c4411965662f2027"


def select_all(src):
    reader.clean.verify(src)
    d = src / "shards/s0"
    builds = read(d / "builds.json")
    output = {}
    for k, qs in read(src / "queries.json").items():
        z = read(d / (k + ".json"))
        f = d / (k + ".key8")
        assert reader.sha(f) == builds[k]["sha"] and f.stat().st_size == 1048516
        t = Key8.restore(f.read_bytes()).times()
        assert z["times"] == t == sorted(set(t)) and z["uids"] == list(qs)
        donors = rotate(k, list(qs))
        own = {
            u: controls(a, b)
            for u, a, b in zip(qs, z["key8"], z["rescan4693"], strict=True)
        }
        for u in qs:
            assert u not in output and u != donors[u]
            assignments = {
                **own[u],
                **{"other_" + m: x for m, x in own[donors[u]].items()},
            }
            assert all(
                len(v) == len(set(v)) == (32 if m.endswith("short") else 16)
                for m, v in assignments.items()
            )
            assert set(assignments["refined"]) <= set(assignments["short"])
            output[u] = {
                "key": k,
                "donor": donors[u],
                "times": {m: [t[j] for j in v] for m, v in assignments.items()},
            }
    assert len(output) == 1274
    return output


def evaluate(picks, labels):
    rows = []
    for u, q in picks.items():
        g = labels[u]
        assert g["video"] == q["key"]
        if not g["bounds"]:
            continue
        a, b = g["bounds"]
        hits = {m: sum(a <= t < b for t in v) for m, v in q["times"].items()}
        ok = {m: int(n > 0) for m, n in hits.items()}
        assert max(ok["refined"], ok["key"]) <= ok["short"]
        rows.append(
            {
                "uid": u,
                "key": q["key"],
                "ok": ok,
                "random": expected(hits["short"]),
                "short": 1 <= b - a <= 60,
            }
        )
    return rows


def report(rows):
    totals = {m: sum(r["ok"][m] for r in rows) for m in rows[0]["ok"]}
    joint = {}
    for r in rows:
        h = r["ok"]
        tag = str(h["key"]) + str(h["low"])
        value = joint.setdefault(tag, Counter())
        value["n"] += 1
        value.update(
            {k: h[k] for k in ["short", "refined", "alternate", "blend", "low32"]}
        )
    tests = {}
    for m in ("key", "low", "blend", "alternate", "low32"):
        tests[m] = contrast(rows, {"refined": 1, m: -1})
        tests[m + "_interaction"] = contrast(
            rows, {"refined": 1, "other_refined": -1, m: -1, "other_" + m: 1}
        )
    return {
        "n": len(rows),
        "random": sum(r["random"] for r in rows),
        "counts": totals,
        "joint": joint,
        "tests": tests,
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    assert reader.sha(src / "retrieval_audit.json") == spec["audit"]
    data = select_all(src)
    write(root / "readout.json", data)
    labels = {}
    for d in sorted(Path(read(src / "protocol.json")["source"]).glob("part-*")):
        reader.clean.verify(d)
        labels.update(read(d / "evaluation.json"))
    assert data.keys() == labels.keys()
    rows = evaluate(data, labels)
    metrics = read(src / "retrieval_audit.json")["metrics"]
    stats = {"all": report(rows), "short": report([r for r in rows if r["short"]])}
    assert stats["all"]["n"] == 1262 and stats["short"]["n"] == 900
    for k, ref in [("key", "key8"), ("low", "rescan4693")]:
        assert stats["short"]["counts"][k] == metrics[ref]["short_hits"]
    go = all(
        t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05
        for t in (stats["short"]["tests"][z] for z in ("key", "low"))
    )
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "complete": True,
            "run_qa": go,
            "stats": stats,
            "rows": rows,
        },
    )
    print(stats["short"]["counts"], stats["short"]["joint"], go)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
