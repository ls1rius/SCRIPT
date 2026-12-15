"""Test minimum coverage constraints without inspecting evaluation intervals at selection."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_diverse_read import contrast, lv_labels, read, reader, write
from script_core.hit_certificate import covers, fill, protect

DESIGN = "346d8b1f84973e2c2aaea2ac6694c4ced1c8fa25e81a9fcbbebe4314b50d2b4f"
WIDTHS = (1, 2, 4, 8, 16)


def plan(q):
    raw = q["ranks"]["raw"][:16]
    hybrid = q["ranks"]["hybrid"][:16]
    assert len(q["times"]) == 192 and sorted(set(q["times"])) == q["times"]
    plans = {}
    for m in WIDTHS:
        anchors = protect(raw, 192, m)
        chosen = fill(anchors, hybrid, 16)
        assert covers(raw, anchors, 192, m) and covers(raw, chosen, 192, m)
        plans[str(m)] = {
            "anchors": anchors,
            "protected": chosen,
            "rank": fill(raw[: len(anchors)], hybrid, 16),
        }
    assert plans["1"]["protected"] == sorted(raw)
    return plans


def summarize(rows):
    tests = {
        m: contrast(rows, {"protected": 1, m: -1}) for m in ("raw", "hybrid", "rank")
    }
    totals = {m: sum(r["ok"][m] for r in rows) for m in rows[0]["ok"]}
    return {
        "n": len(rows),
        "totals": totals,
        "tests": tests,
        "mean_anchors": sum(r["anchors"] for r in rows) / len(rows),
        "mean_changes": sum(r["changes"] for r in rows) / len(rows),
        "anchors": dict(Counter(r["anchors"] for r in rows)),
    }


def evaluate(qs, select, labels, old):
    rows = {str(m): [] for m in WIDTHS}
    baseline = {r["uid"]: r["ok"] for r in old["rows"]}
    for u, plans in select.items():
        if u not in labels:
            continue
        q = qs[u]
        g = labels[u]
        assert g["clip"] == q["clip"]
        mark = {i for i, t in enumerate(q["times"]) if g["lo"] <= t < g["hi"]}
        assert not mark or max(mark) - min(mark) + 1 == len(mark)
        for m, z in plans.items():
            lists = {k: q["ranks"][k][:16] for k in ("raw", "hybrid")}
            lists.update({k: z[k] for k in ("protected", "rank")})
            assert all(len(v) == len(set(v)) == 16 for v in lists.values())
            ok = {k: int(bool(mark.intersection(v))) for k, v in lists.items()}
            assert all(ok[k] == baseline[u][k] for k in ("raw", "hybrid"))
            if len(mark) >= int(m):
                assert ok["protected"] >= ok["raw"]
            rows[m].append(
                {
                    "uid": u,
                    "key": g["video"],
                    "ok": ok,
                    "targets": len(mark),
                    "anchors": len(z["anchors"]),
                    "changes": len(set(lists["raw"]) - set(z["protected"])),
                }
            )
    assert all(len(v) == len(baseline) for v in rows.values())
    groups = {}
    for tag, fn in [
        ("zero", lambda n: n == 0),
        ("one", lambda n: n == 1),
        ("two_three", lambda n: 2 <= n <= 3),
        ("four_plus", lambda n: n >= 4),
    ]:
        group = [r for r in rows["4"] if fn(r["targets"])]
        groups[tag] = summarize(group)
    return {
        "stats": {k: summarize(v) for k, v in rows.items()},
        "groups": groups,
        "rows": rows["4"],
    }


def run(root):
    assert reader.sha(root / "design.json") == DESIGN
    config = read(root / "design.json")
    src = ROOT / config["base"]
    assert reader.sha(src / "report.json") == config["base_sha"]
    spec = read(src / "design.json")
    streams = {}
    for name in ("nlq", "lv"):
        q = read(src / f"{name}_readouts.json")
        picks = {u: plan(v) for u, v in q.items()}
        write(root / f"{name}_selections.json", picks)
        streams[name] = (q, picks)
    result = {}
    for name, (q, picks) in streams.items():
        if name == "nlq":
            val = ROOT / spec["val"]
            labels = {
                g["id"]: g
                for g in read(
                    ROOT / read(val / "design.json")["input"] / "matches.json"
                )["val"]
            }
        else:
            labels = lv_labels(ROOT / spec["lv"])
        result[name] = evaluate(q, picks, labels, read(src / "report.json")[name])
        print(name, result[name]["stats"]["4"], flush=True)
    tests = [r["stats"]["4"]["tests"]["raw"] for r in result.values()]
    qa = all(y["ci_pp"][0] > 0 and y["video_sign_flip_p"] < 0.05 for y in tests)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "run_qa": qa,
            **result,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
