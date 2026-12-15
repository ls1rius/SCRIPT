"""Check the two new 64-slot views and measure pre-specified paired effects."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_reference_mask import contrast
from script.report_suffix_qa import compare_arms, outcomes
from script.run_mid_capacity import DESIGN, LEASE, NEW, joined, read, reader, write

ARMS = ("small", "mid", "matched", "donor64", "rotated")
EFFECTS = {
    "late": {"matched": 1, "mid": -1},
    "interaction": {"matched": 1, "rotated": -1, "mid": -1, "donor64": 1},
    "early": {"mid": 1, "small": -1},
    "pair64": {"mid": 1, "donor64": -1},
    "pair192": {"matched": 1, "rotated": -1},
    "curvature": {"mid": 2, "small": -1, "matched": -1},
}


def identities(x):
    assert x["interaction"] == x["pair192"] - x["pair64"]
    assert x["curvature"] == x["early"] - x["late"]


def summarize(rows):
    result = compare_arms(rows, True, ARMS, EFFECTS, "late", identities)
    t = result["tests"]["interaction"]
    result["both"] = (
        result["passed"] and t["ci_pp"][0] > 0 and t["video_sign_flip_p"] < 0.05
    )
    return result


def analyze(root, mode):
    parts, links = joined(root)
    ref = ROOT / read(root / "design.json")["scale"]
    original = {r["uid"]: r for r in read(ref / "report.json")["rows"]}
    rows = []
    gates = []
    for i, (chunk, old) in enumerate(parts):
        d = root / f"{mode}-{i}"
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        assert (
            read(d / "queries.json") == chunk
            and reader.sha(d / "design.json") == DESIGN
        )
        model = reader.MODEL if mode == "32b" else reader.MODEL_7B
        assert read(d / "protocol.json")["model"] == str(model)
        f = d / "shards/s0"
        assert read(f / "progress.json")["completed"] == sum(map(len, chunk.values()))
        gate = read(f / "gate.json")
        assert gate["delta"] <= 0.05
        for k, qs in chunk.items():
            assert (d / "banks" / k).resolve() == (old / "banks" / k).resolve()
            for u, q in qs.items():
                name = u + ".json"
                if mode == "32b":
                    scores = read(old / "shards/s0" / name)
                else:
                    small, match = links[k]
                    scores = read(small / "shards/s0" / name)
                    scores["matched"] = read(match / "shards/s0" / name)["natural"]
                z = read(f / name)
                assert list(z) == list(q["views"])
                if "matched" in z:
                    assert u == gate["uid"]
                    delta = max(
                        abs(a - b)
                        for a, b in zip(
                            z["matched"]["raw"], scores["matched"]["raw"], strict=True
                        )
                    )
                    assert delta <= 0.05
                    gates.append({**gate, "reference_delta": delta})
                for m in NEW:
                    assert (
                        z[m]["presentation"] == q["views"][m]
                        and z[m]["image_tokens"] == 1344
                    )
                    assert z[m]["tokens"] == scores["matched"]["tokens"]
                    scores[m] = z[m]
                prior = original[u]
                assert k == prior["key"]
                summary = outcomes(
                    {m: scores[m]["raw"] for m in ARMS}, prior["gold"], ARMS
                )
                for m in ("small", "matched", "rotated"):
                    assert (
                        summary["ok"][m]
                        == prior["ok"][m + ("_7" if mode == "7b" else "")]
                    )
                rows.append({"uid": u, "key": k, **summary})
    assert len(gates) == 2 and len(rows) == len({r["uid"] for r in rows}) == 1274
    stats = summarize(rows)
    write(
        root / f"{mode}_report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "all": stats,
            "rows": rows,
            "gates": gates,
        },
    )
    print(mode, stats["totals"], stats["both"], flush=True)


def combined(root):
    src = {m: read(root / f"{m}_report.json") for m in LEASE}
    assert all(v["complete"] and v["design"] == DESIGN for v in src.values())
    rows = []
    for a, b in zip(src["7b"]["rows"], src["32b"]["rows"], strict=True):
        assert all(a[k] == b[k] for k in ("key", "uid", "gold"))
        rows.append({"key": a["key"], "ok": {m: b["ok"][m] - a["ok"][m] for m in ARMS}})
    tests = {k: contrast(rows, t) for k, t in EFFECTS.items()}
    identities({k: v["net"] for k, v in tests.items()})
    write(
        root / "report.json",
        {
            "complete": True,
            "design": DESIGN,
            "at": reader.now(),
            "by_reader": {m: s["all"] for m, s in src.items()},
            "interactions": tests,
        },
    )


def watch(root):
    remaining = set(LEASE)
    while remaining:
        for mode in sorted(remaining):
            status = [
                root / f"{mode}-{i}" / "control/queue_status.json" for i in range(2)
            ]
            states = [read(f)["state"] if f.exists() else "pending" for f in status]
            if "failed" in states:
                raise RuntimeError((mode, states))
            if states == ["complete", "complete"]:
                analyze(root, mode)
                remaining.remove(mode)
        if remaining:
            time.sleep(15)
    combined(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["watch", "7b", "32b", "both"], default="watch")
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if a.mode == "watch":
        watch(root)
    elif a.mode == "both":
        combined(root)
    else:
        analyze(root, a.mode)
