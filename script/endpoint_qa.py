"""Paired answer controls conditional on an early localization gain in both cohorts."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_tail_endpoint import DESIGN as PRIOR
from script.read_suffix_qa import PHASES, from_rows, prepare_parts, read, reader
from script.report_suffix_qa import compare_arms, verify_readouts
from script_core.tail_endpoint import readout

DESIGN = "c94b86b1bf328fb4319b8c4574631d85e058064ae793c05738b408fa9922a13a"
METHODS = ("global", "endpoint", "left")
ARMS = tuple(p + "_" + a for p in PHASES for a in METHODS)


def construct(root):
    assert reader.sha(root / "design.json") == DESIGN
    plan = read(root / "design.json")
    src = ROOT / plan["source"]
    assert reader.sha(src / "design.json") == PRIOR
    assert reader.sha(src / "snapshots.json") == plan["snapshot_sha"]
    spec = read(src / "design.json")
    q = ROOT / spec["snapshots"]
    assert reader.sha(q / "choices.jsonl") == spec["sha"]
    base = read(ROOT / read(q / "design.json")["banks"] / "design.json")
    labels = {r["uid"]: r for r in read(ROOT / base["labels"])["rows"]}
    rows = []
    with (q / "choices.jsonl").open() as f:
        for row, line in zip(read(src / "snapshots.json")["rows"], f, strict=True):
            v = json.loads(line)
            assert v["uid"] == row["uid"] and v["key"] == row["key"]
            if v["phase"] in ("R32", "M60"):
                continue
            t = np.array(v["times"])
            _, _, picks = readout(t // 1000, v["scores"])
            assert all(ids.tolist() == row["indices"][m] for m, ids in picks.items())
            assert row["delay"] == v["stop"] - labels[row["uid"]]["interval"][1]
            assert [i for i in picks["global"] if i < 160] == [
                i for i in picks["endpoint"] if i < 160
            ]
            v["ticks"] = {m: t[picks[m]].tolist() for m in METHODS}
            rows.append(
                {
                    k: v[k]
                    for k in (
                        "key",
                        "uid",
                        "w",
                        "group",
                        "part",
                        "phase",
                        "stop",
                        "hash",
                        "ticks",
                    )
                }
            )
    assert len(rows) == 1112
    return from_rows(base, rows, METHODS)


def summarize(rows):
    effects = {}
    for a in ("global", "left"):
        for p in PHASES:
            effects[p + "_" + a] = {p + "_endpoint": 1, p + "_" + a: -1}
        effects["change_" + a] = {
            "early_endpoint": 1,
            "late_endpoint": -1,
            "early_" + a: -1,
            "late_" + a: 1,
        }
    s = {}
    for g in ("jitter", "fixed", "pilot", "replica"):
        sub = [
            r
            for r in rows
            if (r["group"] != "jitter" if g == "fixed" else r["group"] == g)
        ]
        s[g] = compare_arms(sub, True, ARMS, effects, "early_global")
    main = [s[g] for g in ("jitter", "fixed")]
    s["primary"] = all(v["passed"] for v in main)
    s["specific"] = s["primary"] and all(
        v["tests"]["early_left"]["ci_pp"][0] > 0
        and v["tests"]["early_left"]["video_sign_flip_p"] < 0.05
        for v in main
    )
    return s


def permitted(root):
    assert reader.sha(root / "design.json") == DESIGN
    d = read(ROOT / read(root / "design.json")["source"] / "report.json")
    assert d["complete"] and d["design"] == PRIOR
    assert d["primary"] == all(
        s["tests"]["global"]["ci"][0] > 0 and s["tests"]["global"]["p"] < 0.05
        for s in d["stats"].values()
    ) and set(d["stats"]) == {"jitter", "fixed"}
    return d["primary"]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "check", "permit", "report"])
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare_parts(root, *construct(root), DESIGN)
    elif a.cmd == "permit":
        print("eligible" if permitted(root) else "not_eligible")
    else:
        assert a.cmd == "check" or permitted(root)
        verify_readouts(
            root, a.cmd == "check", construct, DESIGN, ARMS, 1257, summarize
        )
