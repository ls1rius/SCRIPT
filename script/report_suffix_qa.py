"""Compare early/late answers on exact same source questions, clustered by video."""

import argparse
import sys
import time
from pathlib import Path

from scipy.special import log_softmax

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_suffix_qa import DESIGN, METHODS, PHASES, construct, read, reader
from script.report_cell_capacity import compare_arms, tied, write

ARMS = tuple(p + "_" + a for p in PHASES for a in METHODS)
EFFECTS = {
    p + "_" + a: {p + "_suffix": 1, p + "_" + a: -1}
    for p in PHASES
    for a in METHODS
    if a != "suffix"
}
for method in METHODS:
    if method != "suffix":
        EFFECTS["change_" + method] = {
            "early_suffix": 1,
            "early_" + method: -1,
            "late_suffix": -1,
            "late_" + method: 1,
        }


def outcomes(raw, gold, arms=ARMS):
    assert set(raw) == set(arms)
    tops = {k: tied(v) for k, v in raw.items()}
    return {
        "gold": gold,
        "ok": {k: int(min(v) == gold) for k, v in tops.items()},
        "tops": tops,
        "logp": {k: float(log_softmax(v)[gold]) for k, v in raw.items()},
        "margin": {k: v[gold] - max(v[:gold] + v[gold + 1 :]) for k, v in raw.items()},
    }


def summarize(rows):
    result = {}
    for name in ("jitter", "fixed", "pilot", "replica"):
        group = [
            r
            for r in rows
            if (r["group"] != "jitter" if name == "fixed" else r["group"] == name)
        ]
        result[name] = compare_arms(group, True, ARMS, EFFECTS, "early_full")
    main = [result[g] for g in ("jitter", "fixed")]
    result["primary"] = all(d["passed"] for d in main)
    result["specific"] = result["primary"] and all(
        d["tests"][a]["ci_pp"][0] > 0 and d["tests"][a]["video_sign_flip_p"] < 0.05
        for d in main
        for a in ("early_coordinate", "early_anchor")
    )
    return result


def run(root, verify_only):
    return verify_readouts(root, verify_only, construct, DESIGN, ARMS, 2930, summarize)


def verify_readouts(
    root, verify_only, build, design, arms, expected_calls, summarize_fn
):
    parts, tasks, imgs, info, src = build(root)
    assert info == read(root / "details.json")
    archive = Path(read(src / "protocol.json")["key8"])
    labels = {}
    for part in archive.glob("part-*"):
        reader.clean.verify(part)
        old = Path(read(part / "protocol.json")["old"])
        reader.clean.verify(old)
        labels.update(read(old / "evaluation.json"))
    rows = []
    gates = []
    calls = 0
    for i, ks in enumerate(parts):
        out = root / f"part-{i}"
        reader.clean.verify(out)
        cfg = read(out / "protocol.json")
        assert cfg["model"] == str(reader.MODEL_7B) and not cfg.get("untimed_arms")
        assert reader.sha(out / "design.json") == design
        assert read(out / "cases.json") == {k: tasks[k] for k in ks}
        folder = out / "shards/s0"
        if not verify_only:
            assert read(out / "control/queue_status.json")["state"] == "complete"
            gate = read(folder / "gate.json")
            assert gate["delta"] <= 0.05
            gates.append(gate)
        count = 0
        for k in ks:
            assert imgs[k] == {
                p.name: p.read_bytes() for p in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                assert labels[u]["video"] == info[u]["key"] == k
                gold = "ABCD".index(labels[u]["answer"])
                count += len({tuple(v) for v in q["selections"].values()})
                if not verify_only:
                    scores = read(folder / (u + ".json"))
                    assert set(scores) == set(q["selections"])
                raw = {}
                seen = {}
                for phase, p in info[u]["phases"].items():
                    assert p["ok"] == int(min(tied(p["raw"])) == gold)
                    for a, seq in p["times"].items():
                        tag = phase + "_" + a
                        assert seq[-1] < p["stop"]
                        if seq == p["times"]["global"]:
                            assert tag not in q["selections"]
                            v = p["raw"]
                        else:
                            assert q["selections"][tag] == seq
                            if verify_only:
                                continue
                            x = scores[tag]
                            assert (
                                x["times"] == seq
                                and x["image_tokens"] == 1344
                                and not x.get("untimed")
                            )
                            v = x["raw"]
                        assert v == seen.setdefault(tuple(seq), v)
                        raw[tag] = v
                if not verify_only:
                    rows.append(
                        {
                            "key": k,
                            "uid": u,
                            "group": info[u]["group"],
                            **outcomes(raw, gold, arms),
                        }
                    )
        assert count == cfg["calls"] and cfg["questions"] == sum(
            len(tasks[k]) for k in ks
        )
        if not verify_only:
            progress = read(folder / "progress.json")
            assert (
                count == progress["calls"] and progress["completed"] == cfg["questions"]
            )
        calls += count
    assert calls == expected_calls
    if verify_only:
        print("Input checks passed", calls)
        return
    assert len(rows) == len({r["uid"] for r in rows}) == 556
    s = summarize_fn(rows)
    assert [s[g]["n"] for g in ("pilot", "replica", "jitter")] == [111, 164, 281]
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "design": design,
            "stats": s,
            "rows": rows,
            "calls": calls,
            "gates": gates,
        },
    )
    print(s["primary"], s["specific"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", choices=["check", "report", "watch"], default="report")
    a = p.parse_args()
    root = a.out.resolve()
    if a.mode == "watch":
        while True:
            files = [root / f"part-{i}" / "control/queue_status.json" for i in range(2)]
            state = [read(f)["state"] if f.exists() else "waiting" for f in files]
            if "failed" in state:
                raise RuntimeError(state)
            if state == ["complete", "complete"]:
                break
            time.sleep(15)
    run(root, a.mode == "check")
