"""Rebuild all inputs and score the eight paired conditions after the three readers finish."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter_swap import DESIGN, HIDDEN, build, read, reader, write
from script.report_jitter import evidence, stats, supported, tied


def summarize(rows):
    tests = {}
    both = {}
    for a, sign in [("U", -1), ("T", 1)]:
        terms = {a + str(i): c for i, c in enumerate((1, -1, -1, 1))}
        tests[a] = stats(rows, terms)
        both.update({k: v * sign for k, v in terms.items()})
        for i, name in [(0, "boundary"), (2, "control")]:
            x, y = a + str(i), a + str(i + 1)
            z = stats(rows, {x: 1, y: -1})
            z["changed"] = sum(r["pred"][x] != r["pred"][y] for r in rows)
            z["gain"] = sum(r["ok"][x] > r["ok"][y] for r in rows)
            z["loss"] = sum(r["ok"][x] < r["ok"][y] for r in rows)
            tests[a + "_" + name] = z
    tests["display"] = stats(rows, both)
    return {
        "primary_supported": supported(tests["U"]["ok"]),
        "tests": tests,
        "correct": {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]},
        "distinct": [sum(r["mae"][i] > 0 for r in rows) for i in range(2)],
        "mean_mae": np.mean([r["mae"] for r in rows], axis=0).tolist(),
    }


def report(root):
    assert reader.sha(root / "design.json") == DESIGN
    base = (ROOT / read(root / "design.json")["source"]).resolve()
    parts, tasks, imgs, meta, gold, _ = build(base)
    assert read(root / "meta.json") == meta
    rows = []
    for i, keys in enumerate(parts):
        out = root / f"part-{i}"
        reader.clean.verify(out)
        assert reader.sha(out / "design.json") == DESIGN
        assert read(out / "control/queue_status.json")["state"] == "complete"
        assert read(out / "protocol.json")["untimed_arms"] == HIDDEN
        assert read(out / "cases.json") == {k: tasks[k] for k in keys}
        d = out / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        assert read(d / "progress.json")["calls"] == 8 * sum(
            len(tasks[k]) for k in keys
        )
        for k in keys:
            assert imgs[k] == {
                f.name: f.read_bytes() for f in (out / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                res = read(d / (u + ".json"))
                assert len(res) == 8 and set(res) == set(q["selections"])
                assert len({res[a]["tokens"] for a in HIDDEN}) == 1
                r = {
                    **meta[u],
                    "uid": u,
                    "answer": gold[u]["answer"],
                    "ok": {},
                    "pred": {},
                    "ties": {},
                    "credit": {},
                    "prob": {},
                }
                for a, v in res.items():
                    assert v["times"] == q["selections"][a] and v["untimed"] == (
                        a in HIDDEN
                    )
                    assert v["image_tokens"] == 1344 and np.isfinite(v["raw"]).all()
                    z = evidence(v["raw"], r["answer"])
                    r["ok"][a] = z["accuracy"]
                    r["ties"][a] = tied(v["raw"])
                    for f in ("pred", "prob", "credit"):
                        r[f][a] = z[f]
                for j in (0, 2):
                    if r["mae"][j // 2] == 0:
                        assert res[f"U{j}"]["raw"] == res[f"U{j + 1}"]["raw"]
                rows.append(r)
    assert len(rows) == len({r["uid"] for r in rows}) == 255
    result = summarize(rows)
    write(
        root / "report.json",
        {
            "complete": True,
            "at": reader.now(),
            "n": len(rows),
            "videos": len(tasks),
            "calls": 8 * len(rows),
            **result,
            "rows": rows,
        },
    )
    print(result["correct"], result["tests"]["U"]["ok"], flush=True)


def watch(root):
    parts = sorted(root.glob("part-*"))
    assert len(parts) == 3
    while True:
        lines = [
            "# 单帧替换诊断",
            "",
            reader.now(),
            "",
            "| 分片 | 租约与执行 | 已核算问题 | 模型调用 |",
            "|---|---|---:|---:|",
        ]
        states = []
        for out in parts:
            state = read(out / "control/queue_status.json")["state"]
            states.append(state)
            path = out / "shards/s0/progress.json"
            p = read(path) if path.exists() else {}
            lines.append(
                f"| [{out.name}]({out.name}/control/queue_status.json) | {state} | {p.get('completed', 0)}/85 | {p.get('calls', 0)}/680 |"
            )
        if states == ["complete"] * 3:
            report(root)
            lines.extend(["", "[已核对输入并生成报告](report.json)"])
        tmp = root / "STATUS.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(root / "STATUS.md")
        if (root / "report.json").exists() or "failed" in states:
            return
        time.sleep(12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    (watch if a.watch else report)(a.out.resolve())
