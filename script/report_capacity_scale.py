"""Check presentation identity, clustered contrasts and tie sensitivity."""

import argparse
import itertools
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_reference_mask import contrast
from script.run_capacity_scale import ARMS, collect, read, reader, tied, write
from script.run_equal_ties import choose


def summarize(rows):
    totals = {a: sum(r["ok"][a] for r in rows) for a in rows[0]["ok"]}
    tests = {}
    for a in ARMS[1:]:
        effects = [
            sum(
                int(next(i for i in perm if i in r["top"][k]) == r["gold"]) * w
                for r in rows
                for k, w in (("matched", 1), (a, -1))
            )
            for perm in itertools.permutations(range(4))
        ]
        primary = contrast(rows, {"matched": 1, a: -1})
        assert primary["net"] == effects[0]
        tests[a] = {
            "primary": primary,
            "projected": contrast(rows, {"matched_fp": 1, a + "_fp": -1}),
            "scale_interaction": contrast(
                rows, {"matched": 1, a: -1, "matched_7": -1, a + "_7": 1}
            ),
            "min_net": min(effects),
            "max_net": max(effects),
            "positive": sum(v > 0 for v in effects),
        }
    return {
        "n": len(rows),
        "totals": totals,
        "tests": tests,
        "passes_both": all(
            tests[a]["primary"]["ci_pp"][0] > 0
            and tests[a]["primary"]["video_sign_flip_p"] < 0.05
            for a in ("small", "rotated")
        ),
    }


def report(root):
    data, sources = collect(root)
    rows = []
    mismatch = 0
    for j in range(2):
        d = root / f"qa-{j}"
        reader.clean.verify(d)
        assert read(d / "control/queue_status.json")["state"] == "complete"
        folder = d / "shards/s0"
        assert read(folder / "gate.json")["delta"] <= 0.05
        queries = read(d / "queries.json")
        assert read(folder / "progress.json")["completed"] == sum(
            map(len, queries.values())
        )
        for key, qs in queries.items():
            s, m = sources[key]
            assert (
                qs == data[key]
                and (d / "banks" / key).resolve()
                == (s / "states" / key / "compressed.bin").resolve()
            )
            labels = read(s / "evaluation.json")
            assert labels == read(m / "evaluation.json")
            for u, q in qs.items():
                assert labels[u]["video"] == key
                y = "ABCD".index(labels[u]["answer"])
                name = u + ".json"
                z = read(folder / name)
                old = {**read(m / "shards/s0" / name), **read(s / "shards/s0" / name)}
                assert list(z) == list(ARMS)
                top = {}
                ok = {}
                for k, x in z.items():
                    ref = old["natural" if k == "matched" else k]
                    assert (
                        ref["untimed"]
                        and x["presentation"] == q["views"][k] == ref["presentation"]
                    )
                    assert (
                        x["image_tokens"] == ref["image_tokens"] == 1344
                        and x["tokens"] == ref["tokens"]
                    )
                    t = tied(x["raw"])
                    assert t == tied(x["original"])
                    mismatch += int(x["roundtrip"] != x["original"])
                    top[k] = t
                    ok[k] = int(min(t) == y)
                    ok[k + "_fp"] = int(choose(x["raw"], x["projected"]) == y)
                    ok[k + "_7"] = int(np.argmax(ref["raw"]) == y)
                rows.append({"uid": u, "key": key, "gold": y, "top": top, "ok": ok})
    assert len(rows) == len({r["uid"] for r in rows}) == 1274
    result = summarize(rows)
    assert [result["totals"][a + "_7"] for a in ARMS] == [528, 449, 449, 540]
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "all": result,
            "complete": True,
            "roundtrip_differences": mismatch,
            "rows": rows,
        },
    )
    print(result)


def watch(root):
    while True:
        lines = [
            "# LVBench 同输入 32B 容量复核",
            "",
            reader.now(),
            "",
            "每题比较按题读取、16 槽、同片错配与中间反序。每组 16 张图，无时间标签。",
            "",
            "| 分片 | GPU | 进程 | 状态 | 已完成 | 重测分数最大差 |",
            "|---|---|---|---|---:|---:|",
        ]
        states = []
        done = 0
        for j in range(2):
            d = root / f"qa-{j}"
            f = d / "shards/s0"
            p = d / "control/queue_status.json"
            s = read(p) if p.exists() else {"state": "等待画质复核上卡"}
            planned = read(d / "protocol.json")["questions"]
            n = (
                read(f / "progress.json")["completed"]
                if (f / "progress.json").exists()
                else 0
            )
            diff = read(f / "gate.json")["delta"] if (f / "gate.json").exists() else "—"
            gpu = ",".join(str(v["index"]) for v in s.get("gpus", []))
            done += n
            states.append(s["state"])
            lines.append(
                f"| {j} | {gpu} | {s.get('worker_pid', '—')} | {s['state']} | {n}/{planned} | {diff} |"
            )
        lines.extend(["", f"共完成 {done}/1274 题。"])
        complete = states == ["complete"] * 2
        if complete:
            if not (root / "report.json").exists():
                report(root)
            lines.extend(["", "[完整结果](report.json)"])
        tmp = root / "status.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(root / "STATUS.md")
        if complete or "failed" in states:
            return
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    (watch if a.watch else report)(a.out.resolve())
