"""Check held scores and recent-context interventions, with clustered inference."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_mixed import DESIGN, construct, read, reader, write
from script.report_jitter import evidence, stats, tied


def tab(rows):
    tests = {}
    for a, b in [
        ("adaptive", "W32"),
        ("adaptive", "hard"),
        ("adaptive", "W8"),
        ("mix", "W32"),
        ("mix", "W8"),
    ]:
        terms = {a: 1, b: -1}
        tests[a + "_" + b] = stats(rows, terms)
    return {
        "n": len(rows),
        "switch": sum(r["switch"] for r in rows),
        "mean_overlap": float(np.mean([r["overlap"] for r in rows])),
        "tests": tests,
        **{
            f: {a: sum(r[f][a] for r in rows) for a in rows[0][f]}
            for f in ["ok", "hits", "credit"]
        },
    }


def report(root):
    parts, tasks, imgs, details, _, gold, base = construct(root)
    assert read(root / "details.json") == details
    prior = {r["uid"]: r for r in read(base / "report.json")["rows"]}
    gate = ROOT / read(root / "design.json")["gate"]
    routed = {(r["uid"], r["phase"]): r for r in read(gate / "report.json")["rows"]}
    outputs = {}
    calls = 0
    for i, keys in enumerate(parts):
        folder = root / f"part-{i}"
        reader.clean.verify(folder)
        assert (
            reader.sha(folder / "design.json") == DESIGN
            and read(folder / "control/queue_status.json")["state"] == "complete"
        )
        assert read(folder / "cases.json") == {k: tasks[k] for k in keys}
        d = folder / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        total = 0
        for k in keys:
            assert imgs[k] == {
                f.name: f.read_bytes() for f in (folder / "data" / k).iterdir()
            }
            for u, q in tasks[k].items():
                z = read(d / f"{u}.json")
                assert set(z) == set(q["selections"])
                total += len({tuple(v) for v in q["selections"].values()})
                outputs[u] = z
        assert (
            total
            == read(folder / "protocol.json")["calls"]
            == read(d / "progress.json")["calls"]
        )
        calls += total
    rows = []
    for u, group in details.items():
        lo, hi = gold[u]["bounds"]
        for p, x in group.items():
            old = read(base / x["part"] / "qa/shards/s0" / f"{u}.json")
            arm = old[x["reuse"]] if x["reuse"] else outputs[u][p]
            assert arm["times"] == x["times"] and len(set(arm["times"])) == 16
            previous = {a: old[p + "_" + a] for a in ["W8", "W32", "uniform"]}
            switch = x["switch"]
            r = {
                "key": x["key"],
                "uid": u,
                "phase": p,
                "answer": gold[u]["answer"],
                "switch": switch,
                "overlap": x["overlap"],
                "ok": {},
                "ties": {},
                "hits": {},
                "prob": {},
                "credit": {},
            }
            arms = {
                **previous,
                "mix": arm,
                "adaptive": arm if switch else previous["W32"],
                "hard": previous["uniform" if switch else "W32"],
            }
            assert (
                len(set(arm["times"]) & set(previous["W32"]["times"]))
                == x["overlap"]
                >= 8
            )
            for a, z in arms.items():
                assert z["image_tokens"] == 1344 and np.isfinite(z["raw"]).all()
                sc = evidence(z["raw"], r["answer"])
                r["ok"][a] = sc["accuracy"]
                r["ties"][a] = tied(z["raw"])
                r["hits"][a] = int(any(lo <= t < hi for t in z["times"]))
                for f in ["credit", "prob"]:
                    r[f][a] = sc[f]
                if a in previous:
                    for f in ["ok", "hits", "credit"]:
                        assert r[f][a] == prior[u][f][p + "_" + a]
            for f in ["ok", "hits", "credit"]:
                assert r[f]["hard"] == routed[u, p][f]["route"]
            rows.append(r)
    assert len(rows) == 843 and len({r["key"] for r in rows}) == 42
    result = {
        "at": reader.now(),
        "complete": True,
        "calls": calls,
        "all": tab(rows),
        "by_delay": {
            p: tab([r for r in rows if r["phase"] == p]) for p in ["R0", "R32", "R568"]
        },
        "by_switch": {
            str(v): tab([r for r in rows if r["switch"] == v]) for v in [True, False]
        },
        "rows": rows,
    }
    write(root / "report.json", result)
    print(result["all"]["ok"], result["all"]["tests"]["adaptive_W32"]["ok"])


def watch(root, summarize=report, title="全局检索加近期画面"):
    while True:
        states = []
        lines = [
            "# " + title,
            "",
            reader.now(),
            "",
            "| 分片 | 状态 | 完成题数 | 模型调用 |",
            "|---|---|---:|---:|",
        ]
        for part in sorted(root.glob("part-*")):
            status = part / "control/queue_status.json"
            prog = part / "shards/s0/progress.json"
            params = read(part / "protocol.json")
            s = read(status)["state"] if status.exists() else "等待上一轮"
            states.append(s)
            q = read(prog) if prog.exists() else {}
            lines.append(
                f"| {part.name} | {s} | {q.get('completed', 0)}/{params['questions']} | {q.get('calls', 0)}/{params['calls']} |"
            )
        if states == ["complete"] * 3:
            summarize(root)
            lines.extend(["", "[已核对全部输入和答题结果](report.json)"])
        path = root / "STATUS.tmp"
        path.write_text("\n".join(lines) + "\n")
        path.replace(root / "STATUS.md")
        if (root / "report.json").exists() or "failed" in states:
            return
        time.sleep(12)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    (watch if a.watch else report)(a.out.resolve())
