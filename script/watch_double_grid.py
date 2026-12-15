"""Publish live progress, then aggregate the paired QA shards once."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_double_grid import read, reader, report


def watch(root):
    status = root / "STATUS.md"
    while True:
        lines = [
            "# 1 MiB 容量与画质对照",
            "",
            reader.now(),
            "",
            "83 段缓存已建好。[时间定位结果](localization.json)",
            "",
            "| 问答分片 | GPU | 工作进程 | 状态 | 已完成 | 回放分数最大差 |",
            "|---|---|---|---|---:|---:|",
        ]
        states = []
        total = 0
        for i in range(4):
            out = root / f"qa-{i}"
            s = read(out / "control/queue_status.json")
            states.append(s["state"])
            d = out / "shards/s0"
            done = (
                read(d / "progress.json")["completed"]
                if (d / "progress.json").exists()
                else 0
            )
            total += done
            count = read(out / "protocol.json")["questions"]
            diff = read(d / "gate.json")["delta"] if (d / "gate.json").exists() else "—"
            gpu = ",".join(str(g["index"]) for g in s.get("gpus", []))
            lines.append(
                f"| {i} | {gpu} | {s.get('worker_pid', '—')} | {s['state']} | {done}/{count} | {diff} |"
            )
        lines.extend(["", f"已完成 {total}/1096 题，每道题各评估两组压缩画面。"])
        complete = states == ["complete"] * 4
        if complete:
            if not (root / "report.json").exists():
                report(root)
            r = read(root / "report.json")["all"]
            lines.extend(
                [
                    "",
                    "[完整配对报告](report.json)",
                    "",
                    f"原 192 张、压缩 192 张、压缩 384 张分别答对 {r['totals']['base']}、{r['totals']['low192']}、{r['totals']['low384']} 题。",
                ]
            )
        tmp = status.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(status)
        if complete or "failed" in states:
            return
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    watch(p.parse_args().out.resolve())
