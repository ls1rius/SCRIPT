"""Publish live progress, then aggregate the paired QA shards once."""

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_webp_grid import read, reader, report


def watch(
    root,
    *,
    aggregate=report,
    shards=4,
    title="1 MiB 下的 WebP 对照",
    overview="83 段缓存已重建。[编码统计](hashes.json)",
    detail="每道题各评估两组压缩画面。",
    labels=(
        ("base", "原 192 张"),
        ("web192", "WebP 192 张"),
        ("web384", "WebP 384 张"),
    ),
    logs=("start.log",),
):
    status = root / "STATUS.md"
    while not all(
        (root / f"qa-{i}" / "control/queue_status.json").exists() for i in range(shards)
    ):
        n = (
            read(root / "progress.json")["completed"]
            if (root / "progress.json").exists()
            else 0
        )
        log = next(
            (
                name
                for name in logs
                if (root / name).exists() and "Traceback" in (root / name).read_text()
            ),
            None,
        )
        error = log is not None
        phase = f"构建中断，见 [日志]({log})" if error else "CPU 构建缓存"
        status.write_text(
            f"# {title}\n\n{reader.now()}\n\n{phase}，已完成 {n}/83 段视频。\n"
        )
        if error:
            return
        time.sleep(5)
    while True:
        lines = [
            f"# {title}",
            "",
            reader.now(),
            "",
            overview,
            "",
            "| 问答分片 | GPU | 工作进程 | 状态 | 已完成 | 回放分数最大差 |",
            "|---|---|---|---|---:|---:|",
        ]
        states = []
        total = 0
        for i in range(shards):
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
        lines.extend(["", f"已完成 {total}/1096 题，{detail}"])
        complete = states == ["complete"] * shards
        if complete:
            if not (root / "report.json").exists():
                aggregate(root)
            r = read(root / "report.json")["all"]
            lines.extend(
                [
                    "",
                    "[完整配对报告](report.json)",
                    "",
                    "、".join(f"{name}答对 {r['totals'][k]} 题" for k, name in labels)
                    + "。",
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
