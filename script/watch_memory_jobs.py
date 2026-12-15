"""Read-only, per-task lease and worker liveness overview for ongoing studies."""

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def alive(pid, job):
    try:
        proc = Path("/proc") / str(int(pid))
        cmd = (
            (proc / "cmdline")
            .read_bytes()
            .replace(b"\0", b" ")
            .decode(errors="replace")
        )
        return job in cmd and (proc / "stat").read_text().split(") ")[1][0] != "Z"
    except (OSError, ValueError, TypeError, IndexError):
        return False


def update(out):
    jobs = read(out / "jobs.json")
    assert jobs
    stamp = datetime.now(ZoneInfo("Asia/Singapore")).isoformat(timespec="seconds")
    lines = [
        "# 长视频在线视觉记忆实验进度",
        "",
        f"新加坡时间 {stamp}。每 15 秒刷新，全部报告生成后停止。",
        "",
        "| 实验 | 分片 | 状态 | 物理 GPU | 进程 | 完成 | 报告 |",
        "|---|---|---|---|---|---|---|",
    ]
    finished = True
    for label, base, shard, plan, report, *decision in jobs:
        root = ROOT / base
        d = root / shard
        if decision:
            path = root / decision[0]
            verdict = path.read_text().strip() if path.exists() else ""
            if verdict != "eligible":
                skip = verdict == "not_eligible"
                finished = finished and skip
                status = "未达预设标准，不启动" if skip else "等待前置实验结果"
                lines.append(f"| {label} | {shard} | {status} | — | — | — | — |")
                continue
        s = read(d / "control/queue_status.json")
        p = read(d / "shards/s0/progress.json")
        plan = p.get("planned", plan or read(d / "protocol.json").get("n", "待定"))
        state = s.get("state", "尚未启动")
        pid = s.get("worker_pid")
        gpu = ",".join(str(g["index"]) for g in s.get("gpus", []))
        if state == "running" and not alive(pid, shard):
            state = "进程已退出，等待队列更新"
            pid = gpu = None
        if state == "waiting_for_gpu":
            if alive(s.get("controller_pid"), shard):
                pid = f"排队 {s['controller_pid']}"
            else:
                state = "排队进程已退出"
        progress = f"{p.get('completed', 0)}/{plan}"
        if "arrivals" in p:
            total = read(d / "protocol.json").get("arrivals")
            if total:
                progress += f" 段，{p['arrivals']:,}/{total:,} 帧"
        result = root / report
        href = os.path.relpath(result.resolve(), out)
        ready = result.is_file() and result.stat().st_size > 0 and state == "complete"
        finished = finished and ready
        link = f"[查看]({href})" if ready else "—"
        lines.append(
            f"| {label} | {shard} | {state} | {gpu or '—'} | {pid or '—'} | {progress} | {link} |"
        )
    lines.extend(
        [
            "",
            "TwinPast 每对含两个视频分支。逐秒回放同时显示已完成视频和已处理帧数。并列复核按去重后的输入计数，其余按题计数。排队进程只负责申请显存，工作进程负责模型计算。",
        ]
    )
    tmp = out / "status.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(out / "STATUS.md")
    return finished


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    while not update(a.out.resolve()) and a.watch:
        time.sleep(15)
