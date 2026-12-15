"""Show only the workers that belong to this experiment and their measured progress."""

import argparse
import csv
import json
import os
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def memory():
    try:
        data = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-compute-apps=pid,gpu_uuid,used_memory",
                "--format=csv,noheader,nounits",
            ],
            timeout=6,
            text=True,
        )
        return {
            (int(pid), uuid): int(size)
            for pid, uuid, size in csv.reader(data.splitlines(), skipinitialspace=True)
            if size.isdigit()
        }
    except (OSError, ValueError, subprocess.SubprocessError):
        return {}


def worker_line(status, usage):
    if status.get("state") != "running":
        return ""
    pid = status.get("worker_pid")
    entries = []
    for gpu in status.get("gpus", []):
        mib = usage.get((pid, gpu["uuid"]))
        label = f"{mib:,} MiB" if mib is not None else "暂未检测到显存占用"
        entries.append(f"GPU {gpu['index']} · PID {pid} · {label}")
    return "，".join(entries)


def summarize(root):
    now = datetime.now(ZoneInfo("Asia/Singapore")).strftime("%Y-%m-%d %H:%M:%S")
    cfg = read(root / "cases.json")
    usage = memory()
    totals = {arm: 0 for arm in ("gpu-8", "gpu-32", "qa")}
    states = {"complete": "完成", "running": "运行中", "waiting_for_gpu": "等显存租约"}
    rows = []
    active = []
    captured = 0
    for part, cases in cfg.items():
        d = root / part
        done = sum((root / (k + ".capture.json")).is_file() for k in cases)
        captured += done
        labels = []
        for arm in totals:
            path = d / arm
            status = read(path / "control/queue_status.json")
            progress = read(path / "shards/s0/progress.json")
            count = progress.get("completed", 0)
            goal = (
                sum(len(c["asks"]) for c in cases.values())
                if arm == "qa"
                else len(cases)
            )
            totals[arm] += count
            if not status:
                labels.append("准备中" if path.exists() else "等待上游")
                continue
            state = status.get("state", "未知")
            label = states.get(state, state)
            labels.append(f"{count}/{goal} {label}")
            if state not in ("complete",):
                detail = worker_line(status, usage)
                tick = progress.get("at", status.get("at", ""))[11:19]
                if "arrivals" in progress:
                    detail += f" · 当前视频 {progress['arrivals']:,}/{progress['length']:,} 张"
                active.append(f"- {part} / {arm}　{label}　{detail}　最近记录 {tick}")
        rows.append(f"| {part} | {done}/{len(cases)} | " + " | ".join(labels) + " |")
    downloads = []
    for f in sorted(root.glob("*.zip.part")):
        chunk = f.name.split(".")[0]
        try:
            size = f.stat().st_size
        except FileNotFoundError:
            continue
        downloads.append(
            f"{chunk} 包 {size / 2**30:.2f} GiB"
            + (" 已校验" if (root / (chunk + ".ready")).exists() else " 下载或校验中")
        )
    audit = read(root / "answers_check.json")
    complete = bool(audit.get("complete"))
    headline = f"已核对源视频 {captured}/43　W8 写入 {totals['gpu-8']}/43　W32 写入 {totals['gpu-32']}/43　问答 {totals['qa']}/281"
    lines = [
        "# LVBench 逐题变化延迟实验",
        "",
        f"{socket.gethostname()} · 新加坡时间 {now} · 每 15 秒刷新，复核完成后停止",
        "",
        headline,
        "",
    ]
    if complete:
        lines.extend(
            [
                "**全部完成，逐题复核通过。** [问答报告](report.json) · [核查记录](answers_check.json)",
                "",
            ]
        )
    elif (root / "report.json").exists():
        lines.extend(["问答汇总已生成，等待独立核查。", ""])
    if downloads:
        lines.extend(["　".join(downloads), ""])
    if active:
        lines.extend(active + [""])
    lines.extend(
        [
            "| 来源包 | 视频核查 | W8 视频 | W32 视频 | 问答题数 |",
            "|---|---:|---:|---:|---:|",
            *rows,
            "",
            "显存数据按工作进程 PID 和 GPU UUID 匹配。完成数按整段视频或整道题统计。",
            "",
            "[下载日志](fetch.log) · [解码日志](capture.log) · [写入日志](writers.log) · [问答日志](readers.log) · [核查日志](check.log)",
        ]
    )
    errors = []
    for path in root.glob("*.log"):
        if "Traceback (most recent call last)" in path.read_text(errors="replace"):
            errors.append(path.name)
    if errors and not complete:
        lines.extend(["", "请检查日志中的异常记录　" + "、".join(errors)])
    return "\n".join(lines) + "\n", complete


def watch(root):
    while True:
        status, complete = summarize(root)
        dest = root / f".status-{os.getpid()}.tmp"
        dest.write_text(status)
        dest.replace(root / "STATUS.md")
        print("\033[2J\033[H" + status, flush=True)
        if complete or (root / "STOP").exists():
            break
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--follow", action="store_true")
    arg = p.parse_args()
    if arg.follow:
        watch(arg.out.resolve())
    else:
        print(summarize(arg.out.resolve())[0])
