"""Evaluate every newly packed video exactly once, in bounded batches."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_long_memory import audit
from script.diagnose_long_memory import diagnose
from script.report_long_memory import report
from script.run_long_reader import ENTRY, prepare, read, reader, write


def update(series, status, runs, **info):
    details = dict(at=reader.now(), status=status, controller=os.getpid(), **info)
    lines = [
        "# 长视频有限容量在线视觉记忆",
        "",
        f"状态 `{status}`，新加坡时间 {details['at']}。",
        "",
    ]
    if runs:
        result = report(runs)
        write(series / "long.json", result)
        audit_path = series / "retrieval_audit.json"
        if not audit_path.exists() or read(audit_path)["videos"] != result["videos"]:
            try:
                write(series / "storage.json", audit(series))
                write(audit_path, diagnose(runs))
            except (ValueError, KeyError, OSError, AssertionError, TypeError):
                # A post-hoc diagnostic must not interrupt independent reader inference.
                write(
                    series / "audit_error.json",
                    {"at": reader.now(), "trace": traceback.format_exc()},
                )
        lines.append(
            f"已完成 {result['videos']} 段视频，合计 {result['hours']:.2f} 小时。"
        )
        for name, title in [("all", "全部题目"), ("short_60s", "标注窗口不超过 60 秒")]:
            block = result[name]
            lines.extend(
                ["", f"## {title}", "", "|方法|正确|命中参考时间|", "|---|---:|---:|"]
            )
            for arm, r in block["metrics"].items():
                cov = f"{r['hit']}/{r['localized']}" if r["localized"] else "—"
                lines.append(f"|{arm}|{r['correct']}/{r['n']}|{cov}|")
            comp = block["comparisons"][0]
            lines.extend(
                [
                    "",
                    f"分时段检索相对等时刻压缩基线，纠正 {comp['gains']} 题，改错 {comp['losses']} 题。",
                ]
            )
            if comp["video_bootstrap_95pp"]:
                lo, hi = comp["video_bootstrap_95pp"]
                lines.append(
                    f"按视频整组重采样的 95% 区间为 [{lo:.2f}, {hi:.2f}] 个百分点。"
                )
            for pair in block["comparisons"]:
                if (pair["arm"], pair["ref"]) == ("nested", "strat"):
                    lines.append(
                        f"同样分段检索的 {pair['n']} 题中，保留原有时刻并增加压缩帧，纠正 {pair['gains']} 题，改错 {pair['losses']} 题。"
                    )
                if (pair["arm"], pair["ref"]) == ("novel", "time"):
                    lines.append(
                        f"按实际字节存储的 {pair['n']} 题中，加入局部变化信号后纠正 {pair['gains']} 题，改错 {pair['losses']} 题。"
                    )
        lines += [
            "",
            "ref16 使用参考区间，仅供诊断。text 无画面。全部结果在数据收齐前都属于中期结果。",
        ]
        if (
            audit_path.exists()
            and (data := read(audit_path))["videos"] == result["videos"]
        ):
            lines.extend(
                [
                    "",
                    "## 短时间窗口内的证据流失",
                    "",
                    "|方法|未存到|存到但未选中|选中|选中后答对|换用同视频其他问题的预期命中|",
                    "|---|---:|---:|---:|---:|---:|",
                ]
            )
            for arm, a in data["short_60s"].items():
                placebo = f"{a['other_expected_hits']:.2f}/{a['matched_questions']}"
                lines.append(
                    f"|{arm}|{a['missing_from_memory']['n']}|{a['missed_by_selection']['n']}|{a['shown']['n']}|{a['shown']['correct']}|{placebo}|"
                )
            lines.extend(
                [
                    "",
                    "只计参考时间不超过 60 秒的题。换题仅作事后检索诊断，单题视频不进入换题分母。选中参考时间不保证画面足以回答。",
                ]
            )
    write(series / "long_status.json", details)
    tmp = series / "SUMMARY.md.tmp"
    tmp.write_text("\n".join(lines) + "\n")
    tmp.replace(series / "SUMMARY.md")


def run(series):
    store = series / "qa"
    store.mkdir(exist_ok=True)
    done = []
    records = {
        r["key"]: len(r["qa"])
        for r in map(json.loads, (series / "lv.jsonl").read_text().splitlines())
    }
    while True:
        done = sorted(p for p in store.glob("batch-*") if (p / "report.json").exists())
        used = {k for p in done for k in read(p / "protocol.json")["keys"]}
        if (series / "STOP").exists():
            update(series, "paused", done)
            return
        pending = [p for p in sorted(store.glob("batch-*")) if p not in done]
        if pending:
            out = pending[0]
        else:
            keys = []
            for key in sorted(records):
                if (
                    key not in used
                    and (series / "states" / key / "metadata.json").exists()
                ):
                    keys.append(key)
                    if sum(records[k] for k in keys) >= 96:
                        break
            finished = (series / "packing.json").exists()
            if finished and not keys:
                update(
                    series,
                    "complete" if used == set(records) else "missing_data",
                    done,
                    missing=sorted(set(records) - used),
                )
                return
            if not keys or (
                done and not finished and sum(records[k] for k in keys) < 48
            ):
                update(series, "waiting_for_data", done, ready=keys)
                time.sleep(60)
                continue
            out = store / f"batch-{len(done) + 1:03d}"
            update(series, "preparing", done, keys=keys)
            prepare(series, keys, out)
        status = out / "control/queue_status.json"
        update(series, "evaluating", done, experiment=str(out))

        def invoke(cmd, out=out):
            args = [
                sys.executable,
                str(out / "runtime" / ENTRY),
                cmd,
                "--out",
                str(out),
            ]
            if cmd == "supervise":
                args += ["--gpu", "0123"]
            with (out / (cmd + ".log")).open("a") as log:
                subprocess.run(
                    args, cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT
                )

        if not (out / "control").exists():
            invoke("supervise")
        while True:
            control = read(status)
            if control["state"] == "failed":
                raise RuntimeError(control)
            if control["state"] == "complete":
                break
            os.kill(control["controller_pid"], 0)
            time.sleep(15)
        if not (out / "report.json").exists():
            invoke("report")
        assert read(out / "report.json")["complete"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", required=True, type=Path)
    series = ap.parse_args().series.resolve()
    with (series / "long.lock").open("a") as f:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(series)
        except Exception:
            write(
                series / "long_status.json",
                {
                    "at": reader.now(),
                    "status": "failed",
                    "error": traceback.format_exc(),
                },
            )
            raise
