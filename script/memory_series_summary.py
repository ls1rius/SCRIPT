"""Render paired results and current progress without reading any holdout labels."""

import json
import sys
import time
from pathlib import Path


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def render(root):
    cfg = read(root / "series.json")
    status = read(root / "status.json")
    text = [
        "# 有限容量在线视觉记忆 · 实验进度",
        "",
        f"队列状态 `{status.get('state')}`。更新时间 {status.get('at')}。新加坡时间。",
        "",
        "每对的两个视频都答对才计一对。时间为未命中缓存的单段回答前向均值，含共享 GPU 干扰，未计解码和写入。视觉 token 不含文字和时间标签。",
    ]
    for stage, title in [
        ("events", "事件位置诊断"),
        ("resolution", "时间覆盖与分辨率"),
        ("detail", "清晰帧分配"),
        ("transfer", "新题复核"),
    ]:
        path = Path(cfg[stage])
        report = read(path / "report.json")
        text.extend(["", f"## {title}", ""])
        if not report:
            q = read(path / "control/queue_status.json")
            p = read(path / "shards/s0/progress.json")
            done = p.get("completed", 0)
            n = 240 if stage == "transfer" else 120
            text.append(f"状态 `{q.get('state', '尚未启动')}`，已完成 {done}/{n} 段。")
            continue
        n = report["pairs"]
        text.extend(
            [
                "| 策略 | 成对正确率 | 单支正确 | 覆盖全部区间 | 视觉 token | 总输入 token | 回答秒数 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for arm, m in report["metrics"].items():
            sec = (
                round(m["mean_forward_s"], 3)
                if m["mean_forward_s"] is not None
                else "—"
            )
            text.append(
                f"| {arm} | {m['pairs']}/{n}（{100 * m['pairs'] / n:.1f}%） | {m['branches']}/{2 * n} | {m['covered']}/{n} | {m['mean_visual_tokens']:.1f} | {m['mean_tokens']:.1f} | {sec} |"
            )
        text.append("")
        for c in report["comparisons"]:
            text.append(
                f"- {c['arm']} 对 {c['ref']} 纠正 {c['gains']} 对，改错 {c['losses']} 对，双侧精确 p={c['p']:.4f}。"
            )
    decision = read(root / "decision.json")
    if decision:
        text.extend(
            [
                "",
                f"开发组选中 {decision['winner']}，净增至少 5 对的筛查结果为 {decision['screen_passed']}。",
            ]
        )
    conclusion = read(root / "conclusion.json")
    if conclusion:
        text.extend(
            [
                "",
                "新题复核达到预定标准。"
                if conclusion["confirmed"]
                else "新题复核未达到预定标准。",
                "未在小时级原视频上验证问答。",
            ]
        )
    if status.get("state") == "failed":
        text.append("执行失败，详见 status.json。")
    temp = root / "SUMMARY.tmp"
    temp.write_text("\n".join(text) + "\n")
    temp.replace(root / "SUMMARY.md")
    return status.get("state")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    while True:
        state = render(root)
        if "--watch" not in sys.argv or state in ("failed", "complete", "paused"):
            break
        time.sleep(30)
