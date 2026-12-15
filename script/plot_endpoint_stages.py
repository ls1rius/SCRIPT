"""Decompose short-interval hits by storage and subsequent retrieval."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(root, path):
    setup()
    record = read(root / "report.json")
    assert record["complete"]
    fig = plt.figure(figsize=(11, 5.4), facecolor="white")
    fig.text(
        0.05,
        0.89,
        "短事件在长视频里更容易漏存，即使存到也常只剩一张",
        size=18,
        weight="bold",
    )
    fig.text(
        0.05,
        0.81,
        "参考区间不超过 60 秒    /    片尾从 192 张中按题干读取 16 张    /    单位为题目占比",
        color=MUTED,
    )
    axes = [fig.add_axes([0.09 + 0.49 * i, 0.25, 0.36, 0.41]) for i in range(2)]
    for ax, name, labels in zip(
        axes,
        ["全部短事件问题", "已存到目标图的问题"],
        [["没存到", "存到但没读到", "读到"], ["1 张", "2–3 张", "4–7 张", "8 张以上"]],
        strict=True,
    ):
        ax.set_title(name, loc="left", pad=14, fontsize=13)
        ax.set_xticks(range(len(labels)), labels)
        ax.set_yticks([0, 20, 40, 60, 80], [f"{p}%" for p in range(0, 81, 20)])
        ax.set_ylim(0, 80)
    for j, (dataset, title, color) in enumerate(
        [("nlq", "Ego4D NLQ", TEAL), ("lv", "LVBench", BLUE)]
    ):
        n, c, h = record["short"]["counts"][j]
        d = np.array(record["short_adjusted"][dataset])[:, 0]
        assert d.sum() == c
        vals = [
            np.array([n - c, c - h, h]) * 100 / n,
            np.array([d[0], d[1:3].sum(), d[3:7].sum(), d[7]]) * 100 / c,
        ]
        for ax, v in zip(axes, vals, strict=True):
            bars = ax.bar(np.arange(len(v)) + (j - 0.5) * 0.36, v, 0.33, color=color)
            ax.bar_label(bars, fmt="%.1f", padding=2, color=color, fontsize=10)
        fig.text(
            0.05 + 0.33 * j,
            0.097,
            f"●  {title}    全部 {n}  /  存到 {c}",
            color=color,
            fontsize=11,
        )
    fig.text(
        0.705, 0.097, "目标图按标注时间判定，未评估问答。", color=NAVY, fontsize=10
    )
    fig.savefig(path, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output)
