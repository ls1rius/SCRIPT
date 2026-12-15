"""Visualize the tradeoff at matched read counts and recent quotas."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def draw(root, out):
    setup()
    d = read(root / "report.json")
    assert d["complete"]
    fig = plt.figure(figsize=(11.5, 5.7))
    fig.text(
        0.04,
        0.91,
        "保留近期画面，早问更容易命中，晚问更容易漏掉",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.836,
        "LVBench   /   每题从 192 张中取 16 张。横轴为相对只约束全片覆盖时，标注区间命中率的变化（百分点）。",
        color=MUTED,
    )
    for j, (g, title, labels) in enumerate(
        [
            ("jitter", "逐题偏移  ·  281 题", ["0–31 秒", "32–63 秒", "568–599 秒"]),
            ("fixed", "固定延迟  ·  275 题", ["30 秒", "60 秒 *", "600 秒"]),
        ]
    ):
        ax = fig.add_axes([0.135 + j * 0.48, 0.27, 0.335, 0.42])
        ax.set_title(title, loc="left", fontsize=12, pad=15)
        ax.grid(False)
        ax.grid(axis="x")
        ax.set_xticks([-20, -10, 0, 10, 20])
        ax.set_xlim(-23.5, 21)
        ax.set_yticks([2, 1, 0], labels)
        ax.set_ylim(-0.55, 2.55)
        ax.axvline(0, color=NAVY, lw=1, alpha=0.65)
        for i, phase in enumerate(("early", "middle", "late")):
            s = d["stats"][f"{g}_32_{phase}"]
            t = s["totals"]
            for key, offset, color in [("suffix", 0.15, BLUE), ("locked", -0.15, TEAL)]:
                y = 2 - i + offset
                v = (t[key] - t["full"]) * 100 / s["test"]["n"]
                ax.barh(y, v, height=0.232, color=color)
                ax.text(
                    v + (0.55 if v >= 0 else -0.55),
                    y,
                    f"{v:+.1f}",
                    color=color,
                    fontsize=10,
                    ha="left" if v >= 0 else "right",
                    va="center",
                )
    fig.text(0.04, 0.13, "■  约束每个回看窗口的覆盖", color=BLUE, weight="bold")
    fig.text(
        0.37,
        0.13,
        "■  只锁定原先选中的近期画面，其余按相似度检索",
        color=TEAL,
        weight="bold",
    )
    fig.text(
        0.04,
        0.052,
        "* 固定 60 秒时有 164 题。延迟从标注事件结束时算起。两个方案每题选出的最近 32 秒画面完全相同。",
        fontsize=9.8,
        color=MUTED,
    )
    fig.savefig(out, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    draw(a.root, a.out)
