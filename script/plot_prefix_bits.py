"""Compare reconstruction and paired QA at the same persistent byte limit."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def draw():
    setup()
    d = ROOT / "workdirs/online-prefix-bits-qa-20261213-r1"
    qa = read(d / "report.json")
    stats = read(ROOT / read(d / "design.json")["source"] / "report.json")
    assert qa["complete"] and stats["complete"] and qa["all"]["pairs"] == 350
    greedy = sum(
        s == 0 for row in read(d / "7b/greedy_shifts.json").values() for s in row
    )
    p = stats["stats"]
    exact = [p["fixed"]["exact"], p["pool"]["exact"], greedy]
    colors = [BLUE, TEAL, "#96702d"]
    fig = plt.figure(figsize=(12, 5.2))
    fig.text(
        0.049,
        0.9,
        "固定 1 MiB 后，保住多少原图，答对多少视频对？",
        size=18,
        weight="bold",
    )
    fig.text(
        0.05,
        0.805,
        "TwinPast   /   350 对视频，7B 读者，每支按时间顺序读取 8 张图，共 672 个视觉 token。",
        size=11,
        color=MUTED,
    )
    ax = fig.add_axes([0.17, 0.237, 0.267, 0.407])
    ax.set_title(
        "读出图与原图逐像素一致的比例", loc="left", pad=16, size=12, weight="bold"
    )
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.barh([2, 1, 0], np.asarray(exact) / 56, 0.44, color=colors)
    ax.set(
        yticks=[2, 1, 0],
        yticklabels=["F   固定 14 槽", "P   共享 14 槽", "G   固定 8 槽"],
        xticks=[0, 25, 50, 75, 100],
        xlim=(0, 104),
        ylim=(-0.55, 2.55),
        xlabel="无损比例（%）",
    )
    for y, n in zip([2, 1, 0], exact, strict=True):
        ax.text(
            n / 56 - 3,
            y,
            f"{n:,}",
            ha="right",
            va="center",
            color="white",
            weight="bold",
        )
    ax = fig.add_axes([0.618, 0.237, 0.315, 0.407])
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.axvline(0, color=NAVY, linewidth=0.9)
    ax.set_title("两支均答对的比例变化", loc="left", pad=16, size=12, weight="bold")
    bounds = []
    for y, k, col in zip([2, 1, 0], ["FG_N", "PG_N", "PF_N"], colors, strict=True):
        q = qa["all"]["tests"][k]["common_rule"]
        lo, hi = np.array(q["ci975"]) * 100
        v = 100 * q["mean"]
        bounds.extend([lo, hi])
        ax.plot([lo, hi], [y, y], lw=2, color=col)
        ax.scatter(v, y, color=col, s=58, zorder=4)
        ax.text(
            v if abs(v) > 1 else -1.12,
            y + 0.16,
            f"{v:+.2f}",
            va="bottom",
            ha="center",
            size=10,
            color=col,
            weight="bold",
        )
    limit = max(2, np.ceil(max(map(abs, bounds)) + 0.6))
    ax.set(
        xlim=(-limit, limit),
        yticks=[2, 1, 0],
        yticklabels=["F − G", "P − G", "P − F"],
        ylim=(-0.55, 2.55),
        xlabel="双支正确率差（百分点）",
    )
    fig.text(
        0.05,
        0.056,
        "左图标注 5,600 张中的无损张数。右图按 720 种统一同分规则取平均，线段为按题干重采样的 97.5% 区间。",
        size=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/prefix_bits_qa.png", dpi=152)
    plt.close(fig)


if __name__ == "__main__":
    draw()
