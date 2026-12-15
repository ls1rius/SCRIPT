"""Contrast fixed and shifted asking phases for each exact recency budget."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def draw(root, out):
    setup()
    data = read(root / "report.json")["stats"]
    fig = plt.figure(figsize=(11.7, 6.2))
    fig.text(
        0.045, 0.912, "固定提问时间会放大采样位置的影响", fontsize=18, weight="bold"
    )
    fig.text(
        0.045,
        0.841,
        "早问时标注区间的命中率（%）。每题读 16 张，横轴是分给最近 32 秒的张数，其余从更早历史中按相似度选取。",
        fontsize=10.5,
        color=MUTED,
    )
    methods = [
        ("top", "按相似度取前几张", NAVY),
        ("stratified", "每段取最高分", TEAL),
        ("center", "每段取中间位置", BLUE),
        ("random", "每段随机取一张的期望", "#BA6427"),
    ]
    for j, (g, title) in enumerate(
        [("jitter", "延迟 0–31 秒  ·  281 题"), ("fixed", "固定延迟 30 秒  ·  275 题")]
    ):
        ax = fig.add_axes([0.086 + 0.485 * j, 0.266, 0.384, 0.444])
        ax.set_title(title, loc="left", fontsize=12, pad=12)
        s = data[g]["early"]
        ax.set_xticks(range(0, 17, 2))
        ax.set_xlim(-0.35, 16.35)
        ax.set_ylim(0, 105)
        ax.set_yticks(range(0, 101, 20))
        if j:
            ax.axvspan(6.97, 10.03, color=BLUE, alpha=0.07)
        for k, label, color in methods:
            ax.plot(
                range(17),
                [100 * v / s["n"] for v in s["curves"][k]],
                color=color,
                marker="o" if k != "random" else None,
                markersize=3.6,
                lw=1.9,
                ls="--" if k == "random" else "-",
                label=label,
            )
        if not j:
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.095),
        ncol=4,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.05,
        "固定 30 秒时，近期配额为 7–10 张会恰好选中标注内最后一秒。逐题改变提问延迟后，曲线不再出现这个台阶。",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(out, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    draw(a.root, a.out)
