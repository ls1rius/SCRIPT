"""Compare actual localization and geometry across sparse, constrained and dense reads."""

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
    fig = plt.figure(figsize=(11.1, 6.0))
    fig.text(0.038, 0.908, "让画面更相关，同时保持时间覆盖", fontsize=18, weight="bold")
    fig.text(
        0.04,
        0.835,
        "相对 64 槽按题检索的变化，单位为百分点。每次从 192 张图中读出 16 张。",
        color=MUTED,
    )
    labels = [
        ("floor", "保留时间覆盖"),
        ("equal", "相同替换数量"),
        ("winner", "每段选一张"),
        ("k192", "直接取前 16 张"),
    ]
    for j, (tag, name) in enumerate([("lv", "LVBench"), ("nlq", "Ego4D NLQ")]):
        s = d[tag]["all"]
        ax = fig.add_axes([0.20 + j * 0.392, 0.24, 0.33, 0.47])
        ax.set_title(f"{name}    /    {s['n']:,} 题", loc="left", fontsize=12, pad=12)
        ax.grid(False)
        ax.grid(axis="x")
        ax.set_xticks([-5, 0, 5, 10])
        ax.set_xlim(-7.8, 15)
        ax.set_yticks([])
        ax.set_ylim(-0.6, 3.6)
        ax.axvline(0, color=NAVY, lw=1, alpha=0.55)
        for i, (key, label) in enumerate(labels):
            y = 3 - i
            if not j:
                ax.text(
                    -8.6,
                    y,
                    label,
                    ha="right",
                    va="center",
                    weight="bold" if i == 0 else "normal",
                )
            actual = (s["totals"][key] - s["totals"]["k64"]) * 100 / s["n"]
            chance = (s["coverage"][key] - s["coverage"]["k64"]) * 100
            for value, pos, color in (
                (actual, y + 0.142, BLUE),
                (chance, y - 0.142, TEAL),
            ):
                ax.barh(pos, value, height=0.209, color=color)
                ax.text(
                    value + (0.38 if value >= 0 else -0.38),
                    pos,
                    f"{value:+.2f}",
                    ha="right" if value < 0 else "left",
                    va="center",
                    color=color,
                    fontsize=9.5,
                )
    fig.text(0.04, 0.122, "■  真实标注命中率", weight="bold", color=BLUE)
    fig.text(
        0.28, 0.122, "■  同时长区间随机放置时的平均命中概率", weight="bold", color=TEAL
    )
    fig.text(
        0.04,
        0.052,
        "理论约束适用于每题所有区间时长的随机起点覆盖。真实命中按已有标注逐题计算，两者都不代表问答准确率。",
        color=MUTED,
        fontsize=9.7,
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    draw(a.root, a.out)
