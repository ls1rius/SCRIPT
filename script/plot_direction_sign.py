"""Distinguish response to order reversal from gains due to order contrast."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw(root, out):
    setup()
    z = read(root / "report.json")
    p = read(ROOT / read(root / "design.json")["prior"] / "report.json")
    rows = [("TwinPast  7B", z["twin"]["all"], p["twin"]["all"]["single"])]
    rows.extend(
        ("LVBench  " + k.upper(), z["lv"][k], p["lv"][k]) for k in ("7b", "32b")
    )
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(
        0.04,
        0.894,
        "改变顺序能影响选项分数，放大差异能改善回答吗？",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.04,
        0.807,
        "N 为正序，B 只反转中间画面。两图均按单支或单题正确率计算，横线为聚类重采样 95% 区间。",
        color=MUTED,
    )
    for j, (x, title, color, limits) in enumerate(
        [
            (0.183, "选 N−B 最大项与最小项的差距", TEAL, (-6, 26)),
            (0.627, "采用 2N−B 相对直接用 N 的变化", BLUE, (-4, 4)),
        ]
    ):
        ax = fig.add_axes([x, 0.258, 0.327, 0.395])
        ax.set_title(title, pad=14, fontsize=12.5)
        ax.set_yticks([2, 1, 0], [r[0] for r in rows] if not j else [""] * 3)
        ax.set_ylim(-0.46, 2.55)
        ax.set_xlim(*limits)
        ax.axvline(0, ls=":", color=MUTED)
        ax.set_xlabel("正确率差（百分点）")
        for i, (_, a, b) in enumerate(rows):
            t = b["contrast_natural"] if j else a["signed"]
            v, lo, hi = [w * (1 if j else 100) for w in [t["mean"], *t["ci"]]]
            ax.errorbar(
                v,
                2 - i,
                xerr=[[v - lo], [hi - v]],
                color=color,
                fmt="o",
                capsize=4,
                lw=2,
            )
            ax.text(v, 2.15 - i, f"{v:+.2f}", color=color, ha="center", fontsize=10)
    fig.text(
        0.04,
        0.062,
        "TwinPast 共 350 对，每支 8 张图，按题干聚类。LVBench 共 1,274 题，每题 16 张图，按视频聚类。两组均隐藏时间。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    draw(a.root, a.out)
