"""Contrast primary and secondary effects across both video sets."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(jitter, fixed, path):
    setup()
    data = []
    for root, field, subset, early, far in [
        (jitter, "tests", "by_delay", "R0", "R568"),
        (fixed, "pairs", "phases", "E30", "L600"),
    ]:
        assert read(root / "checked.json")["complete"]
        d = read(root / "report.json")
        data.append(
            [
                d["all"][field]["adaptive_W32"]["ok"],
                d["all"][field]["mix_W32"]["ok"],
                d[subset][early][field]["mix_W32"]["ok"],
                d[subset][far][field]["mix_W32"]["ok"],
            ]
        )
    fig = plt.figure(figsize=(13, 6.1), facecolor="white")
    fig.text(
        0.045,
        0.916,
        "混合近期画面与全局检索，哪一组结果能复现？",
        fontsize=18,
        fontweight="bold",
        color=NAVY,
    )
    fig.text(
        0.045,
        0.85,
        "相对 W32 全局检索的正确率变化（百分点）    /    两批视频不重叠    /    每次读取 16 张图",
        color=MUTED,
    )
    labels = [
        "按需混合 · 全部",
        "始终混合 · 全部",
        "始终混合 · 早问",
        "始终混合 · 远期",
    ]
    for i, (xs, title, c) in enumerate(
        zip(
            data,
            ["逐题偏移     281 题 · 843 次提问", "固定延迟     275 题 · 714 次提问"],
            [TEAL, BLUE],
            strict=True,
        )
    ):
        ax = fig.add_axes([0.175 + 0.415 * i, 0.27, 0.30, 0.425])
        ax.set_title(title, loc="left", fontsize=12, pad=19)
        ax.axvspan(-10, 0, alpha=0.42, color="#f0f3f6")
        ax.axvline(0, color=MUTED, ls="--", lw=1)
        ax.set_xlim(-10, 15)
        ax.set_ylim(-0.5, 3.5)
        ax.set_xticks(range(-10, 16, 5))
        ax.set_yticks([3, 2, 1, 0], labels if not i else [""] * 4)
        for row, z in enumerate(xs):
            y = 3 - row
            x = z["pp"]
            ax.plot(z["ci_pp"], [y, y], lw=2.75, color=c)
            ax.plot(x, y, marker="D" if row == 0 else "o", color=c, ms=7)
            ax.text(15.6, y, f"{x:+.2f}", va="center", color=c, fontsize=11)
    fig.text(
        0.045,
        0.137,
        "菱形为主比较，圆点为辅助比较。横线为按原视频重采样的 95% 区间。两批主比较双侧 p 值分别为 0.039 和 0.711。",
        fontsize=10,
        color=NAVY,
    )
    fig.text(
        0.045,
        0.081,
        "早问分别延迟 0–31 秒和 30 秒，远期分别延迟 568–599 秒和 600 秒。全部提问还包含中间档，固定延迟批次有部分题缺少中间档。",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for k in ("jitter", "fixed", "out"):
        p.add_argument("--" + k, type=Path, required=True)
    a = p.parse_args()
    render(a.jitter, a.fixed, a.out)
