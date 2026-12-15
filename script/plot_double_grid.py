"""Separate storage, retrieval and reader effects with video-level uncertainty."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(base, wide, output):
    setup()
    loc = read(base / "localization.json")["all"]
    qa = read(base / "report.json")["all"]
    high = read(wide / "report.json")["all"]
    fig = plt.figure(figsize=(10.2, 5.5))
    fig.text(
        0.05,
        0.90,
        "候选从 192 增至 384 张，存得更多，答题未见提升",
        fontsize=17,
        weight="bold",
    )
    fig.text(
        0.05,
        0.825,
        "LVBench    /    每题读 16 张    /    数值为相对对应基线的百分点变化，横线为视频级 95% 区间",
        color=MUTED,
    )
    ax = fig.add_axes([0.32, 0.245, 0.58, 0.50])
    ax.grid(False)
    ax.grid(axis="x")
    ax.axvline(0, lw=1.3, color=NAVY)
    ax.set_xlim(-11, 14)
    ax.set_xticks([-10, -5, 0, 5, 10])
    ax.set_yticks([])
    rows = [
        ("存到标注区间", loc["stored"]["contrasts"]["stored384-stored192"], TEAL),
        ("读到标注区间", loc["read"]["contrasts"]["read384-read192"], TEAL),
        ("问答  ·  固定 1 MiB", qa["primary"], "#ae4932"),
        ("问答  ·  保持压缩画质", qa["contrasts"]["low384-low192"], BLUE),
        ("问答  ·  保持原画质", high["high_density"], BLUE),
    ]
    for i, (title, r, c) in enumerate(rows):
        y = 4 - i
        ax.plot(r["ci_pp"], [y, y], color=c, lw=3)
        ax.plot(r["pp"], y, marker="D" if i == 2 else "o", color=c, ms=7)
        ax.text(-12, y, title, ha="right", va="center", color=NAVY)
        ax.text(14.5, y, f"{r['pp']:+.2f}", va="center", color=c, fontsize=12)
    ax.set_ylim(-0.6, 4.55)
    fig.text(
        0.05,
        0.111,
        "前两行是有时间标注的 1,089 题，后三行是全部 1,096 题。菱形为主比较，固定字节预算需要压低画质。",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.05,
        0.052,
        "蓝色两行分别固定每张图的字节上限。原画质 384 张约占 2 MiB，作为额外对照。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("base", "wide", "output"):
        p.add_argument(name, type=Path)
    a = p.parse_args()
    render(a.base, a.wide, a.output)
