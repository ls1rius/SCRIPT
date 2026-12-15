"""Compare read distortion and paired answers without treating retrievals as independent QA."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from matplotlib.ticker import FuncFormatter

from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup
from script.report_reference_mask import contrast


def render(root, output):
    setup()
    data = read(root / "report.json")
    prev = ROOT / read(root / "design.json")["source"]
    a = read(prev / "fidelity.json")
    b = read(root / "fidelity.json")
    assert data["complete"] and a["complete"] and b["complete"]
    vals = dict(
        a["pos"]["mse"], **{k: v for k, v in b["pos"]["mse"].items() if k != "uniform"}
    )
    vals["base"] = vals["jpeg"]
    scores = data["all"]["totals"]
    labels = [
        ("target", "单份 · 按需"),
        ("greedy", "单份 · 贪心"),
        ("base", "原 JPEG"),
        ("adaptive", "副本 · 按需"),
        ("random", "副本 · 随机"),
    ]
    fig = plt.figure(figsize=(11, 5.6))
    fig.text(
        0.034,
        0.90,
        "同一份 1 MiB 预算，画质提高后答题是否更准？",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.035,
        0.817,
        "LVBench    /    1,096 道无显式时钟题    /    固定 16 张读取时刻    /    两图均以均分空间为参照",
        color=MUTED,
    )
    left = fig.add_axes([0.172, 0.238, 0.28, 0.426])
    right = fig.add_axes([0.595, 0.238, 0.32, 0.426])
    for ax, title, bounds in [
        (left, "读出图像的均方误差变化", (-26, 118)),
        (right, "7B 问答准确率变化（百分点）", (-4.5, 3.1)),
    ]:
        ax.grid(False)
        ax.grid(axis="x")
        ax.set_xlim(*bounds)
        ax.set_ylim(-0.7, 4.6)
        ax.set_yticks([])
        ax.axvline(0, lw=1, color=NAVY, alpha=0.55)
        ax.set_title(title, loc="left", fontsize=12, pad=16)
    left.set_xticks([0, 50, 100])
    left.xaxis.set_major_formatter(FuncFormatter(lambda n, i: f"{n:.0f}%"))
    for i, (a, name) in enumerate(labels):
        y = 4 - i
        color = TEAL if i < 2 else BLUE
        left.text(-30, y, name, va="center", ha="right")
        d = 100 * (vals[a] / vals["uniform"] - 1)
        left.barh(y, d, height=0.37, color=color, alpha=0.85)
        left.text(max(d, 0) + 3, y, f"{d:+.1f}%", color=color, va="center", fontsize=10)
        pair = contrast(data["rows"], {a: 1, "uniform": -1})
        right.plot(pair["ci_pp"], [y, y], lw=2.8, color=color)
        right.plot(pair["pp"], y, "o", color=color, ms=7)
        right.text(3.2, y, f"{pair['pp']:+.2f}", va="center", color=color, fontsize=10)
    fig.text(
        0.035,
        0.108,
        f"均分组共答对 {scores['uniform']} 题。横线为按视频重采样的 95% 区间。左图误差越小越好，右图准确率越高越好。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    render(a.root, a.output)
