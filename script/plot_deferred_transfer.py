"""Render the held-out computational trade-off from saved measurements only."""

import argparse
import json
import subprocess
from pathlib import Path

import matplotlib as mpl
from matplotlib import font_manager

mpl.use("Agg")
import matplotlib.pyplot as plt

NAVY = "#182f43"
TEAL = "#087d78"
BLUE = "#3b5ab2"
MUTED = "#4a6476"


def setup():
    file = subprocess.check_output(
        ["fc-match", "Noto Sans CJK SC", "-f", "%{file}"], text=True
    )
    font_manager.fontManager.addfont(file)
    family = font_manager.FontProperties(fname=file).get_name()
    mpl.rcParams.update(
        {
            "font.family": [family, "DejaVu Sans"],
            "axes.unicode_minus": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "text.color": NAVY,
            "axes.labelcolor": NAVY,
            "axes.edgecolor": "#b7c5ca",
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.grid": True,
            "grid.color": "#dfe7ea",
            "axes.grid.axis": "y",
            "axes.axisbelow": True,
            "ytick.major.size": 0,
            "xtick.major.size": 3,
            "font.size": 11,
        }
    )


def read(p):
    return json.loads(p.read_text())


def panel(ax, n, title):
    ax.set_title(title, loc="left", fontsize=13, pad=16, fontweight="bold")
    ax.text(-0.05, 1.06, n, color=TEAL, transform=ax.transAxes, ha="right", fontsize=11)


def render(root, timing, out):
    setup()
    table = read(root / "frequency-28.json")["totals"]
    report = read(root / "report.json")
    metrics = read(timing / "report.json")
    assert (
        report["complete"]
        and metrics["complete"]
        and all(r["exact"] for r in report["results"].values())
    )
    fig = plt.figure(figsize=(13.5, 6.2), facecolor="white")
    fig.text(
        0.055,
        0.92,
        "提问间隔越长，越有机会跳过已淘汰图像的编码",
        fontsize=20,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.855,
        "LVBench    /    28 段视频    /    88,214 次到达    /    每秒 1 张    /    192 个位置，持久存储上限 1 MiB",
        color=MUTED,
    )
    ax = fig.add_axes([0.073, 0.235, 0.405, 0.46])
    panel(ax, "A", "不同提问间隔下节省的编码器输入（模拟）")
    gaps = [4, 8, 16, 32, 64, 128, 256, 512, 1024]
    for w, color in [("8", TEAL), ("32", BLUE)]:
        for method, style, label in [
            ("regular", "-", "固定"),
            ("random", "--", "随机"),
        ]:
            entries = [table[f"{method}_{g}"] for g in gaps]
            vals = [100 * (1 - r[w]["inputs"] / r["direct"]["inputs"]) for r in entries]
            ax.plot(
                range(len(gaps)),
                vals,
                style,
                color=color,
                lw=2,
                marker="o" if style == "-" else "s",
                ms=4,
                label=f"W{w} {label}",
            )
    ax.set_xticks(range(len(gaps)), gaps)
    ax.set_xlabel("提问间隔或平均间隔（秒）")
    ax.set_yticks(range(0, 81, 20), [f"{v}%" for v in range(0, 81, 20)])
    ax.set_ylim(-3, 84)
    ax.legend(
        loc="upper left",
        ncol=2,
        fontsize=9,
        frameon=True,
        edgecolor="none",
        framealpha=0.9,
        columnspacing=1.2,
    )
    for idx, (x, measure, lab, lim) in enumerate(
        [
            (0.546, "seconds", "两段总耗时（秒）", 46),
            (0.793, "median_ms", "查询中位数（毫秒）", 150),
        ]
    ):
        ax = fig.add_axes([x, 0.235, 0.17, 0.46])
        panel(ax, "BC"[idx], lab)
        for pos, arm in enumerate(["8", "32"]):
            for offset, method, clr in [
                (-0.17, "I", "#b5c4d2"),
                (0.17, "D", TEAL if arm == "8" else BLUE),
            ]:
                val = metrics["metrics"][method + arm][measure]
                ax.bar(pos + offset, val, 0.3, color=clr)
                ax.text(
                    pos + offset,
                    val + 0.025 * lim,
                    f"{val:.1f}",
                    ha="center",
                    fontsize=10,
                )
        ax.set_xticks([0, 1], ["W8", "W32"])
        ax.set_ylim(0, lim)
        ax.set_xlabel("灰色为直接合批，彩色为延迟编码", fontsize=9, labelpad=8)
    fig.text(
        0.055,
        0.087,
        "W8、W32 分别保留最近 8 张、32 张。图 A 相对同日程直接合批计数，含填充。图 B、C 在两段中位时长视频上交替计时。",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.04,
        "共 42 次问题读取，计算从原始图像封包写入至检索并解码 16 张图。总耗时含查询，均不含视频解码及问答模型。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for a in ("root", "timing", "out"):
        p.add_argument("--" + a, type=Path, required=True)
    args = p.parse_args()
    render(args.root, args.timing, args.out)
