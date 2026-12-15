"""Paired accuracy contrasts with source-video cluster intervals."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup
from script_core.order_cross import video_interval


def plot(src, out):
    setup()
    d = read(src / "report.json")
    assert d["complete"]
    rows = d["rows"]
    fig = plt.figure(figsize=(10.8, 5.45))
    fig.text(
        0.038, 0.91, "长视频问答中，哪些改变能提高正确率？", weight="bold", fontsize=18
    )
    fig.text(
        0.04,
        0.825,
        "LVBench  ·  83 段视频，1,274 题。均读取 16 张画面，不显示时间。点为正确率变化，线段为按视频重采样的 95% 区间。",
        fontsize=10,
        color=MUTED,
    )
    ax = fig.add_axes([0.36, 0.24, 0.55, 0.48])
    ax.grid(False)
    ax.grid(axis="x")
    ax.axvline(0, color=NAVY, alpha=0.6, lw=1)
    ax.set_yticks(
        [2, 1, 0],
        [
            "192 槽按题检索  −  只存 16 张",
            "按题检索  −  同片异题错配",
            "原顺序  −  只反转中间 14 张",
        ],
    )
    ax.set_ylim(-0.54, 2.54)
    ax.set_xlim(-5, 14)
    ax.set_xticks([-4, -2, 0, 2, 4, 6, 8, 10, 12])
    for i, a in enumerate(("small", "rotated", "middle_rev")):
        for offset, suffix, c in [(0.155, "_7", TEAL), (-0.155, "", BLUE)]:
            v = [
                100 * (r["ok"]["matched" + suffix] - r["ok"][a + suffix]) for r in rows
            ]
            s = video_interval([r["key"] for r in rows], v)
            lo, hi = s["ci"]
            if suffix == "":
                assert abs(s["mean"] - d["all"]["tests"][a]["primary"]["pp"]) < 1e-9
            y = 2 - i + offset
            ax.plot([lo, hi], [y, y], lw=2, color=c)
            ax.scatter(s["mean"], y, s=42, color=c, zorder=3)
            ax.text(hi + 0.4, y, f"{s['mean']:+.2f}", va="center", color=c, fontsize=10)
    fig.text(0.04, 0.085, "●  7B", color=TEAL, weight="bold")
    fig.text(0.16, 0.085, "●  32B", color=BLUE, weight="bold")
    fig.text(
        0.36,
        0.085,
        "正确率差（百分点），正值表示左侧列出的第一种方法更好。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    plot(args.src, args.out)
