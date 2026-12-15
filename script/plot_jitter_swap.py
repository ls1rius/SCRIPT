"""Plot positions, principal paired contrasts and uncertainty for the four-image switch."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(root, out):
    setup()
    d = read(root / "report.json")
    assert read(root / "verified.json")["n"] == 255 and d["complete"]
    fig = plt.figure(figsize=(13.4, 6.3), facecolor="white")
    fig.text(
        0.05,
        0.92,
        "单帧换到事件结束之前，模型多答对多少题？",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.05,
        0.855,
        "LVBench    /    42 段视频    /    255 题    /    15 张相同上下文图像，另 1 张在固定位置替换",
        color=MUTED,
    )
    left = fig.add_axes([0.075, 0.265, 0.337, 0.415])
    left.set_title("A   四个位置的答对题数", loc="left", fontsize=13, pad=18)
    for a, label, shift, col in [
        ("U", "无时刻", -0.18, TEAL),
        ("T", "有时刻", 0.18, BLUE),
    ]:
        nums = [d["correct"][a + str(j)] for j in range(4)]
        xs = [j + shift for j in range(4)]
        left.bar(xs, nums, 0.34, label=label, color=col)
        for x, n in zip(xs, nums, strict=True):
            left.text(x, n + 3, str(n), fontsize=10, color=NAVY, ha="center")
    left.set_xticks(range(4), ["E−1", "E", "E+1", "E+2"])
    left.axvline(0.5, color=MUTED, linestyle="--", lw=1)
    left.set_ylim(0, 175)
    left.set_yticks([0, 40, 80, 120, 160])
    left.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, -0.32), frameon=False)
    right = fig.add_axes([0.60, 0.265, 0.30, 0.415])
    right.set_title("B   正确率的配对变化（百分点）", loc="left", fontsize=13, pad=18)
    right.axvline(0, color=MUTED, ls="--", lw=1)
    right.set_xlim(-6, 9)
    labs = []
    for i, (tag, desc) in enumerate(
        [
            ("U_boundary", "无时刻 · 跨界"),
            ("U_control", "无时刻 · 对照"),
            ("U", "无时刻 · 净差"),
            ("T_boundary", "有时刻 · 跨界"),
            ("T_control", "有时刻 · 对照"),
            ("T", "有时刻 · 净差"),
        ]
    ):
        z = d["tests"][tag]["ok"]
        y = 5 - i
        labs.append(desc)
        m = z["pp"]
        lo, hi = z["ci_pp"]
        col = TEAL if tag[0] == "U" else BLUE
        right.plot([lo, hi], [y, y], color=col, lw=2 if len(tag) > 1 else 3)
        right.plot(m, y, marker="o" if len(tag) > 1 else "D", ms=6.5, color=col)
        right.text(9.1, y, f"{m:+.2f}", ha="left", va="center", color=col, fontsize=11)
    right.set_yticks(list(range(5, -1, -1)), labs)
    right.set_ylim(-0.55, 5.55)
    right.set_xticks([-6, -3, 0, 3, 6, 9])
    fig.text(
        0.05,
        0.091,
        "E 指标注结束后的第一秒。跨界把 E 换为 E−1，对照把 E+2 换为 E+1。菱形表示跨界减对照，线段为按视频重采样的 95% 区间。",
        fontsize=10,
        color=MUTED,
    )
    z = d["tests"]["U"]["ok"]
    fig.text(
        0.05,
        0.043,
        f"预设主比较为无时刻净差，{z['pp']:+.2f} 个百分点，p = {z['video_sign_flip_p']:.3f}。时间位置由标注确定，该对照只用于检查机制。",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(out, dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.root, a.out)
