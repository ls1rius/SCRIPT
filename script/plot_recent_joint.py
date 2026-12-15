"""Summarize paired single-delay effects separately from the declared interactions."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(src, out):
    setup()
    report = read(src / "paired.json")
    assert report["n"] == 164 and report["videos"] == 27
    panels = report["panels"]
    blocks = [
        ("reserve", "近期保留 32 张 减 8 张", "两组均全局按题检索"),
        ("read", "近期均匀 减 全局按题检索", "两组均保留最近 32 张"),
        ("boundary", "首图提前一秒的影响", "其余 15 张图完全相同"),
    ]
    phases = {"E30": "30 秒", "M60": "60 秒", "L600": "600 秒"}
    fig = plt.figure(figsize=(13.2, 6.2), facecolor="white")
    fig.text(0.055, 0.915, "提问延迟下的配对问答差异", fontsize=20, fontweight="bold")
    fig.text(
        0.055,
        0.85,
        "LVBench    /    27 段有合格问题的视频    /    同一批 164 道无时钟题    /    每次展示 16 张图    /    单位为准确率百分点",
        color=MUTED,
    )
    span = max(
        abs(x)
        for panel in panels.values()
        for v in panel["estimates"].values()
        for x in v["ci_pp"]
    )
    step = 5 if span < 16 else 10
    m = (int(span // step) + 1) * step
    for j, (key, title, sub) in enumerate(blocks):
        ax = fig.add_axes([0.085 + 0.317 * j, 0.305, 0.238, 0.333])
        ax.text(
            0.5,
            1.30,
            title,
            ha="center",
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
        )
        ax.text(
            0.5,
            1.145,
            sub,
            ha="center",
            transform=ax.transAxes,
            fontsize=10,
            color=MUTED,
        )
        ax.grid(False)
        ax.grid(True, axis="x", color="#e4e9eb")
        ax.axvline(0, color="#92a4af", lw=1.35, ls="--")
        estimates = panels[key]["estimates"]
        for y, (p, label) in enumerate(phases.items()):
            if p not in estimates:
                ax.text(
                    0,
                    y,
                    "未设置",
                    color=MUTED,
                    ha="center",
                    va="center",
                    bbox={"facecolor": "white", "edgecolor": "none"},
                )
                continue
            r = estimates[p]
            lo, hi = r["ci_pp"]
            value = r["pp"]
            col = [TEAL, BLUE, "#9f5726"][j]
            ax.plot([lo, hi], [y, y], color=col, lw=2.5, solid_capstyle="round")
            ax.scatter([value], [y], s=70, color=col, zorder=3, edgecolor="white", lw=1)
            ax.text(
                value,
                y - 0.16,
                f"{value:+.2f}",
                ha="center",
                va="bottom",
                color=NAVY,
                fontsize=10,
            )
        ax.set_ylim(2.48, -0.62)
        ax.set_xlim(-m, m)
        ax.set_yticks(list(range(3)), list(phases.values()))
        ax.set_xticks(range(-m, m + 1, step))
        t = report["tests"][key]
        ax.text(
            0.5,
            -0.30,
            f"主检验 {t['pp']:+.2f} 点    p = {t['video_sign_flip_p']:.3g}",
            transform=ax.transAxes,
            ha="center",
            color=NAVY,
            fontsize=10,
        )
    fig.text(
        0.055,
        0.102,
        "点为各延迟下的准确率差。线为按整段视频重采样的 95% 区间。三项主检验的双侧 p 值来自视频级符号翻转，图中未作多重校正。",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.05,
        "主检验从左到右依次为 30 秒的配额差、30 秒与 600 秒的读法差之差、30 秒与 60 秒的换帧差之差。提问时刻由标注设定。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    render(a.src, a.out)
