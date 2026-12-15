"""Half-prefix schedules and their actual annotation hit rates on LVBench."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def draw(root):
    setup()
    info = read(root / "lv.json")
    # The recording nearest the cohort median, with deterministic tie breaking.
    ordered = sorted((v["n"], k) for k, v in info["videos"].items())
    n, key = ordered[len(ordered) // 2]
    vid = info["videos"][key]
    labels = ["普通 11 槽", "复现网格 11 槽", "覆盖前半段 11 槽", "精确网格 14 槽"]
    tags = ("S11", "Q11", "H11", "E16")
    colors = [MUTED, BLUE, TEAL, "#9b6924"]
    fig = plt.figure(figsize=(12.2, 5.9))
    fig.text(
        0.046, 0.90, "把 8 张图都留给前半段，能多看到哪些事件？", size=18, weight="bold"
    )
    fig.text(
        0.047,
        0.82,
        "LVBench    /    83 段长视频，1,262 道有时间标注的题。命中表示至少一张读出图落入标注时段。",
        color=MUTED,
        size=11,
    )
    ax = fig.add_axes([0.18, 0.27, 0.39, 0.39])
    ax.set_title("一段时长居中的视频", loc="left", pad=19, size=12, weight="bold")
    ax.axvspan(0, 50, facecolor="#eaf4f2")
    ax.axvline(50, color=TEAL, ls="--", lw=1)
    ax.grid(False)
    for j, (tag, c) in enumerate(zip(tags, colors, strict=True)):
        y = 3 - j
        t = [v * 100 / n for v in vid["times"][tag]]
        ax.hlines(y, 0, 100, color="#d4dbdf", lw=1)
        ax.scatter(t, [y] * len(t), marker="|", s=220, lw=3, color=c, zorder=3)
    ax.set(
        yticks=[3, 2, 1, 0],
        yticklabels=labels,
        xlim=(-1, 100),
        ylim=(-0.56, 3.56),
        xticks=[0, 25, 50, 75, 100],
        xlabel="采样进度（%）",
    )
    ax = fig.add_axes([0.65, 0.27, 0.31, 0.39])
    ax.set_title("各组命中题数", loc="left", pad=19, size=12, weight="bold")
    ax.set(
        xlim=(0, 310),
        ylim=(-0.56, 3.56),
        yticks=[],
        xticks=[0, 100, 200, 300],
        xlabel="题数",
    )
    ax.grid(False)
    ax.grid(axis="x")
    for j, (tag, c) in enumerate(zip(tags, colors, strict=True)):
        a, b = [info["summary"][s]["hits"][tag] for s in ("early", "all")]
        y = 3 - j
        ax.barh(y, b, height=0.52, color="#dde3e9")
        ax.barh(y, a, height=0.52, color=c)
        ax.text(a - 7, y, str(a), ha="right", va="center", color="white", weight="bold")
        ax.text(b + 6, y, str(b), va="center", color=NAVY)
    fig.text(0.046, 0.062, "竖线表示读出位置。浅绿底为前半段。", color=MUTED, size=10)
    fig.text(
        0.49,
        0.062,
        "彩色条表示完全位于前半段的事件命中数，灰色部分计入其余事件。",
        color=MUTED,
        size=10,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/half_gap.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(ROOT / "workdirs/online-half-gap-20261213-r1")
