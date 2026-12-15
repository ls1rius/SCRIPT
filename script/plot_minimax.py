"""Visualize the verified hit guarantee and an explicit eight-slot cycle."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup
from script_core.minimax_prefix import target, verify


def draw():
    setup()
    data = read(ROOT / "workdirs/online-minimax-20261213-r1/theorem.json")["cycles"]
    tables = {int(k): tuple(tuple(v) for v in row["table"]) for k, row in data.items()}
    caps = list(range(8, 15))
    hits = [verify(tables[k], k) for k in caps]
    fig = plt.figure(figsize=(12, 5.6))
    fig.text(
        0.05,
        0.89,
        "提问时刻未知，留多少张图才能保证找回早段目标？",
        size=18,
        weight="bold",
    )
    fig.text(
        0.05,
        0.80,
        "每到一帧可保留或淘汰，淘汰后不能回看。目标是当前 16 点采样网格中最早的 8 个位置。",
        color=MUTED,
    )
    left = fig.add_axes([0.08, 0.24, 0.30, 0.40])
    left.set_title(
        "任意时刻都能保证的命中数", loc="left", pad=17, size=12, weight="bold"
    )
    left.step(caps, hits, where="post", lw=2.5, color=BLUE)
    left.scatter(caps, hits, s=67, color=BLUE, zorder=3)
    left.set(
        xlim=(7.65, 14.35),
        ylim=(4.65, 8.36),
        xticks=caps,
        yticks=[5, 6, 7, 8],
        xlabel="可用图像槽数",
    )
    right = fig.add_axes([0.5, 0.24, 0.45, 0.40])
    right.set_title("8 槽策略的一个周期", loc="left", pad=17, size=12, weight="bold")
    right.grid(False)
    right.grid(True, axis="y")
    for j, n in enumerate([16, 17, 24, 25, 32]):
        live = set(tables[8][n - 1])
        goal = set(target(n))
        for ids, marker, col in [
            (live & goal, "o", TEAL),
            (live - goal, "s", "#bdc9d0"),
            (goal - live, "x", "#b85121"),
        ]:
            right.scatter(
                sorted(ids), [4 - j] * len(ids), marker=marker, s=45, color=col
            )
        right.text(26, 4 - j, f"命中 {len(goal & live)} 张", va="center", fontsize=10)
    right.set(
        yticks=range(5),
        yticklabels=[f"第 {n} 帧" for n in [32, 25, 24, 17, 16]],
        xticks=range(0, 25, 4),
        xlim=(-1, 31),
        ylim=(-0.5, 4.5),
        xlabel="原始帧序号（从 0 开始）",
    )
    fig.text(
        0.055,
        0.047,
        "保证只涉及帧的位置，未计入压缩失真与问答难度。",
        size=10,
        color=MUTED,
    )
    for x, name, marker, col in [
        (0.51, "保留且命中", "o", TEAL),
        (0.67, "保留的其他帧", "s", "#abbac4"),
        (0.84, "未保留的目标帧", "x", "#b85121"),
    ]:
        right.scatter(
            x,
            0.056,
            transform=fig.transFigure,
            clip_on=False,
            marker=marker,
            color=col,
            s=45,
        )
        fig.text(x + 0.012, 0.047, name, fontsize=10, color=MUTED)
    fig.savefig(ROOT / "docs/history/lvbench_manifest/minimax.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    draw()
