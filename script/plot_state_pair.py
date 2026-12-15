"""Observed query failures and clustered effects of the learning-based writer."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw(root):
    setup()
    cfg = read(root / "design.json")
    w = read(ROOT / cfg["source"] / "report.json")["stats"]
    q = read(root / "report.json")["stats"]["all"]
    fig = plt.figure(figsize=(11.5, 5.1))
    fig.text(0.045, 0.89, "变化有没有存下，按物体能不能找回？", weight="bold", size=18)
    fig.text(
        0.045,
        0.813,
        "Ego4D 局部验证集    /    3 分钟视频    /    1 MiB 持久记忆    /    每 6 秒保留 1 对图",
        size=11,
        color=MUTED,
    )
    ax = fig.add_axes([0.18, 0.24, 0.35, 0.39])
    data = [
        w["all"]["comparisons"]["motion"],
        w["aligned"]["comparisons"]["motion"],
        w["enclose"]["comparisons"]["motion"],
        q["motion"],
    ]
    ax.set_title(
        "学习策略相对最大画面变化的提升", loc="left", weight="bold", size=12, pad=17
    )
    ax.set(
        xlim=(-1, 8.6),
        ylim=(-0.6, 3.6),
        yticks=[3, 2, 1, 0],
        yticklabels=[
            "跨过变化时刻",
            "端点各偏差 ≤ 0.5 秒",
            "完整包住前后状态",
            "按物体检索前 8 对",
        ],
        xticks=[0, 2, 4, 6, 8],
        xlabel="百分点",
    )
    ax.axvline(0, color=MUTED, linewidth=1)
    for j, x in enumerate(data):
        y = 3 - j
        a, b = x["ci"]
        col = TEAL if a > 0 else BLUE
        ax.plot([a, b], [y, y], color=col, lw=2)
        ax.scatter(x["pp"], y, color=col, zorder=4)
        ax.text(b + 0.2, y, f"{x['pp']:+.2f}", va="center", color=col, size=10)
    right = fig.add_axes([0.62, 0.24, 0.34, 0.39])
    right.set_title(
        "学习策略下的 797 个物体查询", weight="bold", loc="left", size=12, pad=17
    )
    right.set(xlim=(0, 475), ylim=(-0.55, 2.69))
    right.set_axis_off()
    t = q["totals"]["learned"]
    for i, (label, n, c) in enumerate(
        [
            ("没有存下对应变化", q["n"] - t["30"], MUTED),
            ("已经存下，前 8 对未命中", t["30"] - t["8"], BLUE),
            ("前 8 对命中", t["8"], TEAL),
        ]
    ):
        y = 2 - i
        right.barh(y, n, height=0.37, color=c)
        right.text(0, y + 0.31, label, va="bottom")
        right.text(n + 10, y, str(n), va="center", color=c, weight="bold")
    fig.text(
        0.045,
        0.045,
        "横线为按源视频重采样的 95% 区间。前三行按标注时刻统计，最后一行按片段与物体类别统计。命中只表示时间覆盖。",
        size=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/state_pair.png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
