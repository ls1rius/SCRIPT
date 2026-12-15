"""Empirical CDF of actual online retention needs vs final-only accounting."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup

CAP = 1580680


def draw():
    folder = ROOT / "workdirs/online-twin-lossless-20261213-r1"
    r = read(folder / "report.json")
    assert r["complete"] and read(folder / "checked.json")["complete"]
    keys = [u[:-1] for u in r["rows"] if u.endswith("_A")]
    setup()
    fig = plt.figure(figsize=(11.8, 5.4))
    fig.text(
        0.068,
        0.89,
        "只统计最后 8 张图，会低估在线写入的峰值",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.068,
        0.817,
        "TwinPast 350 对视频，每对两支均需装入预算。实线统计全部前缀的最大占用。虚线只统计提问时读出的 8 张。",
        color=MUTED,
        fontsize=10.8,
    )
    ax = fig.add_axes([0.114, 0.205, 0.57, 0.51])
    ax.axvline(CAP / 1e6, color=NAVY, lw=1.2, ls=":")
    ax.text(
        CAP / 1e6, 102.2, "8 张 RGB 的空间上限", color=NAVY, ha="center", fontsize=10
    )
    ax.set(
        ylabel="能够无损保留的视频对（%）",
        xlabel="每支视频的持久存储预算（百万字节）",
        xlim=(0.35, 2.1),
        ylim=(0, 101),
        xticks=np.arange(0.4, 2.1, 0.2),
    )
    ax.set_xlabel("每支视频的持久存储预算（百万字节）", labelpad=8)
    fig.text(0.725, 0.69, "在 1,580,680 字节上限下", fontsize=12, weight="bold")
    for i, (codec, kind, label, color) in enumerate(
        [
            ("plain", "final", "只计最后 8 张", MUTED),
            ("residual", "pooled", "差值 PNG，共享", TEAL),
            ("plain", "pooled", "原始 PNG，共享", BLUE),
            ("plain", "fixed", "原始 PNG，固定", "#AF5529"),
        ]
    ):
        a = np.array(
            sorted(
                max(r["rows"][u + b]["need"][codec][kind] for b in "AB") for u in keys
            )
        )
        count = int((a <= CAP).sum())
        assert r["stats"][codec + "_" + kind]["pairs"] == count
        ax.step(
            np.r_[0, a / 1e6, 2.1],
            np.r_[0, np.arange(1, len(a) + 1), len(a)] * 100 / len(a),
            color=color,
            where="post",
            lw=1.9,
            ls="--" if i == 0 else "-",
        )
        ax.scatter(
            [CAP / 1e6],
            [100 * count / len(a)],
            s=19,
            color=color,
            zorder=3,
            clip_on=False,
        )
        fig.text(0.725, 0.588 - 0.099 * i, label, color=color, fontsize=11)
        fig.text(
            0.949,
            0.588 - 0.099 * i,
            f"{count} 对",
            color=color,
            fontsize=11,
            ha="right",
            weight="bold",
        )
    fig.text(
        0.068,
        0.043,
        "预算计入计数器、图像和槽头。共享允许按图像大小分配空间，固定配额把上限均分给 14 个槽。曲线只比较图中指定的编码。",
        color=MUTED,
        fontsize=10.2,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/twin_lossless.png", dpi=125)
    plt.close(fig)


if __name__ == "__main__":
    draw()
