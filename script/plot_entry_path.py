"""Which localization changes can we see when all nested grid sizes are measured?"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw(grid, nlq, out):
    data = read(grid / "report.json")["stats"]
    baseline = read(ROOT / read(grid / "design.json")["random"] / "report.json")[
        "stats"
    ]
    train = read(nlq / "report.json")["train"]["matched"]
    setup()
    fig = plt.figure(figsize=(12.8, 6))
    fig.text(
        0.04,
        0.91,
        "从 64 到 192 个候选时刻，固定读出 16 张图",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.04,
        0.831,
        "每题至少读出一张标注区间内的图即命中。虚线为保留原 64 张后，随机加入其他候选的精确期望。",
        color=MUTED,
    )
    ticks = np.arange(64, 193, 32)
    for j, (key, label) in enumerate([("lv", "LVBench"), ("nlq", "Ego4D NLQ")]):
        x = data[key]
        y = baseline[key]["all"]["own"]
        n = x["n"]
        ax = fig.add_axes([0.078 + 0.485 * j, 0.263, 0.397, 0.42])
        ax.set_title(label + f"    /    {n:,} 题", loc="left", pad=15)
        ax.set_xlim(63, 193)
        ax.set_xticks(ticks)
        ax.set_xlabel("候选时刻数")
        ax.set_ylabel("定位命中率（%）")
        ax.set_ylim((29, 39) if j == 0 else (49, 63))
        ax.plot(
            range(64, 193),
            100 * np.asarray(y["hits"]) / n,
            color=MUTED,
            ls="--",
            lw=1.6,
        )
        series = 100 * np.asarray(x["own"]["hits"]) / n
        ax.plot(range(64, 193), series, color=TEAL, lw=1.6)
        ax.plot(ticks, series[::32], "o", color=TEAL, ms=4)
        if j:
            ax.plot(
                ticks,
                100 * np.asarray(train["own"]["hits"]) / train["n"],
                marker="s",
                color=BLUE,
                lw=1.5,
                ms=4,
            )
    for x, text, c in [
        (0.064, "●  原时间格点", TEAL),
        (0.28, "--  随机加入候选", MUTED),
        (0.54, "■  Ego4D 另一批 1,011 题，仅测图中五个容量", BLUE),
    ]:
        fig.text(x, 0.077, text, color=c, fontsize=11)
    fig.savefig(out, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for key in ["grid", "nlq", "out"]:
        p.add_argument("--" + key, type=Path, required=True)
    a = p.parse_args()
    draw(a.grid, a.nlq, a.out)
