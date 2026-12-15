"""Show why matching the number of displayed frames does not match timestamps."""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw():
    folder = ROOT / "workdirs/online-twin-capacity-order-20261213-r1"
    qa = read(folder / "7b_report.json")
    replay = read(ROOT / "workdirs/online-twin-rgb-20261213-r1/report.json")
    assert replay["complete"] and qa["complete"]
    cases = read(folder / "7b/cases.json")
    trace = {r["pair"]: r for r in replay["pairs"]}
    assert {r["uid"] for r in qa["rows"]} == set(trace)
    setup()
    fig = plt.figure(figsize=(11.5, 5.25))
    fig.text(
        0.045,
        0.895,
        "同样读 8 张图，两种记忆保留的时间范围不同",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.045,
        0.805,
        "TwinPast 的 350 对视频，7B 读者。两支都答对计 1 分，遍历 720 种统一的并列裁决顺序取平均。",
        fontsize=11,
        color=MUTED,
    )
    ax = fig.add_axes([0.086, 0.247, 0.365, 0.41])
    ax.set_title(
        "从第一张到第八张的读取时刻", loc="left", pad=15, fontsize=13, weight="bold"
    )
    for tag, color, title in [("E", TEAL, "14 槽"), ("A", BLUE, "8 槽")]:
        t = []
        for uid, r in trace.items():
            q = cases[uid + "_A"]
            ts = (
                np.array(q["times"])[q["arms"][tag + "N"]]
                / replay["rows"][uid + "_A"]["end"]
            )
            assert ts[-1] == r[tag]["last"]
            t.append(ts)
        x = np.arange(1, 9)
        y = 100 * np.array(t)
        ax.plot(x, y.mean(0), "-o", color=color, ms=4, label=title)
        ax.fill_between(
            x, *np.quantile(y, [0.25, 0.75], axis=0), color=color, alpha=0.12
        )
        ax.text(
            8.15,
            y[:, -1].mean(),
            f"{y[:, -1].mean():.1f}%",
            color=color,
            va="center",
            fontsize=10,
        )
    ax.set(
        xlim=(0.85, 9.65),
        xticks=x,
        ylim=(-3, 102),
        ylabel="占提问前视频时长的百分比",
        xlabel="正序读出的图像位置",
    )
    ax.legend(frameon=False, loc="upper left", ncol=2)
    ax = fig.add_axes([0.58, 0.247, 0.365, 0.41])
    ax.set_title(
        "正序相对中间六张反序的双支正确率变化",
        loc="left",
        pad=15,
        fontsize=12.5,
        weight="bold",
    )
    ax.grid(False)
    ax.grid(True, axis="x")
    ax.axvline(0, color=MUTED, lw=0.9)
    for i, (key, c) in enumerate(
        [("interaction", MUTED), ("approx", BLUE), ("exact", TEAL)]
    ):
        r = qa["all"]["tests"][key]["common_rule"]
        lo, hi = 100 * np.array(r["ci975"])
        v = 100 * r["mean"]
        ax.errorbar(v, i, xerr=[[v - lo], [hi - v]], color=c, fmt="o", ms=6, capsize=3)
        ax.text(
            v, i + 0.21, f"{v:+.2f}", va="center", ha="center", color=c, fontsize=11
        )
    ax.set(
        xlim=(-5.4, 10.5),
        xticks=range(-4, 11, 2),
        ylim=(-0.5, 2.6),
        yticks=[0, 1, 2],
        yticklabels=["14 减 8", "8 槽", "14 槽"],
        xlabel="百分点",
    )
    fig.text(
        0.045,
        0.046,
        "左图实线为平均值，阴影为中间 50% 的视频对。右图横线为按 329 个题干重采样的 97.5% 区间，正序与反序固定首尾。",
        fontsize=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/twin_capacity.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    draw()
