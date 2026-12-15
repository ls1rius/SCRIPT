"""Exact hit deltas at fixed budget, separated by how much evidence survived storage."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def render():
    prior = read(ROOT / "workdirs/online-diverse-read-20261213-r1/report.json")
    groups = read(ROOT / "workdirs/online-hit-certificate-20261213-r1/report.json")
    assert all(x["complete"] for x in [prior, groups])
    setup()
    fig = plt.figure(figsize=(12, 5.4))
    fig.text(
        0.05,
        0.89,
        "同样读取 16 张图，分散选帧对单帧证据不利",
        weight="bold",
        fontsize=19,
    )
    fig.text(
        0.05,
        0.81,
        "与直接检索相比，按标注区间内已存画面数量拆分净命中变化。下图按题计数，衡量时间定位。",
        fontsize=11,
        color=MUTED,
    )
    for j, (key, title) in enumerate([("nlq", "Ego4D NLQ"), ("lv", "LVBench")]):
        ax = fig.add_axes([0.102 + j * 0.478, 0.253, 0.373, 0.421])
        g = groups[key]["groups"]
        stats = groups[key]["stats"]["4"]
        n = stats["n"]
        ax.set_title(
            f"{title}    /    {n:,} 题", loc="left", pad=15, weight="bold", fontsize=13
        )
        for name, c, off, label in [
            ("hybrid", TEAL, 0.17, "联合选择"),
            ("protected", BLUE, -0.17, "先保护连续区间"),
        ]:

            def delta(group, method=name):
                return group["totals"][method] - group["totals"]["raw"]

            assert sum(delta(v) for v in g.values()) == delta(stats)
            if name == "hybrid":
                assert delta(stats) == prior[key]["tests"]["raw"]["net"]
            values = [delta(g[t]) for t in ["four_plus", "two_three", "one"]]
            ys = [i + off for i in range(3)]
            ax.barh(ys, values, height=0.29, color=c, label=label)
            for y, v in zip(ys, values, strict=True):
                ax.text(
                    v + (0.65 if v >= 0 else -0.65),
                    y,
                    f"{v:+d}",
                    color=c,
                    va="center",
                    ha="left" if v >= 0 else "right",
                )
        ax.grid(False)
        ax.grid(True, axis="x")
        ax.axvline(0, color=MUTED, lw=1)
        ax.set(
            xlim=(-17, 27),
            xticks=[-10, 0, 10, 20],
            yticks=[0, 1, 2],
            yticklabels=["至少 4 张", "2 至 3 张", "仅 1 张"],
            xlabel="净命中变化（题）",
        )
        if j == 0:
            fig.legend(
                *ax.get_legend_handles_labels(),
                loc="lower left",
                bbox_to_anchor=(0.038, 0.008),
                ncol=2,
                frameon=False,
            )
    fig.text(
        0.419,
        0.048,
        "两组未存到画面的 8 题和 365 题均未命中，已计入总数。",
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/diverse_read.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    render()
