"""Separate counterfactual timing coverage from actual held-out reader results."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup

RUST = "#ac522a"


def render(root, out):
    setup()
    geo = read(root / "geometry.json")
    data = read(root / "report.json")
    assert data["complete"] and read(root / "answers_check.json")["verified"] == 281
    totals = data["totals"]
    fig = plt.figure(figsize=(13.9, 6.3), facecolor="white")
    fig.text(
        0.055,
        0.92,
        "逐题改变提问时刻后，事件画面的存储、读取与答题表现",
        fontsize=19,
        fontweight="bold",
    )
    fig.text(
        0.055,
        0.855,
        "LVBench    /    43 段中 42 段有合格问题    /    281 题在三档延迟下分别作答    /    每次读取 16 张图",
        color=MUTED,
    )
    arms = [
        ("W8", TEAL, "W8 全局检索"),
        ("W32", BLUE, "W32 全局检索"),
        ("uniform", RUST, "W32 近期均匀"),
    ]
    ax = fig.add_axes([0.071, 0.274, 0.339, 0.42])
    ax.set_title("A   遍历早问时刻的覆盖率（模拟）", loc="left", fontsize=13, pad=15)
    for key, col, lab in arms:
        vals = [100 * v[key] / 281 for v in geo["by_age"]]
        ax.plot(
            range(32),
            vals,
            color=col,
            ls="--" if key == "W32" else "-",
            marker="o",
            ms=3.2,
            lw=1.7,
            label=lab if key == "uniform" else lab.split()[0] + " 存储覆盖",
        )
    ax.set_ylim(60, 104)
    ax.set_yticks(range(60, 101, 10), [f"{n}%" for n in range(60, 101, 10)])
    ax.set_xticks([0, 4, 8, 12, 16, 20, 24, 28, 31])
    ax.set_xlim(-0.5, 31.5)
    ax.set_xlabel("距标注结束的秒数")
    ax.legend(fontsize=8.5, ncol=1, loc="lower left", frameon=False, labelspacing=0.22)
    for index, (field, title) in enumerate(
        [("hits", "B   读出命中的题数"), ("ok", "C   答对的题数")]
    ):
        chart = fig.add_axes([0.477 + 0.269 * index, 0.274, 0.224, 0.42])
        chart.set_title(title, fontsize=13, loc="left", pad=15)
        xs = [0, 1, 2]
        for j, (a, col, label) in enumerate(arms):
            vals = [totals[field][phase + "_" + a] for phase in ("R0", "R32", "R568")]
            x = [t + (j - 1) * 0.258 for t in xs]
            chart.bar(x, vals, 0.237, color=col, label=label)
            for t, n in zip(x, vals, strict=True):
                chart.text(t, n + 4, str(n), ha="center", fontsize=9, color=NAVY)
        chart.set_xticks(xs, ["0–31", "32–63", "568–599"])
        chart.set_xlabel("延迟范围（秒）")
        chart.set_ylim(0, 310 if field == "hits" else max(totals["ok"].values()) + 25)
        if index == 0:
            handles, labels = chart.get_legend_handles_labels()
            fig.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.727, 0.125),
                frameon=False,
                ncol=3,
                fontsize=10,
            )
    fig.text(
        0.055,
        0.088,
        "图 A 对每题遍历全部 32 个早问时刻，蓝绿线表示存到标注窗口，橙线表示均匀读取时命中。图 B、C 使用每题固定的随机偏移。",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.055,
        0.04,
        "图 B、C 每列分母均为 281。同一道题跨延迟配对，只有标注窗口之后的时刻才能提问。延迟档位由实验设定。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    render(a.root, a.out)
