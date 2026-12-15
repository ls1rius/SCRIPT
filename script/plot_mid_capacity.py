"""Plot paired effects and sensitivity to tie resolution without reading video."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw():
    main = read(ROOT / "workdirs/online-mid-capacity-20261213-r1/report.json")
    check = read(ROOT / "workdirs/online-mid-ties-20261213-r1/report.json")
    assert main["complete"] and check["complete"]
    setup()
    fig = plt.figure(figsize=(11.6, 5))
    fig.text(
        0.05,
        0.885,
        "同样读 16 张图，记忆从 64 槽扩至 192 槽",
        fontsize=19,
        weight="bold",
    )
    fig.text(
        0.05,
        0.806,
        "LVBench 同一批 83 段视频、1,274 题，图像存储从 1 MiB 增至 3 MiB。图中为变化量及按视频重采样的 95% 区间。",
        color=MUTED,
        fontsize=10.5,
    )
    for j, (metric, title) in enumerate(
        [
            ("late", "按题检索的准确率变化"),
            ("interaction", "按题检索相对同片错配的优势变化"),
        ]
    ):
        ax = fig.add_axes([0.102 + 0.472 * j, 0.285, 0.36, 0.356])
        ax.set_title(title, loc="left", fontsize=13, pad=15, weight="bold")
        ax.grid(False)
        ax.grid(True, axis="x")
        ax.axvline(0, color=MUTED, lw=1)
        for i, (mode, c) in enumerate([("32b", TEAL), ("7b", BLUE)]):
            v = main["by_reader"][mode]["tests"][metric]
            w = check["stats"][mode][metric]["fp_ties"]
            for off, value, (lo, hi), marker in [
                (0.14, v["pp"], v["ci_pp"], "o"),
                (-0.14, w["pp"], w["ci"], "D"),
            ]:
                ax.errorbar(
                    value,
                    i + off,
                    xerr=[[value - lo], [hi - value]],
                    fmt=marker,
                    ms=6,
                    capsize=3,
                    color=c,
                    mfc=c if marker == "o" else "white",
                )
                ax.text(
                    hi + 0.28,
                    i + off,
                    f"{value:+.2f}",
                    color=c,
                    va="center",
                    fontsize=10,
                )
        ax.set(
            xlim=(-3.5, 10.1),
            xticks=range(-2, 10, 2),
            ylim=(-0.5, 1.5),
            yticks=[0, 1],
            yticklabels=["32B", "7B"],
            xlabel="百分点",
        )
    fig.text(
        0.05,
        0.061,
        "实心圆按默认选项顺序裁决同分，空心菱形用末层 FP32 投影裁决同分。错配时给出同一视频内另一道题选出的 16 张图。",
        color=MUTED,
        fontsize=10.5,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/mid_capacity.png", dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    draw()
