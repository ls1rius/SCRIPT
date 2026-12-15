"""Paired changes from the same 64-image LVBench control."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw():
    eq = read(ROOT / "workdirs/online-equal-scale-20261213-r1/report.json")
    mid = read(ROOT / "workdirs/online-mid-capacity-20261213-r1/report.json")
    tie = read(ROOT / "workdirs/online-mid-ties-20261213-r1/report.json")
    assert all(r["complete"] for r in [eq, mid, tie])
    setup()
    fig = plt.figure(figsize=(11.8, 5.7))
    fig.text(
        0.045,
        0.89,
        "从 64 张增至 192 张时，存储预算改变了多少收益？",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.045,
        0.817,
        "LVBench 的 83 段视频、1,274 题。基线存 64 张高质量图。三种配置均按问题选 16 张，图示按视频重采样的 95% 区间。",
        color=MUTED,
        fontsize=10.5,
    )
    for j, (k, ref, title) in enumerate(
        [
            ("direct", "late", "问答准确率变化"),
            ("interaction", "interaction", "本题选帧相对同片错配的优势变化"),
        ]
    ):
        ax = fig.add_axes([0.185 + 0.409 * j, 0.225, 0.358, 0.451])
        ax.set_title(title, loc="left", fontsize=12.5, pad=13, weight="bold")
        ax.grid(False)
        ax.grid(True, axis="x")
        ax.axvline(0, color=MUTED, lw=1)
        ax.axhline(1.5, color=MUTED, lw=0.7, alpha=0.3)
        labels = []
        for i, mode in enumerate(["32b", "7b"]):
            a = eq["by_reader"][mode]
            b = mid["by_reader"][mode]["tests"][ref]
            w = tie["stats"][mode][ref]["fp_ties"]
            v = a["all"]["tests"][k]
            assert (
                v["net"]
                - a["all"]["tests"]["quality" + ("_interaction" if j else "")]["net"]
                == b["net"]
            )
            for row, (main, check, color, name) in enumerate(
                [
                    (v, a["fp"]["tests"][k], TEAL, "压缩  1 MiB"),
                    (b, w, BLUE, "高清  3 MiB"),
                ]
            ):
                y = 3 - 2 * i - row
                labels.append(f"{mode.upper()}    {name}")
                for dy, result, mark in [(0.135, main, "o"), (-0.135, check, "D")]:
                    x = result["pp"]
                    lo, hi = result["ci_pp"] if "ci_pp" in result else result["ci"]
                    ax.errorbar(
                        x,
                        y + dy,
                        xerr=[[x - lo], [hi - x]],
                        fmt=mark,
                        ms=5,
                        capsize=2.8,
                        color=color,
                        mfc=color if mark == "o" else "white",
                    )
                    ax.text(
                        hi + 0.23,
                        y + dy,
                        f"{x:+.2f}",
                        color=color,
                        va="center",
                        fontsize=9.5,
                    )
        ax.set(
            xlim=(-4, 10.4),
            xticks=range(-4, 10, 2),
            ylim=(-0.56, 3.56),
            yticks=[3, 2, 1, 0],
            yticklabels=labels if not j else [""] * 4,
            xlabel="百分点",
        )
    fig.text(
        0.045,
        0.045,
        "实心圆按默认顺序裁决同分，空心菱形用末层 FP32 投影裁决同分。预算取近似值。192 张配置查询时需编码三倍图像。",
        color=MUTED,
        fontsize=10.4,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/equal_scale.png", dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    draw()
