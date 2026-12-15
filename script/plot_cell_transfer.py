"""Display within-dataset effects of changing the retrieval grid."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def render(root, out):
    setup()
    result = read(root / "report.json")
    assert result["complete"]
    fig = plt.figure(figsize=(11, 6.2))
    fig.text(
        0.045,
        0.913,
        "扩大候选缓存后，问题与画面的匹配有多大作用？",
        weight="bold",
        fontsize=18,
    )
    fig.text(
        0.045,
        0.848,
        "从 64 槽增至 192 槽，每题仍读 16 张。横轴为时间区间命中率变化，单位为百分点。",
        color=MUTED,
    )
    labels = [
        ("own", "capacity", "本题检索"),
        ("other", "capacity", "同片异题平均"),
        ("paired", "capacity", "两者差值的变化"),
        ("own", "index", "增加候选，保留代表图"),
        ("own", "pixels", "改读各段得分最高图"),
        ("own", "repeat", "允许每段读多张"),
    ]
    for i, (key, title) in enumerate([("lv", "LVBench"), ("nlq", "Ego4D NLQ")]):
        x = result[key]["stats"]["all"]
        ax = fig.add_axes([0.233 + 0.39 * i, 0.20, 0.319, 0.53])
        ax.set_title(f"{title}   /   {x['n']:,} 题", fontsize=13, pad=12, loc="left")
        ax.set_yticks([])
        ax.set_xticks([-10, -5, 0, 5, 10, 15])
        ax.set_xlim(-11, 24)
        ax.set_ylim(-0.5, 5.6)
        ax.grid(False)
        ax.grid(axis="x")
        ax.axvline(0, lw=1, color=NAVY, alpha=0.6)
        ax.axhline(2.5, lw=1, color="#a7b9c8")
        for j, (arm, k, label) in enumerate(labels):
            y = 5 - j
            z = x[arm][k]
            v = z["mean"] * 100
            l, r = [n * 100 for n in z["ci"]]
            color = [BLUE, MUTED, TEAL][j] if j < 3 else BLUE
            if not i:
                ax.text(
                    -12,
                    y,
                    label,
                    ha="right",
                    va="center",
                    weight="bold" if j == 2 else "normal",
                )
            ax.plot([l, r], [y, y], lw=2.5, color=color)
            ax.scatter([v], [y], s=48, color=color, zorder=3)
            ax.text(r + 1, y, f"{v:+.2f}", va="center", color=color, fontsize=10)
    fig.text(
        0.045,
        0.084,
        "下三行依次分解本题检索的总变化。线段表示按来源视频重采样的 95% 区间。",
        color=MUTED,
        fontsize=10,
    )
    fig.text(
        0.045,
        0.037,
        "每题与同片其余问题逐一错配后取平均。两套数据的采样率和时长不同，只比较各自内部的变化。",
        color=MUTED,
        fontsize=10,
    )
    fig.savefig(out, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    render(a.root, a.out)
