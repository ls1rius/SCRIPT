"""Visualize matched retrieval and geometric coverage, with video intervals."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw(root):
    setup()
    z = read(root / "retrieval.json")
    fig = plt.figure(figsize=(12.0, 5.7))
    fig.text(
        0.05, 0.89, "把 16 张图选得更分散，会更贴合问题吗？", size=18, weight="bold"
    )
    fig.text(
        0.05,
        0.815,
        "视觉与时间联合选择相对直接检索的变化，单位为百分点。横线为按源视频重采样的 95% 区间。",
        size=11,
        color=MUTED,
    )
    rows = [
        ("own", "本题命中", TEAL),
        ("donor", "其他题选图的命中", BLUE),
        ("match", "本题减其他题", "#a64a2b"),
        ("geometry", "随机区间覆盖", MUTED),
        ("strict", "两题严格配对净命中", "#a64a2b"),
    ]
    for ix, (k, name) in enumerate([("nlq", "Ego4D NLQ"), ("lv", "LVBench")]):
        data = z[k]
        r = data["stats"]["hybrid"]
        ax = fig.add_axes([0.204 + 0.394 * ix, 0.225, 0.33, 0.445])
        ax.set_title(
            f"{name}    {data['questions']:,} 题，{data['pairs']:,} 对",
            fontsize=12,
            loc="left",
            weight="bold",
            pad=15,
        )
        ax.set(
            ylim=(-0.5, 4.5),
            xlim=(-12.5, 19),
            xticks=[-10, -5, 0, 5, 10, 15],
            yticks=[4, 3, 2, 1, 0],
            yticklabels=[n if not ix else "" for _, n, _ in rows],
        )
        ax.tick_params(axis="y", labelsize=11, pad=10)
        ax.grid(False)
        ax.axvline(0, color="#93a7b3", lw=1.2)
        ax.axhspan(1.55, 2.45, color="#f8f0ea", zorder=0)
        for j, (t, _, c) in enumerate(rows):
            rec = r["delta"] if t == "strict" else r["query"][t]["change"]
            lo, hi = rec["ci"]
            ax.hlines(4 - j, lo, hi, color=c, lw=2)
            ax.scatter(rec["pp"], 4 - j, s=55, color=c, zorder=4)
            ax.text(
                max(0.5, hi + 0.55),
                4 - j,
                f"{rec['pp']:+.2f}",
                va="center",
                color=c,
                size=10,
                weight="bold",
            )
    fig.text(
        0.05,
        0.087,
        "严格配对要求两题都命中各自的标注区间、都未命中对方区间。净命中扣除完全相反的情况。",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.038,
        "前四行按问题计，最后一行按标注区间互不重叠的题对计。所有结果仅评估时间定位。",
        size=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/reciprocal.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
