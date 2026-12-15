"""Compare exact same lexical search at several physical representations."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, TEAL, plt, read, setup


def draw(root):
    setup()
    r = read(root / "ablation.json")
    fig = plt.figure(figsize=(11.6, 5.5))
    fig.text(0.05, 0.89, "同样的 1 KiB，怎样让更多事件可查？", size=18, weight="bold")
    fig.text(
        0.05,
        0.813,
        "Ego4D 人工叙述    /    90 个片段    /    1,253 个自然语言问题    /    每条记录都计入时间和内容",
        size=11,
        color=MUTED,
    )
    variants = ["raw", "literal", "literal_delta", "table", "table_delta", "all"]
    labels = [
        "压缩原句",
        "精简文本",
        "精简文本 + 时间差",
        "共享词表",
        "共享词表 + 时间差",
        "不限容量参照",
    ]
    for i, (f, title, lim) in enumerate(
        [("counts", "保留下来的事件条数", 15400), ("totals", "首条定位命中数", 295)]
    ):
        ax = fig.add_axes([0.207 + i * 0.405, 0.21, 0.335, 0.485])
        ax.set_title(title, loc="left", pad=13, size=12, weight="bold")
        ax.set(
            xlim=(0, lim),
            ylim=(-0.6, 5.6),
            yticks=list(range(5, -1, -1)),
            yticklabels=labels if i == 0 else [],
            xticks=[],
        )
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        for j, k in enumerate(variants):
            v = r[f][k]
            c = TEAL if k == "table_delta" else "#b4c5cf" if k == "all" else BLUE
            ax.barh(5 - j, v, color=c, height=0.53)
            ax.text(v + 0.02 * lim, 5 - j, f"{v:,}", va="center", size=11)
    fig.text(
        0.05,
        0.091,
        "同一词面检索规则。首条返回时刻落在参考区间向两侧各扩展 2 秒的范围内，计为命中。",
        size=10,
        color=MUTED,
    )
    fig.text(
        0.05,
        0.043,
        "共享词表和精简文本只保留检索用词，丢失语序和部分关系。此处没有测试视觉识别或问答准确率。",
        size=10,
        color=MUTED,
    )
    fig.savefig(ROOT / "docs/history/lvbench_manifest/structured_events.png", dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    draw(Path(sys.argv[1]))
