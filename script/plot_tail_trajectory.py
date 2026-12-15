"""Dense empirical recall and endpoint readout gains without horizon subsampling."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.plot_deferred_transfer import BLUE, MUTED, NAVY, TEAL, plt, read, setup


def draw(root, ep, out):
    a = read(root / "report.json")
    b = read(ep / "report.json")
    assert a["complete"] and b["complete"]
    s = a["stats"]["all"]
    assert s["n"] == 556
    setup()
    fig = plt.figure(figsize=(12, 6.1))
    fig.text(
        0.043,
        0.913,
        "同一事件结束后，画面还能留存和读出多久？",
        fontsize=18,
        weight="bold",
    )
    fig.text(
        0.044,
        0.839,
        "LVBench   /   81 段视频，556 道题，每秒测一次，共 334,156 次。图中按标注区间命中统计。",
        color=MUTED,
    )
    ax = fig.add_axes([0.072, 0.262, 0.417, 0.432])
    ax.set_title("可用与实际读出的命中率（%）", loc="left", pad=14)
    ax.set_xlim(0, 600)
    ax.set_ylim(0, 103)
    ax.set_xticks([0, 120, 240, 360, 480, 600])
    ax.set_xlabel("事件结束后的秒数")
    ax.axvspan(0, 31, color=BLUE, alpha=0.07)
    for k, c in [("available", NAVY), ("global", TEAL), ("adaptive", BLUE)]:
        ax.plot(
            np.arange(601),
            np.array(s["curves"][k]) * 100 / s["n"],
            color=c,
            lw=1.5 if k == "available" else 1.2,
        )
    ax = fig.add_axes([0.593, 0.262, 0.36, 0.432])
    ax.set_title("相对全局检索的早问命中变化（百分点）", loc="left", pad=14)
    ax.axhline(0, color=NAVY, lw=0.8)
    ax.set_xlim(0, 31)
    ax.set_xticks([0, 8, 16, 24, 31])
    ax.set_xlabel("事件结束后的秒数")
    for k, c in [("adaptive", BLUE), ("endpoint", "#AE5C25")]:
        ref = np.array(s["curves"]["global"][:32])
        if k == "adaptive":
            v = np.array(s["curves"][k][:32])
        else:
            v = sum(np.asarray(d["curves"][k]) for d in b["stats"].values())
            assert np.array_equal(
                ref, sum(np.asarray(d["curves"]["global"]) for d in b["stats"].values())
            )
        ax.plot(
            np.arange(32), (v - ref) * 100 / s["n"], color=c, lw=1.7, marker="o", ms=2.8
        )
    for x, k, c in [
        (0.045, "192 槽仍有图", NAVY),
        (0.27, "全局按题检索 16 张", TEAL),
        (0.52, "近期四段各保留至少一张", BLUE),
        (0.795, "固定历史、平衡间隔", "#AE5C25"),
    ]:
        fig.text(x, 0.082, "●  " + k, color=c, fontsize=10.5)
    fig.savefig(out, dpi=175)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--ep", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    draw(a.root, a.ep, a.out)
