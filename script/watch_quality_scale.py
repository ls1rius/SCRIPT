"""Track the adaptive, random and uniform matched quality arms."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_quality_scale import report
from script.watch_webp_grid import watch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    watch(
        p.parse_args().out.resolve(),
        aggregate=report,
        shards=2,
        title="32B 读者画质分配复核",
        overview="固定 7B 的视觉输入与提示。每题用 1,344 个视觉 token。",
        detail="每题比较三种分配方式。",
        labels=(
            ("target", "按需"),
            ("greedy", "有空间就用"),
            ("uniform", "均分"),
        ),
        logs=("start.log",),
    )
