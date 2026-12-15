"""Track the adaptive, random and uniform matched quality arms."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_prefix_credits import report
from script.watch_webp_grid import watch

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    watch(
        p.parse_args().out.resolve(),
        aggregate=report,
        title="1 MiB 单份图像的空间分配",
        overview="83 段视频回放完毕。[逐段核查](replay.json)",
        detail="每题检查两种分配策略。",
        labels=(
            ("target", "按需"),
            ("greedy", "有空间就用"),
            ("uniform", "均分"),
        ),
        logs=("replay.log", "codec.log", "qa.log"),
    )
