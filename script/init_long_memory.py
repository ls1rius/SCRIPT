"""Prepare LVBench metadata with the exact hashes used by the study."""

import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fetch_online_pilot import fetch
from script.run_online_pilot import reader


def initialize(root):
    root.mkdir(parents=True, exist_ok=False)
    for filename, digest in [
        (
            "nested-study.json",
            "4af774de44c2eab9def0dd55ec53b76c85f1853bc759e112fb6d2fda00928171",
        ),
        (
            "archives.json",
            "97206a08cc5314c712e7a5760707b8499680a9c99421e0d353d1cf4adaba9a25",
        ),
        (
            "members.json",
            "d7708aeea80fbb045b07e723572483576612e1ba3f8e386b2486e67a0c500a31",
        ),
    ]:
        src = ROOT / "docs/history/lvbench_manifest" / filename
        if reader.sha(src) != digest:
            raise ValueError(filename)
        shutil.copyfile(src, root / filename)
    fetch(
        "zai-org/LVBench",
        "video_info.meta.jsonl",
        root / "lv.jsonl",
        "a3042f766f568d457e2a91a30cdcf32a886c5421226eefa98a006ffaae038d8f",
    )
    records = [
        json.loads(line) for line in (root / "lv.jsonl").read_text().splitlines()
    ]
    assert len(records) == 103 and sum(len(row["qa"]) for row in records) == 1549


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--series", type=Path, required=True)
    initialize(ap.parse_args().series.resolve())
