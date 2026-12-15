"""Reproduce or validate the external bounded RGB replay, one source archive at a time."""

import argparse
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.build_long_memory import fetch
from script.report_overflow_transfer import aggregate, check
from script.report_overflow_transfer import run as summarize
from script.run_overflow_transfer import read, run, spec, write


def replay(root, workers, check_only=False):
    manifest = ROOT / "docs/history/lvbench_manifest/overflow_transfer_design.json"
    if not check_only:
        root.mkdir(exist_ok=True, parents=True)
        if not (root / "design.json").exists():
            shutil.copyfile(manifest, root / "design.json")
    hist, groups = spec(root)
    archives = read(hist / "archives.json")
    for tag, items in groups.items():
        if not (root / (tag + "_done.json")).exists():
            if check_only:
                print(tag, "incomplete", flush=True)
                continue
            if tag != "ego":
                folder = root / "archives"
                folder.mkdir(exist_ok=True)
                fetch(folder, tag, archives[tag])
                write(folder / (tag + ".ready"), archives[tag])
            run(root, tag, workers)
        rows = check(root, hist, tag, items)
        stats = aggregate(rows)
        print(tag, stats, flush=True)
        if check_only:
            assert read(root / (tag + "_report.json"))["stats"] == stats
    if not check_only:
        summarize(root, False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument(
        "--check-completed",
        action="store_true",
        help="Validate published groups without writing or downloading data.",
    )
    a = p.parse_args()
    replay(a.out.resolve(), a.workers, a.check_completed)
