"""Fetch public benchmark metadata. Add --pilot-videos for the 60-pair video subset only."""

import argparse
import hashlib
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

BENCHMARKS = {
    "younght/TwinPast": {
        "data.jsonl": "f36073ba77565748175741a0e3a11e0bf6536559d6b002ffa43a87016f30542e"
    },
    "hkkkpang/EgoProbe": {
        "questions.json": "032e6bcd4926de3c11b9dfa245ca9f8a55523d8d6f04d605262aaac4efe38b41",
        "annotations.json": "75f14f49922d3e7a9268570c7b2637b667704db32853e3301c9c4449605322d5",
        "streams.json": "2dadb1d60cb37eec4c30284b4d2c708ac4444914ae175ff16335f75fdf6e93aa",
    },
}


def fetch(repo, path, dest, digest=None):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if not dest.exists():
        temp = dest.with_suffix(dest.suffix + ".part")
        url = f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"
        subprocess.run(
            ["curl", "-fsSL", "--max-time", "90", "--retry", "1", url, "-o", str(temp)],
            check=True,
        )
        if digest and hashlib.sha256(temp.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Dataset changed: {url}")
        temp.rename(dest)
    if digest and hashlib.sha256(dest.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Metadata mismatch: {dest}")


def select(rows):
    """Hash order within task and interval-count strata, excluding repeated questions."""

    def key(r):
        return hashlib.sha256(("pilot-1213-" + r["pair_id"]).encode()).digest()

    def multiple(r):
        return sum(map(len, r["evidence_intervals"].values())) > 2

    pilot = []
    seen = set()
    for task in sorted({r["task"] for r in rows}):
        valid = [
            r
            for r in rows
            if r["task"] == task
            and r["evidence_intervals"]
            and all(
                0 <= s < e <= r["t_query"]
                for spans in r["evidence_intervals"].values()
                for s, e in spans
            )
        ]
        multi_count = round(12 * sum(map(multiple, valid)) / len(valid))
        for multi, k in [(True, multi_count), (False, 12 - multi_count)]:
            for r in sorted(valid, key=key):
                if not k:
                    break
                if multiple(r) == multi and r["question"] not in seen:
                    pilot.append(r)
                    seen.add(r["question"])
                    k -= 1
            if k:
                raise ValueError("Insufficient eligible rows in stratum")
    assert len(pilot) == 60
    return pilot


def prepare(root, videos):
    if (root / "frozen_hashes.json").exists():
        raise ValueError("Use a new experiment root")
    for repo, files in BENCHMARKS.items():
        for path, digest in files.items():
            fetch(repo, path, root / "meta" / path, digest)
    rows = list(map(json.loads, (root / "meta/data.jsonl").read_text().splitlines()))
    pilot = select(rows)
    (root / "pilot.json").write_text(
        json.dumps([r["pair_id"] for r in pilot], indent=2)
    )
    if videos:

        def download(path):
            fetch("younght/TwinPast", path, root / path)

        with ThreadPoolExecutor(4) as pool:
            list(pool.map(download, [r["video_" + b] for r in pilot for b in "ab"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--pilot-videos", action="store_true")
    args = parser.parse_args()
    prepare(args.out, args.pilot_videos)
