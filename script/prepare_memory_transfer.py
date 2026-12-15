"""Reserve 24 unseen pairs per task. No label- or model-based filtering."""

import argparse
import hashlib
import json
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fetch_online_pilot import BENCHMARKS, fetch
from script.prepare_online_pilot import prepare
from script_core.q4_reader_replay import atomic_write as write


def choose(rows, excluded):
    def normalize(r):
        return " ".join(re.findall("[a-z0-9]+", r["question"].lower()))

    def key(r):
        return hashlib.sha256(("transfer-1213-" + r["pair_id"]).encode()).hexdigest()

    seen = {normalize(x) for x in rows if x["pair_id"] in excluded}
    selected = []
    for task in sorted({x["task"] for x in rows}):
        count = 0
        for r in sorted(rows, key=key):
            if r["task"] != task or normalize(r) in seen or not r["evidence_intervals"]:
                continue
            if not all(
                0 <= s < e <= r["t_query"]
                for spans in r["evidence_intervals"].values()
                for s, e in spans
            ):
                continue
            seen.add(normalize(r))
            selected.append(r)
            count += 1
            if count == 24:
                break
        assert count == 24
    return sorted(selected, key=key)


def remaining(rows, excluded):
    """Take every remaining valid interval pair once, with normalized stem exclusion."""

    def normalize(row):
        return " ".join(re.findall("[a-z0-9]+", row["question"].lower()))

    seen = {normalize(r) for r in rows if r["pair_id"] in excluded}
    result = []
    for r in sorted(
        rows,
        key=lambda x: hashlib.sha256(("stream-1213-" + x["pair_id"]).encode()).digest(),
    ):
        if normalize(r) in seen or not r["evidence_intervals"]:
            continue
        if not all(
            0 <= s < e <= r["t_query"]
            for b in "AB"
            for s, e in r["evidence_intervals"][b]
        ):
            continue
        result.append(r)
        seen.add(normalize(r))
    return result


def build(out, base, transfer=None):
    if (out / "frozen_hashes.json").exists():
        raise ValueError("Already prepared")
    manifest = base / "meta/data.jsonl"
    assert (
        hashlib.sha256(manifest.read_bytes()).hexdigest()
        == BENCHMARKS["younght/TwinPast"]["data.jsonl"]
    )
    rows = list(map(json.loads, manifest.read_text().splitlines()))
    excluded = set(json.loads((base / "pilot.json").read_text()))
    if transfer:
        previous = json.loads((transfer / "pilot.json").read_text())
        assert previous == [r["pair_id"] for r in choose(rows, excluded)]
        chosen = remaining(rows, excluded | set(previous))
        assert len(chosen) == 89
    else:
        chosen = choose(rows, excluded)
    ids = [x["pair_id"] for x in chosen]
    (out / "meta").mkdir(parents=True, exist_ok=True)
    if (out / "pilot.json").exists() and json.loads(
        (out / "pilot.json").read_text()
    ) != ids:
        raise ValueError("Split changed")
    write(out / "pilot.json", ids)
    shutil.copyfile(manifest, out / "meta/data.jsonl")

    def get(path):
        fetch("younght/TwinPast", path, out / path)
        return path

    with ThreadPoolExecutor(4) as pool:
        for path in pool.map(get, [r["video_" + b] for r in chosen for b in "ab"]):
            print("Fetched", path, flush=True)
    prepare(out)
    paths = [
        out / "cases.json",
        out / "meta/data.jsonl",
        out / "pilot.json",
        *sorted((out / "frames").glob("*.npy")),
    ]
    hashes = {}
    for p in paths:
        with p.open("rb") as f:
            hashes[str(p.relative_to(out))] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    write(out / "frozen_hashes.json", hashes)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--remaining-after", type=Path)
    p.add_argument(
        "--base", type=Path, default=Path("workdirs/online-budget-20261213-r1")
    )
    args = p.parse_args()
    build(args.out, args.base, args.remaining_after)
