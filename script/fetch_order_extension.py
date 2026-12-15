"""Fetch all remaining pairs without filtering on annotations. Pin the split before decoding."""

import concurrent.futures
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.fetch_online_pilot import BENCHMARKS, fetch
from script.run_online_pilot import read, reader, write


def normalized(row):
    return " ".join(re.findall("[a-z0-9]+", row["question"].lower()))


def split(rows, prior):
    seen = {normalized(r) for r in rows if r["pair_id"] in prior}
    fresh = []
    repeat = []
    for r in rows:
        uid = r["pair_id"]
        if uid in prior:
            continue
        stem = normalized(r)
        (repeat if stem in seen else fresh).append(uid)
        seen.add(stem)
    return fresh, repeat


def plan(study, pilot, local):
    paths = [pilot, local / "dev", local / "replica"]
    previous = [read(p / "pilot.json") for p in paths]
    ids = set().union(*previous)
    assert list(map(len, previous)) == [60, 120, 89] and len(ids) == 269
    repo = "younght/TwinPast"
    digest = BENCHMARKS[repo]["data.jsonl"]
    assert all(reader.sha(p / "meta/data.jsonl") == digest for p in paths)
    rows = list(map(json.loads, (pilot / "meta/data.jsonl").read_text().splitlines()))
    assert len(rows) == len({r["pair_id"] for r in rows}) == 350
    fresh, repeats = split(rows, ids)
    assert (len(fresh), len(repeats)) == (60, 21)
    spec = {
        "pilot": previous[0],
        "dev": previous[1],
        "replica": previous[2],
        "fresh": fresh,
        "repeats": repeats,
        "paths": [str(p) for p in paths],
        "source_sha": digest,
        "design_sha": reader.sha(study / "design.json"),
    }
    if (study / "cohort.json").exists():
        assert spec == read(study / "cohort.json")
    else:
        write(study / "cohort.json", spec)
    return spec, rows


def main(study, pilot, local):
    spec, rows = plan(study, pilot, local)
    paths = [
        r["video_" + b]
        for r in rows
        if r["pair_id"] in set(spec["fresh"] + spec["repeats"])
        for b in "ab"
    ]
    assert len(paths) == len(set(paths)) == 162

    def obtain(path):
        assert re.fullmatch(r"videos/twinpast_\d{4}/[AB]\.mp4", path)
        try:
            fetch("younght/TwinPast", path, study / path)
            return path, (study / path).stat().st_size
        except (OSError, subprocess.CalledProcessError) as e:
            print("error", path, str(e)[:120], flush=True)
            return path, None

    sizes = {}
    for _ in range(2):
        todo = [f for f in paths if not sizes.get(f)]
        if not todo:
            break
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for k, size in pool.map(obtain, todo):
                sizes[k] = size
                print(sum(bool(x) for x in sizes.values()), k, size, flush=True)
    write(study / "download.json", sizes)
    assert len(sizes) == 162 and all(sizes.values())


if __name__ == "__main__":
    main(*(Path(p).resolve() for p in sys.argv[1:]))
