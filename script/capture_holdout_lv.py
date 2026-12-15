"""One-Hz tapes for the 20 LVBench videos never used by streaming replay.

Downloads one archive at a time, verifies its sha256, decodes only the target
videos with the frozen capture_jitter.one (which checks the 192 spread packets
against the 2026-12-13 states byte for byte), then deletes the archive.
No question text is read here.
"""

import argparse
import json
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_jitter import one, read, reader, write

SERIES = ROOT / "workdirs/online-history-20261213-r1"
MANIFEST = ROOT / "docs/history/lvbench_manifest"
URL = "https://huggingface.co/datasets/lmms-eval/LVBench/resolve/main/"
TARGETS = {
    "001": ["Aiem1w_TvaA"],
    "002": ["KLIa2UaE2KE"],
    "012": ["LLSJrEgOOtw", "IsdbCjlZ5cQ", "-WnyRMZqV1U"],
    "013": [
        "Cm73ma6Ibcs", "Z4HGQL_McDQ", "Mcggugol2ts", "Xjf5N9S3jAA",
        "gXnhqF0TqqI", "pXD3txG2bVQ", "XNtNNplAwiI", "ihfjEFGdZdc",
        "YlQugR7KSKg", "FaV0tIaWWEg", "_T2Avd3tFHc", "1FsiZgGZU70",
        "cXDT44zT8JY", "cWEnogdsW78", "4LA_tH-VSnQ",
    ],
}


def fetch(root, part, meta):
    dest = root / (part + ".zip.part")
    tick = time.monotonic()
    if not (dest.exists() and dest.stat().st_size == meta["size"]):
        subprocess.run(
            ["curl", "-fsSL", "--retry", "5", "-C", "-", URL + meta["path"],
             "-o", str(dest)],
            check=True,
        )
    seconds = time.monotonic() - tick
    if reader.sha(dest) != meta["sha256"]:
        raise ValueError("archive hash " + part)
    return dest, seconds


def run(root):
    members = read(MANIFEST / "members.json")
    archives = read(MANIFEST / "archives.json")
    assert sum(map(len, TARGETS.values())) == 20
    rows = read(root / "captures.json") if (root / "captures.json").exists() else []
    done = {r["key"] for r in rows}
    costs = read(root / "capture_costs.json") if (root / "capture_costs.json").exists() else {}
    for part, keys in TARGETS.items():
        assert set(keys) <= set(members[part])
        todo = [k for k in keys if k not in done]
        if not todo:
            continue
        archive, seconds = fetch(root, part, archives[part])
        with zipfile.ZipFile(archive) as z:
            files = {Path(f).stem: f for f in z.namelist() if f.endswith(".mp4")}
        assert set(todo) <= set(files)
        jobs = []
        for k in todo:
            n = read(SERIES / "states" / k / "metadata.json")["samples"]
            jobs.append((root, SERIES, part, k, files[k], n))
        tick = time.monotonic()
        with ProcessPoolExecutor(min(4, len(jobs))) as pool:
            new = list(pool.map(one, jobs))
        costs[part] = dict(
            download_seconds=seconds,
            archive_bytes=archive.stat().st_size,
            decode_wall_seconds=time.monotonic() - tick,
            videos=len(new),
        )
        rows.extend(new)
        done |= {r["key"] for r in new}
        write(root / "captures.json", rows)
        write(root / "capture_costs.json", costs)
        archive.unlink()
        print(part, len(rows), costs[part], flush=True)
    assert len(rows) == 20
    total = sum(r["n"] for r in rows)
    assert total == 75544, total
    write(root / "capture_seal.json", dict(
        at=reader.now(),
        captures=reader.sha(root / "captures.json"),
        arrivals=total,
        tape_bytes=sum((root / (r["key"] + ".tape")).stat().st_size for r in rows),
    ))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    d = p.parse_args().out.resolve()
    assert json.loads((d / "design.json").read_text())["videos"].startswith("Aiem1w_TvaA")
    (d / "tapes").mkdir(exist_ok=True)
    run(d / "tapes")
