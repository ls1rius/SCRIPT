"""Create question-free 3 Hz replay files. No memory policy sees the future tape."""

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_nlq_transfer import DATA, capture, read, reader, write

INPUT = "299cea2f4c8f809af952ab009b4b1f8db1c4156cc84e933a12dd3f798fd34db7"
MASTER = "eb7a83118f70629e8baf42de785fc115ea432cb60e1d8ef9c2b352ab520faa48"


def inputs(root):
    assert (
        reader.sha(root / "input.json") == INPUT
        and reader.sha(root / "master.json") == MASTER
    )
    d = read(root / "input.json")
    groups = {
        m: sorted(
            {z["matches"][0]["clip"] for z in d["rows"] if d["splits"][z["video"]] == m}
        )
        for m in ("train", "val")
    }
    assert len(groups["train"]) == 216 and len(groups["val"]) == 139
    assert not set(groups["val"]) & set(groups["train"])
    return groups


def extract(job):
    dest, k = job
    try:
        digest = reader.sha(DATA / "videos" / (k + ".mp4"))
        return capture((dest, k, digest))
    except (OSError, AssertionError, ValueError, RuntimeError) as e:
        return {"key": k, "failure": repr(e)}


def run(root):
    d = root / "tapes"
    d.mkdir(exist_ok=True)
    groups = inputs(root)
    keys = groups["train"] + groups["val"]
    rows = {}
    with ProcessPoolExecutor(6) as p:
        for row in p.map(extract, [(d, u) for u in keys]):
            rows[row["key"]] = row
            failures = [x for x in rows.values() if "failure" in x]
            write(
                root / "capture_progress.json",
                {
                    "at": reader.now(),
                    "n": len(rows),
                    "total": len(keys),
                    "failures": failures,
                },
            )
    assert not failures, failures
    sources = {m: {rows[k]["source"] for k in ks} for m, ks in groups.items()}
    assert not sources["val"] & sources["train"]
    write(root / "captures.json", rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
