"""Continue a stopped run_stream_probe 7B study in an independent run root.

Same protocol as script/resume_memory.py (kind lv_coupling): the stopped root is
left untouched; the new root copies its inputs and frozen runtime unchanged, the
first two questions are recomputed and must match the archived outputs exactly
(except seconds) before the validated contiguous prefix is imported by hash.
Accepts a worker stopped by SIGTERM (e.g. to free a GPU) as well as KeyboardInterrupt.

usage: python script/resume_stream_probe.py SRC_ROOT DST_ROOT
"""

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.resume_memory import validate
from script.run_reader_32b import clean, read, sha, write

STOPS = {"KeyboardInterrupt()", "RuntimeError('worker exited -15')"}
ROOT_INPUTS = ("design.json", "aliases.json", "plans.json", "plans_seal.json")
ROOT_DIRS = ("banks", "first_plan")


def prepare(src, dst):
    old, d = src / "7b", dst / "7b"
    clean.verify(old)
    assert sha(src / "design.json") == sha(old / "design.json")
    status = read(old / "control/queue_status.json")
    assert status["state"] == "failed" and status["error"] in STOPS, status
    folder = old / "shards/s0"
    progress = read(folder / "progress.json")
    jobs = [(u, k, q) for k, group in read(old / "queries.json").items() for u, q in group.items()]
    ids = [u for u, _, _ in jobs]
    n = progress["completed"]
    assert 2 < n < len(ids) == len(set(ids)) == progress["planned"]
    assert not list(folder.glob("*.tmp"))
    assert {p.stem for p in folder.glob("*.json")} - {"gate", "progress"} == set(ids[:n])
    hashes = {}
    for u, k, q in jobs[:n]:
        path = folder / (u + ".json")
        validate("lv_coupling", read(path), k, q)
        hashes[u] = sha(path)
    assert not dst.exists()
    dst.mkdir()
    for name in ROOT_INPUTS:
        shutil.copyfile(src / name, dst / name)
    for name in ROOT_DIRS:
        if (src / name).exists():
            shutil.copytree(src / name, dst / name, symlinks=True)
    shutil.copytree(old, d, symlinks=True,
                    ignore=shutil.ignore_patterns("control", "shards", "frames", "__pycache__"))
    clean.verify(d)
    write(d / "resume.json", {
        "source": str(old.resolve()),
        "frozen": sha(old / "frozen_hashes.json"),
        "stopped": status,
        "probes": ids[:2],
        "outputs": hashes,
        "missing": ids[n:],
        "prior_seconds": progress.get("seconds", 0),
    })
    frozen = read(d / "frozen_hashes.json")
    frozen["resume.json"] = sha(d / "resume.json")
    write(d / "frozen_hashes.json", frozen)
    clean.verify(d)
    print(n, "verified,", len(ids) - n, "missing, probes", ids[:2], flush=True)


if __name__ == "__main__":
    prepare(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
