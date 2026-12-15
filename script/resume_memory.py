"""Continue a stopped, single-shard 7B study in an independent directory.

Only contiguous, fully validated prefixes are accepted. The original first two
inputs are replayed before any output is imported. No label access.
"""

import argparse
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_reader_32b import clean, read, sha, write

WORKERS = {
    "twin_coupling": "run_online_pilot.py",
    "lv_coupling": "run_capacity_scale.py",
    "frame_relevance": "run_frame_relevance.py",
}


def comparable(row):
    if "logits" in row:
        return {k: v for k, v in row.items() if k != "seconds"}
    return {a: {k: v for k, v in z.items() if k != "seconds"} for a, z in row.items()}


class Prefix:
    def __init__(self, d):
        self.folder = d / "shards/s0"
        self.meta = read(d / "resume.json")
        self.source = Path(self.meta["source"]) / "shards/s0"
        self.prior_seconds = self.meta["prior_seconds"]
        self.checked = False

    def restore(self, uid):
        if uid in self.meta["probes"]:
            return False
        if not self.checked:
            for u in self.meta["probes"]:
                name = u + ".json"
                old = self.source / name
                if sha(old) != self.meta["outputs"][u] or comparable(
                    read(old)
                ) != comparable(read(self.folder / name)):
                    raise ValueError("Replay mismatch: " + u)
            write(
                self.folder.parent / "replay.json",
                {"probes": self.meta["probes"], "exact_except_seconds": True},
            )
            self.checked = True
        if uid not in self.meta["outputs"]:
            return False
        path = self.source / (uid + ".json")
        tmp = self.folder / (uid + ".tmp")
        shutil.copyfile(path, tmp)
        if sha(tmp) != self.meta["outputs"][uid]:
            raise ValueError("Archived result changed: " + uid)
        tmp.rename(self.folder / path.name)
        return True


def validate(kind, row, key, q):
    if kind == "frame_relevance":
        z = np.asarray(row["logits"])
        assert row["key"] == key and len(set(row["times"])) == 192
        assert row["times"] == sorted(row["times"]) and np.isfinite(row["times"]).all()
        assert z.shape == (192, 2) and np.isfinite(z).all() and row["tokens"] > 84
        assert np.isfinite(row["seconds"]) and row["seconds"] > 0
        return
    twin = kind == "twin_coupling"
    assert list(row) == list(q["arms" if twin else "views"])
    assert len({r["tokens"] for r in row.values()}) == 1
    for arm, r in row.items():
        assert r["image_tokens"] == (672 if twin else 1344)
        assert r["tokens"] > r["image_tokens"]
        fields = ["raw", "normalized"]
        if not twin:
            assert r["presentation"] == q["views"][arm]
            fields.extend(["original", "projected", "roundtrip"])
        for field in fields:
            assert len(r[field]) == (len(q["options"]) if twin else 4)
            assert np.isfinite(r[field]).all()


def prepare(src, dst, kind):
    old, d = src / "7b", dst / "7b"
    clean.verify(old)
    assert sha(src / "design.json") == sha(old / "design.json")
    status = read(old / "control/queue_status.json")
    assert status["state"] == "failed" and status["error"] == "KeyboardInterrupt()"
    folder = old / "shards/s0"
    progress = read(folder / "progress.json")
    if kind == "twin_coupling":
        jobs = [(u, None, q) for u, q in read(old / "cases.json").items()]
    else:
        jobs = [
            (u, k, q)
            for k, group in read(old / "queries.json").items()
            for u, q in group.items()
        ]
    ids = [u for u, _, _ in jobs]
    n = progress["completed"]
    assert 2 < n < len(ids) == len(set(ids)) == progress["planned"]
    assert {p.stem for p in folder.glob("*.json")} - {"gate", "progress"} == set(
        ids[:n]
    )
    hashes = {}
    for u, k, q in jobs[:n]:
        path = folder / (u + ".json")
        validate(kind, read(path), k, q)
        hashes[u] = sha(path)
    assert not dst.exists()
    dst.mkdir()
    shutil.copyfile(src / "design.json", dst / "design.json")
    shutil.copytree(
        old,
        d,
        symlinks=True,
        ignore=shutil.ignore_patterns("control", "shards", "frames", "__pycache__"),
    )
    if (old / "frames").is_dir():
        (d / "frames").symlink_to((old / "frames").resolve(), target_is_directory=True)
    clean.verify(d)
    worker = "runtime/script/" + WORKERS[kind]
    helper = "runtime/script/resume_memory.py"
    shutil.copyfile(ROOT / "script" / WORKERS[kind], d / worker)
    shutil.copyfile(Path(__file__), d / helper)
    write(
        d / "resume.json",
        {
            "source": str(old.resolve()),
            "frozen": sha(old / "frozen_hashes.json"),
            "probes": ids[:2],
            "outputs": hashes,
            "missing": ids[n:],
            "prior_seconds": progress.get("seconds", 0),
        },
    )
    frozen = read(d / "frozen_hashes.json")
    assert worker in frozen
    for name in (worker, helper, "resume.json"):
        frozen[name] = sha(d / name)
    write(d / "frozen_hashes.json", frozen)
    clean.verify(d)
    print(kind, n, "verified,", len(ids) - n, "missing, probes", ids[:2], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=WORKERS)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    a = p.parse_args()
    prepare(a.source.resolve(), a.dest.resolve(), a.kind)
