"""Seal an interrupted capacity worker's validated outputs before a new lease."""

import argparse
import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_equal_scale import validate
from script.run_capacity_scale import read, reader, write


def recover(d):
    reader.clean.verify(d)
    state = read(d / "control/queue_status.json")
    assert state["state"] in ("running", "waiting_for_gpu", "failed")
    for key in ("controller_pid", "worker_pid"):
        if key in state and Path("/proc", str(state[key])).exists():
            raise ValueError("job still active")
    assert not (d / "resume.json").exists()
    old = d.with_name(d.name + ".interrupted")
    new = d.with_name(d.name + ".recovering")
    assert not old.exists() and not new.exists()
    q = {u: x for group in read(d / "queries.json").values() for u, x in group.items()}
    src = d / "shards/s0"
    planned = read(d / "protocol.json")["questions"]
    assert planned == len(q)
    count = 0
    if src.exists():
        done = {
            p.stem for p in src.glob("*.json") if p.stem not in ("gate", "progress")
        }
        count = len(done)
        assert done == set(list(q)[:count]) and count < planned
        for u in done:
            validate(read(src / (u + ".json")), q[u])
    new.mkdir()
    for f in ("reference.json", "queries.json", "protocol.json", "design.json"):
        shutil.copyfile(d / f, new / f)
    shutil.copytree(d / "banks", new / "banks", symlinks=True)
    shutil.copytree(
        d / "runtime", new / "runtime", ignore=shutil.ignore_patterns("__pycache__")
    )
    if count:
        (new / "recovered").mkdir()
        for u in list(q)[:count]:
            shutil.copyfile(src / (u + ".json"), new / "recovered" / (u + ".json"))
        worker = new / "runtime/script/run_capacity_scale.py"
        body = worker.read_text()
        mark = "        for u, q in qs.items():\n            msg = {"
        assert body.count(mark) == 1
        body = body.replace(
            mark,
            """        for u, q in qs.items():
            cached = out / "recovered" / (u + ".json")
            if done and cached.is_file():
                write(folder / (u + ".json"), read(cached))
                done += 1
                continue
            msg = {""",
        )
        mark = '            write(folder / (u + ".json"), results)'
        assert body.count(mark) == 1
        body = body.replace(
            mark,
            """            if cached.is_file():
                assert not done and results == read(cached)
"""
            + mark,
        )
        compile(body, str(worker), "exec")
        worker.write_text(body)
    write(
        new / "resume.json",
        {
            "source": str(old),
            "at": reader.now(),
            "completed": count,
            "recheck_first": bool(count),
            "previous_manifest": reader.sha(d / "frozen_hashes.json"),
            "cause": "shared storage ENOSPC",
        },
    )
    files = {
        str(p.relative_to(new)): reader.sha(p) for p in new.rglob("*") if p.is_file()
    }
    for k, v in read(d / "frozen_hashes.json").items():
        if k != "runtime/script/run_capacity_scale.py" or not count:
            assert files[k] == v
    write(new / "frozen_hashes.json", files)
    reader.clean.verify(new)
    os.rename(d, old)
    os.rename(new, d)
    print(d, count, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folders", type=Path, nargs="+")
    for path in p.parse_args().folders:
        recover(path.resolve())
