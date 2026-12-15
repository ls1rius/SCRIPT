"""Compare the sealed index with existing archived CLIP scores and actual reader inputs."""

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.run_online_pilot import read, reader, write
from script_core.sealed_index import Index


def compare(out, series):
    reader.clean.verify(out)
    assert read(out / "reopen.json")["questions"] == 1549
    assert read(series / "long_status.json")["status"] == "complete"
    queries = read(out / "queries.json")
    paths = {}
    for folder in sorted((series / "qa").glob("batch-*")):
        reader.clean.verify(folder)
        assert read(folder / "report.json")["complete"]
        for k, qs in read(folder / "queries.json").items():
            assert (
                k not in paths
                and {uid: r["query"] for uid, r in qs.items()} == queries[k]
            )
            paths[k] = folder / "shards/s0"
    assert set(paths) == set(queries) and len(paths) == 103
    missed = []
    changed = 0
    delta = 0.0
    samples = 0
    hashes = {}
    for key, folder in paths.items():
        path = folder / (key + ".retrieval.json")
        prior = read(path)
        sealed = out / "shards/s0" / (key + ".json")
        current = read(sealed)
        hashes[key] = [reader.sha(path), reader.sha(sealed)]
        assert current["uid"] == prior["uids"] == list(queries[key])
        x, y = (np.array(v["scores"]) for v in [prior, current])
        assert (
            x.shape == y.shape == (len(prior["uids"]), 192) and np.isfinite(x - y).all()
        )
        delta = max(delta, float(abs(x - y).max()))
        changed += int(np.count_nonzero(x != y))
        idx = out / "index" / (key + ".idx")
        with idx.open("rb") as f:
            bank = Index(f)
            times = [bank.record(i)[0] / 1000 for i in range(192)]
        for j, uid in enumerate(prior["uids"]):
            shown = read(folder / (uid + ".json"))["top"]["times"]
            a, b = [
                [times[k] for k in sorted(np.argsort(-v[j], kind="stable")[:16])]
                for v in [x, y]
            ]
            assert a == shown and b == current["selected"][j]
            samples += 1
            if a != b:
                missed.append({"uid": uid, "key": key, "overlap": len(set(a) & set(b))})
    assert samples == 1549
    result = {
        "at": reader.now(),
        "videos": len(paths),
        "queries": samples,
        "scores": 192 * samples,
        "n_changed_scores": changed,
        "max_delta": delta,
        "list_mismatches": len(missed),
        "lists": missed,
        "hashes": hashes,
    }
    write(out / "archive.json", result)
    print({k: v for k, v in result.items() if k not in ["hashes", "lists"]})


def await_input(out, series):
    while True:
        if (series / "STOP").exists() or (out.parent / "STOP").exists():
            raise RuntimeError("stopped")
        if not (out / "reopen.json").exists():
            state = read(out / "control/queue_status.json")
            if state["state"] == "complete":
                for _ in range(12):
                    if (out / "reopen.json").exists():
                        break
                    time.sleep(5)
                if not (out / "reopen.json").exists():
                    raise RuntimeError("closed without summary")
                continue
            if state["state"] == "failed":
                raise RuntimeError(state)
            try:
                os.kill(state["controller_pid"], 0)
            except ProcessLookupError:
                if read(out / "control/queue_status.json")["state"] != "complete":
                    raise
                continue
        else:
            base = read(series / "long_status.json")
            if base["status"] == "complete":
                return
            if base["status"] in ["failed", "missing_data", "paused"]:
                raise RuntimeError(base)
            try:
                os.kill(base["controller"], 0)
            except ProcessLookupError:
                if read(series / "long_status.json")["status"] != "complete":
                    raise
                continue
        time.sleep(40)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    root = Path(read(a.out / "protocol.json")["series"])
    if a.wait:
        await_input(a.out, root)
    compare(a.out, root)
