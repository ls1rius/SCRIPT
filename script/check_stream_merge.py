"""Audit actual byte streams with cached per-packet keys. No query access."""

from pathlib import Path
from multiprocessing import Pool
import sys
import json
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.stream_merge import MergeBank, admit, slot, HEADER
from script_core.live_index import tape


def audit(task):
    root, k = task
    d = root / "gpu"
    with np.load(d / "shards/s0" / (k + ".npz")) as a:
        idx, ts, keys = a["idx"], a["ts"], a["keys"]
    states = {arm: MergeBank() for arm in "ET"}
    j = 0
    with (d / "tapes" / k).open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            data = None
            if admit(i):
                assert idx[j] == i and ts[j] == HEADER.unpack_from(p)[0]
                data = slot(p, keys[j])
                j += 1
            for name, b in states.items():
                b.arrive(data, name == "E")
                if not (i + 1) % 500:
                    states[name] = MergeBank.restore(bytes(b.storage))
    assert j == len(idx) and all(b.n == i + 1 for b in states.values())
    return k, {
        name: hashlib.sha256(b.storage).hexdigest() for name, b in states.items()
    }


if __name__ == "__main__":
    root = Path(sys.argv[1])
    streams = json.loads((root / "gpu/protocol.json").read_text())["streams"]
    assert len(streams) == 83
    with Pool(6) as pool:
        hashes = dict(pool.imap(audit, [(root, k) for k in streams]))
    (root / "stream_hashes.json").write_text(json.dumps(hashes, indent=2))
    print(len(hashes))
