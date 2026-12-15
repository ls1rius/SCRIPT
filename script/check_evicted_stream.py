"""Replay admitted JPEGs and cached keys on CPU. Measure writer time separately."""

from pathlib import Path
import sys, time, hashlib
from multiprocessing import Pool
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script_core.evicted_stream import HistoryWriter, read_history
from script_core.stream_merge import slot, admit, HEADER
from script_core.live_index import tape
from script.run_evicted_qa import read, write, reader


def replay(args):
    src, hist, k, sha = args
    f = src / "gpu/shards/s0" / (k + ".npz")
    assert reader.sha(f) == sha
    with np.load(f) as z:
        idx, x, ts = z["idx"], z["keys"], z["ts"]
    state = HistoryWriter()
    j = drops = checks = 0
    cpu = fit = 0.0
    with (src / "gpu/tapes" / k).open("rb") as stream:
        for i, p in enumerate(tape(stream)):
            assert state.n == i and len(state.storage) == 1048516
            incoming = None
            if admit(i):
                assert idx[j] == i and ts[j] == HEADER.unpack_from(p)[0]
                start = time.process_time()
                incoming = slot(p, x[j])
                fit += time.process_time() - start
                j += 1
            start = time.process_time()
            drops += state.push(incoming)
            cpu += time.process_time() - start
            if i + 1 in (1, 191, 192, 193) or (i + 1) % 300 == 0:
                state = HistoryWriter.restore(bytes(state.storage))
                checks += 1
    state = HistoryWriter.restore(bytes(state.storage))
    assert (
        j == len(idx)
        and state.n == i + 1
        and state.storage == (hist / "states" / k).read_bytes()
    )
    assert len(read_history(state.storage)) == 100 * (j - 192 - drops)
    return k, dict(
        n=state.n,
        writes=j,
        drops=drops,
        checks=checks,
        writer_cpu=cpu,
        fit_cpu=fit,
        sha=hashlib.sha256(state.storage).hexdigest(),
    )


def run(out):
    src = ROOT / "workdirs/online-event-merge-20261214-r1"
    hist = ROOT / "workdirs/online-evicted-keys-20261214-r1"
    jobs = [(src, hist, k, v["inputs"]) for k, v in read(src / "routes.json").items()]
    start = time.monotonic()
    with Pool(6) as pool:
        rows = dict(pool.imap(replay, jobs))
    totals = {
        a: sum(v[a] for v in rows.values())
        for a in ["n", "writes", "drops", "checks", "writer_cpu", "fit_cpu"]
    }
    assert len(rows) == 83 and totals["n"] == 340416 and totals["writes"] == 63242
    write(
        out / "stream.json",
        dict(
            at=reader.now(),
            complete=True,
            matched=len(rows),
            seconds=time.monotonic() - start,
            totals=totals,
            rows=rows,
            code=[
                reader.sha(Path(__file__)),
                reader.sha(ROOT / "script_core/evicted_stream.py"),
            ],
        ),
    )
    print(totals)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
