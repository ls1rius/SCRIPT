"""Second untimed orientation of each frozen phase read. No extra persistent slots."""

from pathlib import Path
import argparse, sys, shutil
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_phase_qa import (
    freeze,
    pilot,
    reader,
    read,
    write,
    LEASE,
    sources,
    query,
    ARMS,
)

DESIGN = "24cf24be632b9213b1dc4bc9e311fe5167f88a559931c791a407622bfdf601fd"
ENTRY = "script/run_twin_reverse.py"
ALL = ["anchor"] + ARMS


def baseline(root):
    cfg = read(root / "design.json")
    old = ROOT / cfg["baseline"]
    assert reader.sha(old / "design.json") == cfg["design"]
    assert reader.sha(old / "7b/frozen_hashes.json") == cfg["frozen"]
    reader.clean.verify(old / "7b")
    return old


def invert(c, first):
    arms = {a: c["arms"][a][::-1] for a in ARMS}
    arms["anchor"] = c["arms"]["P"] if first else arms["P"]
    assert all(len(set(seq)) == len(seq) == 2 for seq in arms.values())
    return dict(
        c, arms=arms, clock={a: sorted(seq) for a, seq in arms.items()}, untimed=ALL
    )


def audit(root, create=False):
    old = baseline(root)
    src, meta = sources(old)
    d = root / "7b"
    previous = read(old / "7b/cases.json")
    assert len(previous) == 284
    records = read(src / "records.json")
    if create:
        (d / "frames").mkdir(parents=True)
    cases = {}
    checked = 0
    for j, (k, c) in enumerate(previous.items()):
        uid, b = k.rsplit("_", 1)
        assert (
            b in ["A", "B"]
            and c["options"] == meta[uid]["options"]
            and c["question"] == meta[uid]["question"]
        )
        cases[k] = invert(c, j == 0)
        p = d / "frames" / (k + ".npy")
        if create:
            shutil.copyfile(old / "7b/frames" / p.name, p)
        assert reader.sha(p) == reader.sha(old / "7b/frames" / p.name)
        images = np.load(p)
        for phase, pair in enumerate(["PU", "QV"]):
            path = src / "states" / f"{k}_{phase}P.bin"
            assert reader.sha(path) == records[k]["phases"][phase]["sha"]["P"]
            for a, kind in zip(pair, "PU"):
                rev = query(path, uid, kind)[::-1]
                for index, ((i, ts, _, _), rgb) in zip(
                    cases[k]["arms"][a], rev, strict=True
                ):
                    assert (
                        c["ordinals"][index] == 2 * i + phase
                        and c["times"][index] == ts < meta[uid]["t_query"]
                    )
                    assert np.array_equal(rgb, images[index])
                    checked += 1
    assert checked == 2272
    if create:
        write(d / "cases.json", cases)
        protocol = read(old / "7b/protocol.json")
        write(
            d / "protocol.json",
            dict(protocol, at=reader.now(), first_anchor=next(iter(cases))),
        )
        freeze(d, design=DESIGN)
    else:
        assert read(d / "cases.json") == cases
    reader.clean.verify(d)
    print("verified", checked)


def supervise(d):
    from script import gpu_queue

    acquire = gpu_queue.acquire

    def stable(policy, on_wait):
        return acquire(dict(policy, stable_observations=6), on_wait)

    gpu_queue.acquire = stable
    reader.ROOT = d / "runtime"
    reader.ENTRY = ENTRY
    reader.GPU_COUNT = 1
    reader.LEASE_MIB = LEASE
    reader.supervise(d, list("0123"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "audit", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    args = p.parse_args()
    d = args.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if args.cmd in ["prepare", "audit"]:
        audit(d, args.cmd == "prepare")
    elif args.cmd == "supervise":
        assert args.gpu == "0123"
        supervise(d)
    else:
        reader.clean.verify(d)
        pilot.work(d, ALL, large=False)
