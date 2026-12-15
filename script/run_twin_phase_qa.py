"""Read two images using only metadata in an individual sealed transition store."""

from pathlib import Path
import sys, argparse, hashlib, itertools
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import (
    freeze,
    pilot,
    read,
    reader,
    write,
    metadata,
    source,
    LEASE,
)
from script_core.twin_edge import Edge, INFO, HEAD, SIZE, start
from script_core.twin_pool import SHAPE, YUV

ENTRY = "script/run_twin_phase_qa.py"
from script_core.twin_phase import Phase, SIZE
from script.run_twin_phase import origin
from script.run_twin_focus import plan

DESIGN = "ea61837b46aec1b1d4f3d4b14082adbe3f382390a07fd7dca4f861790dfbf512"
ARMS = list("PUQV")


def query(path, uid, arm):
    with path.open("rb") as f:
        policy, closed, _, groups, *_ = HEAD.unpack(f.read(HEAD.size))
        assert closed and groups >= 8 and policy == b"2"
        headers = []
        for j in range(8):
            f.seek(start(j))
            headers.append(INFO.unpack(f.read(INFO.size)))
        picks = plan(uid, headers, arm)
        result = []
        for j in picks:
            f.seek(start(j) + INFO.size)
            buf = f.read(YUV)
            assert len(buf) == YUV
            rgb = cv2.cvtColor(
                np.frombuffer(buf, np.uint8).reshape(-1, SHAPE[1]),
                cv2.COLOR_YUV2RGB_I420,
            )
            result.append((headers[j], rgb))
        return result


def sources(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert (
        reader.sha(src / "design.json") == cfg["sha"]
        and reader.sha(src / "records.json") == cfg["records_sha"]
    )
    return src, metadata(origin(src)[1])


def prepare(root):
    src, meta = sources(root)
    records = read(src / "records.json")
    cv2.setNumThreads(1)
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    for uid, q in meta.items():
        for b in "AB":
            k = uid + "_" + b
            images = {}
            picks = {}
            for phase, arms in enumerate(("PU", "QV")):
                path = src / "states" / f"{k}_{phase}P.bin"
                assert (
                    path.stat().st_size == SIZE
                    and reader.sha(path) == records[k]["phases"][phase]["sha"]["P"]
                )
                for arm, kind in zip(arms, "PU"):
                    picks[arm] = []
                    for (idx, t, _, _), rgb in query(path, uid, kind):
                        i = idx * 2 + phase
                        if i in images:
                            assert images[i][0] == t and np.array_equal(
                                images[i][1], rgb
                            )
                        images[i] = (t, rgb)
                        picks[arm].append(i)
            ids = sorted(images)
            arms = {a: [ids.index(i) for i in v] for a, v in picks.items()}
            clock = arms
            cases[k] = dict(
                ordinals=ids,
                times=[images[i][0] for i in ids],
                arms=arms,
                clock=clock,
                untimed=ARMS,
                options=q["options"],
                question=q["question"],
            )
            np.save(
                d / "frames" / (k + ".npy"),
                np.stack([images[i][1] for i in ids]),
                allow_pickle=False,
            )
    assert len(cases) == 284
    write(d / "cases.json", cases)
    write(
        d / "protocol.json",
        dict(
            at=reader.now(),
            model=str(reader.MODEL_7B),
            lease=LEASE,
            branches=len(cases),
            bytes=SIZE,
            read_bytes=HEAD.size + 8 * INFO.size + 2 * YUV,
        ),
    )
    freeze(d, design=DESIGN)
    print("ready", len(cases), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    d = a.out.resolve()
    assert reader.sha(d / "design.json") == DESIGN
    if a.cmd == "prepare":
        prepare(d)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = d / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = LEASE
        reader.supervise(d, list(a.gpu))
    else:
        reader.clean.verify(d)
        pilot.work(d, ARMS, large=False)
