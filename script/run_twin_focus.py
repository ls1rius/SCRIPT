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

ENTRY = "script/run_twin_focus.py"
DESIGN = "a9122ec3cabedbe9315110953cbe5cc46996448453557e2f46d6f82ba95e39bd"
ARMS = ["P", "D", "U", "R", "B"]


def plan(uid, headers, arm):
    if len(headers) != 8 or arm not in ARMS:
        raise ValueError("bad policy")
    order = sorted(range(8), key=lambda j: headers[j][0])
    if arm == "U":
        return [order[1], order[5]]
    if arm == "R":
        seed = int.from_bytes(
            hashlib.sha256(("focus-v1/" + uid).encode()).digest(), "big"
        )
        return list(itertools.combinations(order, 2))[seed % 28]
    selected = sorted(order, key=lambda j: -headers[j][2])[:2]
    return sorted(selected, key=lambda j: headers[j][0], reverse=arm == "B")


def query(path, uid, arm):
    with path.open("rb") as f:
        policy, closed, _, groups, *_ = HEAD.unpack(f.read(HEAD.size))
        assert closed and groups >= 8 and policy == (b"D" if arm == "D" else b"P")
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
    return src, metadata(source(src))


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
            paths = {a: src / "states" / (k + "_" + a + ".bin") for a in "PD"}
            for a, p in paths.items():
                assert (
                    p.stat().st_size == SIZE
                    and reader.sha(p) == records[k]["arms"][a]["sha"]
                )
            images = {}
            picks = {}
            for a in ARMS:
                picks[a] = []
                for (i, t, _, _), rgb in query(paths["D" if a == "D" else "P"], uid, a):
                    if i in images:
                        assert images[i][0] == t and np.array_equal(images[i][1], rgb)
                    images[i] = (t, rgb)
                    picks[a].append(i)
            ids = sorted(images)
            arms = {a: [ids.index(i) for i in v] for a, v in picks.items()}
            assert picks["B"] == picks["P"][::-1] and picks["D"] == [
                i + 1 for i in picks["P"]
            ]
            clock = dict(arms, B=arms["P"])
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
