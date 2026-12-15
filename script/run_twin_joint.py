"""Read eight surviving images from each closed ledger, without decoding source video."""

from pathlib import Path
import sys, argparse
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_capacity_order import freeze, pilot, read, reader, write
from script.run_twin_ledger import metadata
from script_core.twin_ledger import Ledger, HEAD, LIVE, YUV, SIZE, SHAPE

DESIGN = "77d940f6372d3b35af35e126211dc695447fb388dcd4ecd56769cc2bda97aa12"
ENTRY = "script/run_twin_joint.py"
LEASE = 21504


def pixels(state):
    images = []
    for j, (i, t) in enumerate(state.slots()):
        assert state.at(i)[1] == t
        start = HEAD.size + j * (LIVE.size + YUV) + LIVE.size
        buf = np.frombuffer(state.data, dtype=np.uint8, count=YUV, offset=start)
        images.append(cv2.cvtColor(buf.reshape(-1, SHAPE[1]), cv2.COLOR_YUV2RGB_I420))
    out = np.stack(images)
    assert out.shape == (8, *SHAPE)
    return out


def source(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    for key in ["report", "blocks"]:
        assert reader.sha(src / (key + ".json")) == cfg[key]
    return src


def prepare(root):
    src = source(root)
    folder = src / "gpu/shards/s0"
    hashes = read(folder / "hashes.json")
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    cv2.setNumThreads(1)
    for uid, q in metadata(src).items():
        for b in "AB":
            k = uid + "_" + b
            f = folder / (k + ".bin")
            assert reader.sha(f) == hashes[k]
            state = Ledger(f.read_bytes())
            ids, times = zip(*state.slots())
            assert max(times) < q["t_query"]
            np.save(d / "frames" / (k + ".npy"), pixels(state), allow_pickle=False)
            cases[k] = dict(
                question=q["question"],
                options=q["options"],
                ordinals=list(ids),
                times=list(times),
                arms={"V": list(range(8))},
                untimed=["V"],
                n=state.n,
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
        pilot.work(d, ["V"], large=False)
