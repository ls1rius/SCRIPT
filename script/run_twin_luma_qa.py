"""Two matched images from each independent 4Hz policy, deduplicated after readout."""

import argparse, sys
from pathlib import Path
from collections import Counter
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_luma import (
    select,
    origin,
    reader,
    metadata,
    read,
    write,
    MODES,
    HEAD,
    INFO,
    start,
    SIZE,
)
from script.run_twin_focus import freeze, pilot, LEASE, YUV

ENTRY = "script/run_twin_luma_qa.py"
DESIGN = "8062224192264ea2df32fe4173c53be3eea6753325963502c28d78dbb31244a0"
ARMS = list(MODES)


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    old = ROOT / cfg["focus"]
    assert (
        reader.sha(src / "design.json") == cfg["design"]
        and reader.sha(src / "checksums.txt") == cfg["writer"]
    )
    assert reader.sha(src / "sealed.json") == read(src / "report.json")["seal"]
    assert reader.sha(src / "records.json") == read(src / "sealed.json")["sha"]
    assert reader.sha(old / "report.json") == cfg["reference"]
    assert reader.sha(old / "7b/frozen_hashes.json") == cfg["manifest"]
    assert read(old / "7b/control/queue_status.json")["state"] == "complete"
    reader.clean.verify(old / "7b")
    return src, old / "7b", metadata(origin(src)[1])


def prepare(root):
    src, old, meta = inputs(root)
    prev = read(old / "cases.json")
    records = read(src / "records.json")
    cv2.setNumThreads(1)
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    counts = Counter()
    for uid, q in meta.items():
        for b in "AB":
            k = uid + "_" + b
            picks = {}
            images = {}
            for a in ARMS:
                f = src / "states" / (k + "_" + a)
                assert reader.sha(f) == records[k]["arms"][a]["sha"]
                headers, indices = select(f, a)
                picks[a] = []
                with f.open("rb") as stream:
                    for j in indices:
                        i, t, _, _ = headers[j]
                        stream.seek(start(j) + INFO.size)
                        buf = stream.read(YUV)
                        rgb = cv2.cvtColor(
                            np.frombuffer(buf, np.uint8).reshape(294, 336),
                            cv2.COLOR_YUV2RGB_I420,
                        )
                        if i in images:
                            assert t == images[i][0] and np.array_equal(
                                images[i][1], rgb
                            )
                        images[i] = (t, rgb)
                        picks[a].append(i)
            ids = sorted(images)
            arms = {a: [ids.index(i) for i in seq] for a, seq in picks.items()}
            case = prev[k]
            assert (
                case["options"] == q["options"]
                and case["question"] == q["question"]
                and "P" in case["untimed"]
            )
            frames = np.stack([images[i][1] for i in ids])
            assert np.array_equal(
                frames[arms["CC"]],
                np.load(old / "frames" / (k + ".npy"))[case["arms"]["P"]],
            )
            assert picks["CC"] == [case["ordinals"][i] for i in case["arms"]["P"]]
            result = read(old / "shards/s0" / (k + ".json"))["P"]
            archived = {a: result for a in ARMS if picks[a] == picks["CC"]}
            counts["new"] += len(set(map(tuple, picks.values()))) - int(bool(cases))
            counts["reuse"] += len(archived) if cases else 0
            assert all(images[i][0] < q["t_query"] for i in ids)
            cases[k] = dict(
                ordinals=ids,
                times=[images[i][0] for i in ids],
                arms=arms,
                untimed=ARMS,
                options=q["options"],
                question=q["question"],
                archived=archived,
            )
            np.save(d / "frames" / (k + ".npy"), frames, allow_pickle=False)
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
            counts=dict(counts),
            report=reader.sha(src / "report.json"),
        ),
    )
    freeze(d, design=DESIGN)
    print(counts)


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
