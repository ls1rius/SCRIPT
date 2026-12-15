"""Check action versions, direct image support, and exact model inputs independently."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_small import (
    reader,
    read,
    write,
    sources,
    Small,
    SIZE,
    Ledger,
    DESIGN,
)
from script_core.twin_small import HEAD, INFO, YUV, BOOK, MODEL, CAP, EVENT


def main(root):
    cv2.setNumThreads(1)
    _, src = sources(root)
    cfg = read(root / "design.json")
    full = ROOT / cfg["qa4"]
    half = ROOT / cfg["qa2"]
    cases = {}
    for rate, d in [(4, full), (2, half)]:
        reader.clean.verify(d / "7b")
        f = d / "7b/cases.json"
        assert reader.sha(f) == cfg["hash" + str(rate)]
        cases[rate] = read(f)
    records = read(root / "records.json")
    assert len(records) == 284
    summary = {}
    hashes = read(src / "gpu/shards/s0/hashes.json")
    vocab = read((ROOT / read(src / "design.json")["actions"]).with_suffix(".json"))[
        "prompts"
    ]
    for k, v in records.items():
        path = src / "gpu/shards/s0" / (k + ".bin")
        assert reader.sha(path) == hashes[k]
        led = Ledger(path.read_bytes())
        frames = {
            rate: np.load(d / "7b/frames" / (k + ".npy"))
            for rate, d in [(4, full), (2, half)]
        }
        for a, rec in v["arms"].items():
            path = root / "states" / f"{k}_{a}.bin"
            assert path.stat().st_size == SIZE and reader.sha(path) == rec["sha"]
            obj = Small.restore(path.read_bytes())
            rate = 4 if a in ["P", "D"] else 2
            stride = 4 // rate
            start = int(a == "odd")
            arm = a if rate == 4 else ("Q" if start else "P")
            case = cases[rate][k]
            sites = list(range(start, led.n, stride))
            assert len(sites) == rec["n"] <= CAP
            result = summary.setdefault(a, Counter())
            t = time.process_time()
            chosen = obj.read()
            result["read_cpu"] += time.process_time() - t
            result["update_cpu"] += rec["update"]
            result["writes"] += rec["writes"]
            result["observations"] += len(sites)
            live = []
            for ((idx, stamp, score, origin), image), j in zip(
                chosen, case["arms"][arm], strict=True
            ):
                assert case["ordinals"][j] == sites[idx] and case["times"][j] == stamp
                assert idx == origin + int(a == "D")
                rgb = cv2.cvtColor(
                    np.frombuffer(image, np.uint8).reshape(294, 336),
                    cv2.COLOR_YUV2RGB_I420,
                )
                assert np.array_equal(rgb, frames[rate][j])
                live.append(idx)
                result["images"] += 1
            code = np.array([np.frombuffer(led.at(i)[4], np.uint8) for i in sites])
            diff = np.unpackbits(np.bitwise_xor(code[1:], code[:-1]), axis=1).sum(1)
            changes = [0] + diff.tolist()
            labels = [led.at(i)[3] for i in sites]
            boundaries = (
                [0]
                + [i for i in range(1, len(labels)) if labels[i] != labels[i - 1]]
                + [len(labels)]
            )
            for lo, hi in zip(boundaries, boundaries[1:]):
                result["versions"] += 1
                t = time.process_time()
                snap = obj.version(hi - 1)
                result["query_cpu"] += time.process_time() - t
                assert snap["source"] == k and snap["action_proxy"] == labels[lo]
                assert snap["prompt"] == vocab[labels[lo]]
                assert snap["start"] == lo and snap["invalidated_at"] == (
                    hi if hi < len(labels) else None
                )
                assert snap["supports"] == [i for i in live if lo <= i < hi]
                assert snap["live"] == (hi - 1 in live)
                result["supported"] += bool(snap["supports"])
                for i in range(lo, hi):
                    assert obj.at(i) == (
                        led.at(sites[i])[1],
                        changes[i],
                        labels[i],
                        i - lo + 1,
                    )
            assert obj.version() == snap
    assert all(r["images"] == 568 for r in summary.values())
    layout = dict(
        header=HEAD.size,
        vocab=BOOK,
        model=MODEL,
        history=CAP * EVENT.size,
        images=3 * (YUV + INFO.size),
    )
    assert sum(layout.values()) == SIZE
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            design=DESIGN,
            bytes=SIZE,
            layout=layout,
            read_bytes=HEAD.size + 2 * (INFO.size + YUV),
            summary=summary,
            resumes=sum(v["resumed"] for v in records.values()),
            cpu=sum(v["cpu"] for v in records.values()),
        ),
    )
    print(SIZE, summary)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
