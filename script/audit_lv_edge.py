"""Independent LV edge ranking, JPEG, and localization checks."""

from pathlib import Path
import sys, struct, io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_edge import reader, read, write, DESIGN
from script_core.online_retention import spread


def run(root, *, design=DESIGN, feature_root=None):
    assert reader.sha(root / "design.json") == design
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    labels = {r["uid"]: r["interval"] for r in read(ROOT / cfg["labels"])["rows"]}
    report = read(root / "report.json")
    ref = {r["uid"]: r for r in report["rows"]}
    checked = images = 0
    for k, v in read(root / "metrics.json").items():
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            text, ids = z["text"], z["uids"]
        with np.load((feature_root or src) / "gpu/shards/s0" / (k + ".npz")) as z:
            keys, ts = z["keys"], z["ts"]
        codes = [int.from_bytes(np.packbits(x >= 0).tobytes(), "big") for x in keys]
        jumps = [(x ^ y).bit_count() for x, y in zip(codes, codes[1:])]
        peak = [
            max(range(i, min(i + 4, len(jumps))), key=jumps.__getitem__)
            for i in range(0, len(jumps), 4)
        ]
        wins = sorted(sorted(peak, key=jumps.__getitem__, reverse=True)[:152])
        for a, sites in dict(
            P=wins,
            D=[i + 1 for i in wins],
            F=[i // 4 * 4 for i in wins],
            U=spread(len(keys), 152),
        ).items():
            file = root / "states" / (k + "." + a)
            assert reader.sha(file) == v["arms"][a]["sha"]
            buf = file.read_bytes()
            assert len(buf) == 842548 and not any(buf[14 + 152 * 5471 :])
            seen = set()
            for j in range(152):
                offset = 14 + j * 5471
                i, b, d, t, n = struct.unpack_from("<IIHII", buf, offset)
                assert t == ts[i] and n + 8 <= 4693 and i not in seen
                seen.add(i)
                if a != "U":
                    assert b in wins and jumps[b] == d
                img = Image.open(io.BytesIO(buf[offset + 18 : offset + 18 + n]))
                img.load()
                images += 1
                assert buf[offset + 4703 : offset + 5471] == keys[i].tobytes()
            assert sorted(seen) == sites
            x = keys[sites].astype(float)
            scores = (text.astype(float) @ x.T) / np.linalg.norm(x, axis=1)
            for uid, s in zip(ids, scores):
                if uid not in ref:
                    continue
                assert ref[uid]["key"] == k
                lo, hi = labels[uid]
                order = sorted(range(152), key=lambda z: -s[z])
                for suffix, limit in [("", 16), ("_stored", 152)]:
                    assert ref[uid][a + suffix] == any(
                        lo <= ts[sites[j]] / 1000 < hi for j in order[:limit]
                    )
                checked += 1
    assert images == 50464 and checked == 4356
    out = dict(
        at=reader.now(),
        images=images,
        queries=checked,
        report=reader.sha(root / "report.json"),
    )
    write(root / "audit.json", out)
    print(out)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
