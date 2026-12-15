"""Audit H460 binary stores and query-time order without access to the stream."""

from pathlib import Path
from collections import Counter
import sys, io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_h4 import read, reader, write, HEADER, SHAPE
from script.run_lv_residual import batches
from script_core.lv_keybits import SIGNS
from scipy.linalg import hadamard
from script.run_lv_h460 import sources, Wide, source


def audit(root):
    _, bits, rs = sources(root)
    _, _, spec, _ = source(rs)
    labels = {r["uid"]: r["interval"] for r in read(ROOT / spec["labels"])["rows"]}
    report = read(root / "report.json")
    assert reader.sha(root / "sealed.json") == report["sealed"]
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["metrics"]
    meta = read(root / "metrics.json")
    rows = {r["uid"]: r for r in report["rows"]}
    w = hadamard(256) / 16
    images = near = queries = 0
    ranks = {"lost": [], "new_miss": []}
    for k, old, ids, q in batches(rs):
        path = root / "states" / k
        assert reader.sha(path) == meta[k]["sha"]
        bank = Wide.restore(path.read_bytes())
        assert bank.log[4:] == old.log[4:]
        times = []
        keys = []
        for j in sorted(range(460), key=bank.ordinal):
            packet = bank.slot(j)[4:]
            stamp, n = HEADER.unpack_from(packet)
            assert (
                stamp == bank.at(bank.ordinal(j))[0]
                and n + 8 <= bank.room
                and not any(packet[n + 8 : bank.room])
            )
            with Image.open(io.BytesIO(packet[8 : 8 + n])) as im:
                im.load()
                assert im.size == SHAPE
            times.append(stamp / 1000)
            keys.append(bytes(packet[-384:]))
            images += 1
        raw = np.frombuffer(b"".join(keys), np.uint8)
        x = np.stack([raw % 16, raw // 16], axis=1).reshape(460, 768).astype(float) - 7
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        sims = q.astype(float) @ ((x.reshape(-1, 256) @ w).reshape(460, 768) * SIGNS).T
        times = np.array(times)
        mask = np.isin(times, [old.at(old.ordinal(j))[0] / 1000 for j in range(384)])
        assert mask.sum() == 384
        for uid, z in zip(ids, sims, strict=True):
            if uid not in rows:
                continue
            queries += 1
            r = rows[uid]
            lo, hi = labels[uid]
            inside = (times >= lo) & (times < hi)
            rank = np.argsort(-z, kind="stable")
            loc = np.searchsorted(times, r["times"])
            assert times[loc].tolist() == r["times"]
            if not np.array_equal(rank[:16], loc):
                assert abs(z[rank[:16]] - z[loc]).max() < 1e-6
                near += 1
            assert r["coverage"] == dict(H=int(inside[mask].any()), W=int(inside.any()))
            assert r["hits"]["W"] == int(inside[loc].any())
            if inside.any() and not r["hits"]["W"]:
                best = int(np.flatnonzero(inside[rank])[0]) + 1
                if r["hits"]["H"]:
                    ranks["lost"].append(best)
                if not r["coverage"]["H"]:
                    ranks["new_miss"].append(best)
    assert (images, queries) == (83 * 460, 1089)
    print(images, queries, near, ranks)
    write(
        root / "checked.json",
        dict(
            report=reader.sha(root / "report.json"),
            images=images,
            queries=queries,
            near=near,
            ranks=ranks,
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
