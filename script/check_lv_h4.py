"""Audit paired H4 binary stores and query-time order without access to the stream."""

from pathlib import Path
from collections import Counter
import sys, io
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_h4 import read, reader, write, DESIGN, HEADER, SHAPE, H4, H4Large
from script.run_lv_residual import batches
from script_core.lv_keybits import SIGNS
from scipy.linalg import hadamard


def audit(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    report = read(root / "report.json")
    assert report["complete"] and reader.sha(root / "metrics.json") == report["metrics"]
    stats = read(root / "metrics.json")
    bits = ROOT / cfg["source"]
    assert reader.sha(bits / "report.json") == cfg["sha"]
    ref = read(bits / "report.json")
    old = {r["uid"]: r for r in ref["rows"]}
    rs = ROOT / read(bits / "design.json")["source"]
    quality = {a: Counter() for a in "CL"}
    images = queries = near = 0
    w = hadamard(256).astype(np.float64) / 16
    for k, original, ids, q in batches(rs):
        codes = []
        for a, cls in zip("CL", [H4, H4Large]):
            path = root / "states" / (k + "." + a)
            v = stats[k][a]
            assert reader.sha(path) == v["sha"]
            if a == "C":
                assert v["sha"] == ref["hashes"][k]["H"]
            bank = cls.restore(path.read_bytes())
            assert bank.log[4:] == original.log[4:] and bank.info == original.info
            quality[a].update(v["quality"])
            total = 0
            packed = []
            for j in range(384):
                assert bank.ordinal(j) == original.ordinal(j)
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
                images += 1
                total += n
                packed.append(bytes(packet[-384:]))
            assert total == v["size"]
            codes.append(packed)
        assert codes[0] == codes[1]
        perm = np.argsort([original.ordinal(i) for i in range(384)])
        times = np.array([original.at(original.ordinal(j))[0] / 1000 for j in perm])
        raw = np.frombuffer(b"".join(codes[1]), np.uint8).reshape(384, 384)[perm]
        values = (
            np.stack((raw % 16, raw // 16), axis=-1).reshape(384, 768).astype(float) - 7
        )
        values /= np.linalg.norm(values, axis=1, keepdims=True)
        # Decode the sign-flipped basis rather than transform the queries.
        x = (values.reshape(-1, 256) @ w).reshape(384, 768) * SIGNS
        similarity = q.astype(float) @ x.T
        for uid, z in zip(ids, similarity, strict=True):
            if uid not in old:
                continue
            expected = old[uid]["times"]["H"]
            rank = np.argsort(-z, kind="stable")[:16]
            actual = times[rank].tolist()
            if actual != expected:
                loc = np.searchsorted(times, expected)
                assert times[loc].tolist() == expected
                assert np.max(abs(z[rank] - z[loc])) < 1e-6
                near += 1
            queries += 1
    assert images == 83 * 384 * 2 and queries == 1089
    delta = np.array([r["L"]["mse"] - r["C"]["mse"] for _, r in sorted(stats.items())])
    draws = np.random.default_rng(1213).integers(len(delta), size=(10000, len(delta)))
    np.testing.assert_allclose(
        np.percentile(delta[draws].mean(1), [2.5, 97.5]), report["ci"]
    )
    print(images, queries, near, quality)
    write(
        root / "checked.json",
        dict(
            report=reader.sha(root / "report.json"),
            quality=quality,
            images=images,
            queries=queries,
            near_tie_lists=near,
            better=int(sum(delta < 0)),
        ),
    )


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
