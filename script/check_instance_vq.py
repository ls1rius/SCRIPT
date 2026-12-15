"""Independent scalar top-1 reconstruction and exact paired tests for instance lookup."""

import sys
from pathlib import Path
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_instance_vq import read, write, reader, collect
from script.check_recent_replica import exact


def run(root):
    cases = collect(root)
    report = read(root / "report.json")
    results = {r["uid"]: r for r in report["rows"]}
    f = root / "gpu/shards/s0"
    with np.load(f / "queries.npz") as z:
        ids = z["ids"].tolist()
        query = np.concatenate((z["text"][:, None], z["crops"]), axis=1).astype(float)
        query /= np.linalg.norm(query, axis=2, keepdims=True)
    count = 0
    pairs = Counter()
    for u, vectors in zip(ids, query, strict=True):
        q = cases[u]
        data = (f / (q["clip"] + "_" + str(q["n"]) + ".bin")).read_bytes()
        n = int.from_bytes(data[:8], "little")
        assert (
            len(data) == 1036296 and n == q["n"] and (n - 1) * 30 < q["limit"] <= n * 30
        )
        raw = np.ndarray(
            (n, 960),
            np.uint8,
            buffer=data,
            offset=8 + 128 * 6144 + 16,
            strides=(976, 1),
        )
        codes = (
            np.stack([(raw // d) % 4 for d in (1, 4, 16, 64)], axis=2)
            .reshape(n, 5, 768)
            .astype(np.float32)
            - 1.5
        )
        codes /= np.sqrt(np.sum(codes**2, axis=2, keepdims=True))
        for a, v in [
            ("H", vectors[0] + vectors[1]),
            ("C", vectors[0] + vectors[2]),
            ("T", vectors[0]),
            ("V", vectors[1]),
        ]:
            sims = np.einsum("ijk,k->ij", codes[:, 1:], v)
            value, step, neg = max(
                (float(val), i, -j)
                for i, row in enumerate(sims)
                for j, val in enumerate(row)
            )
            output = results[u]["routes"][a]
            assert step == output["time"] and -neg == output["region"]
            hits = [
                r
                for r in q["track"]
                if abs(r["video_frame_number"] - q["start"] - 30 * step) <= 3
            ]
            assert int(bool(hits)) == results[u]["hits"][a]
            count += 1
        for a in ("C", "T"):
            pairs[a, q["video"]] += results[u]["hits"]["H"] - results[u]["hits"][a]
    assert len(cases) == len(results) == 182 and count == 728
    for a in ("C", "T"):
        assert (
            exact([v for (b, k), v in pairs.items() if b == a])
            == report["stats"]["tests"]["H-" + a]["p"]
        )
    write(
        root / "checked.json",
        dict(
            at=reader.now(),
            complete=True,
            count=count,
            source=reader.sha(root / "report.json"),
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
