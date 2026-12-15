"""Offline cache for counterfactual policies. Never a live memory bank."""

import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_adaptive_quality import DESIGN, arrivals, read, reader, spread, write
from script_core.quality_codec import LOW, STRIDE, options
from script_core.webp_grid import SIZE, WebGrid


def job(root, web, k, c):
    path = Path(c["path"])
    assert reader.sha(path) == c["sha"]
    want = set(spread(c["n"], 192))
    prev = (web / "banks" / k).read_bytes()
    assert reader.sha(web / "banks" / k) == read(web / "hashes.json")[k]["sha"]
    idx = {int(t): 4 + j * SIZE for j, t in enumerate(WebGrid.restore(prev).times())}
    dest = root / "options" / (k + ".dat")
    cpu = time.process_time()
    ids = []
    matched = 0
    with dest.open("xb") as w:
        for i, p in arrivals(path, c["n"]):
            x = options(p)
            assert len(x) == STRIDE
            w.write(x)
            ids.append(i)
            if i in want:
                s = idx[i]
                assert x[:LOW] == prev[s : s + LOW]
                matched += 1
    assert matched == 192
    result = {"sha": reader.sha(dest), "cpu": time.process_time() - cpu, "ids": ids}
    write(dest.with_suffix(".json"), result)
    return k, len(ids)


def cache(root):
    assert reader.sha(root / "design.json") == DESIGN
    web = ROOT / read(root / "design.json")["web"]
    cases = {
        k: c
        for d in sorted(root.glob("gpu-*"))
        for k, c in read(d / "protocol.json")["cases"].items()
    }
    assert len(cases) == 83
    (root / "options").mkdir()
    counts = {}
    with ProcessPoolExecutor(16) as pool:
        pending = [
            pool.submit(job, root, web, k, c)
            for k, c in sorted(cases.items(), key=lambda z: -z[1]["n"])
        ]
        for fut in as_completed(pending):
            k, n = fut.result()
            counts[k] = n
            write(
                root / "codec.json",
                {
                    "at": reader.now(),
                    "completed": len(counts),
                    "planned": len(cases),
                    "frames": sum(counts.values()),
                    "counts": counts,
                },
            )
    assert sum(counts.values()) == 63242


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    cache(p.parse_args().out.resolve())
