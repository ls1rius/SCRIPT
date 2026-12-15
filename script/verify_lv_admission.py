"""Verify admission by membership at arrival and direct interval masks."""

from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import sources, read, Expanded, COUNT, spread


def run(d):
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    _, _, dense = sources(src)
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / read(dense / "design.json")["labels"])["rows"]
    }
    result = read(d / "bound.json")
    assigned = read(src / "assignments.json")
    jobs = read(ROOT / cfg["cue"] / "endpoint_inputs.json")
    n = max(v["n"] for v in read(src / "sealed.json")["results"].values())
    admitted = np.array([i in spread(i + 1, COUNT) for i in range(n)])
    rows = []
    for k, cert in result["by_video"].items():
        obj = Expanded.restore((src / "states" / k).read_bytes())
        times = obj.records()["ms"] / 1000
        live = spread(len(times), COUNT)
        assert len(cert["ordinals"]) == len(cert["witnesses"])
        used = set()
        for l, h, u in cert["witnesses"]:
            lo, hi = labels[u]
            ids = set(
                np.where((lo <= times) & (times < hi) & admitted[: len(times)])[0]
            )
            assert ids and not (ids & used)
            used.update(ids)
        for u, v in result["rows"].items():
            if v["key"] != k:
                continue
            lo, hi = labels[u]
            mask = (times >= lo) & (times < hi)
            hit = any(mask & admitted[: len(times)])
            assert hit == any(mask[cert["ordinals"]])
            times0 = assigned[u]["times"]["E"]
            times1 = jobs[u]["views"]["Z"] if u in jobs else times0
            seq = [
                any(mask),
                hit,
                any(mask[live]),
                any(lo <= t < hi for t in times0),
                any(lo <= t < hi for t in times1),
            ]
            assert seq == v["stages"]
            rows.append(seq)
    assert len(rows) == 1089 and np.sum(rows, 0).tolist() == result["totals"]["all"]
    print(np.sum(rows, 0))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
