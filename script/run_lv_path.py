"""Freeze storage, ranking, encoding and hit transitions without opening answer scores."""

from pathlib import Path
from collections import Counter, defaultdict
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_mini_qa import (
    reader,
    read,
    write,
    Mini,
    mini_inputs,
    select,
    packets,
    frame,
)
from script.run_lv_linked_qa import packets as full_packets, frame as full_frame

DESIGN = "0b14ea5fdabc43896e3d17edab805f4ae5d92847b207bdc92b4853b1a3015679"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    cfg = read(root / "design.json")
    paths = [ROOT / cfg[name] / "7b" for name in ["mini", "full"]]
    for p, h in zip(paths, cfg["hashes"]):
        assert reader.sha(p / "frozen_hashes.json") == h
        reader.clean.verify(p)
    assert reader.sha(ROOT / cfg["labels"]) == cfg["labels_sha"]
    return cfg, paths


def decode(path, unpack):
    count, times, entries = unpack(path)
    assert count == len(times) == len(entries) == len(set(times))
    return dict(zip(times, entries))


def prepare(root):
    cfg, (small, large) = inputs(root)
    mcfg = read(small / "design.json")
    m = ROOT / mcfg["mini"]
    assert reader.sha(m / "report.json") == mcfg["mini_sha"]
    refs = {r["uid"]: r for r in read(m / "report.json")["rows"]}
    _, dense, _ = mini_inputs(m)
    spec = read(dense / "design.json")
    base = ROOT / spec["source"]
    assert reader.sha(base / "routes.json") == spec["routes_sha"]
    routes = read(base / "routes.json")
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"]
    }
    c, old = [read(p / "candidates.json") for p in [small, large]]
    jobs, prior = [read(p / "queries.json") for p in [small, large]]
    assert c.keys() == old.keys() == labels.keys() and len(c) == 1096
    rows = []
    cache = {}
    for k, meta in read(m / "metrics.json").items():
        a, b = "mini_" + k, "journal_" + k
        if a not in jobs:
            continue
        p = small / "banks" / a
        assert reader.sha(p) == meta["sha"]
        mini = decode(p, packets)
        full = decode(large / "banks" / b, full_packets)
        assert len(mini) == 384 and len(full) == 152 and full.keys() < mini.keys()
        z = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(z) == routes[k]["inputs"]
        with np.load(z) as data:
            ids = data["uids"].tolist()
            ts, ss, ranks = select(Mini.restore(p.read_bytes()), data["text"])
        assert set(ts) == set(mini) and set(ss) == set(full)
        pixels = {}
        for i, u in enumerate(ids):
            if u not in c:
                continue
            assert old[u]["key"] == c[u]["key"] == k
            job = jobs[a][u]
            prev = prior[b][u]
            assert job["prompt"] == prev["prompt"]
            views = {n: job["views"][c[u]["aliases"][n]] for n in "DF"}
            assert views["F"] == prev["views"][old[u]["aliases"]["U"]]
            for n in "DF":
                assert (
                    views[n] == sorted(ranks[n][i].tolist())
                    and len(set(views[n])) == 16
                )
            for t in views["F"]:
                if t not in pixels:
                    x = np.asarray(frame(mini[t]), np.int32)
                    y = np.asarray(full_frame(full[t]), np.int32)
                    assert x.shape == y.shape == (196, 336, 3)
                    pixels[t] = int(np.square(x - y).sum(dtype=np.int64))
            mse = sum(pixels[t] for t in views["F"]) / (16 * 196 * 336 * 3)
            f, d = map(set, [views["F"], views["D"]])
            extra = d - full.keys()
            lost = f - d
            displaced = [j + 1 for j, t in enumerate(ranks["F"][i]) if t in lost]
            row = dict(
                uid=u,
                key=k,
                mse=mse,
                extra=len(extra),
                removed=len(lost),
                first_lost=min(displaced, default=None),
                shared_added=len(d - f - extra),
                times=views,
                storage="untimed",
                hit="untimed",
            )
            if labels[u] is not None:
                lo, hi = labels[u]
                count = lambda times: sum(lo <= t < hi for t in times)
                x, y = count(mini), count(full)
                hd, hf = count(d), count(f)
                ref = refs[u]
                assert [int(v > 0) for v in [x, y, hd, hf]] == [
                    ref[n] for n in ["dense", "small", "D", "F"]
                ]
                row.update(
                    storage="common" if y else "new" if x else "absent",
                    hit=str(int(hd > 0)) + str(int(hf > 0)),
                    duration=hi - lo,
                    dense=x,
                    small=y,
                    D=hd,
                    F=hf,
                    added_hit=count(extra),
                    lost_hit=count(lost),
                )
                assert hd - hf == count(d - f) - count(lost)
            rows.append(row)
        cache[k] = len(pixels)
    assert len({r["uid"] for r in rows}) == len(rows) == 1096
    median = float(np.median([r["mse"] for r in rows]))
    for r in rows:
        r["distortion"] = "low" if r["mse"] < median else "high"
    counts = Counter(r["storage"] + "_" + r["hit"] for r in rows)
    print(counts, median, sum(cache.values()), sum(r["shared_added"] for r in rows))
    write(
        root / "inputs.json",
        dict(design=DESIGN, median=median, comparisons=cache, counts=counts, rows=rows),
    )


if __name__ == "__main__":
    prepare(Path(sys.argv[1]))
