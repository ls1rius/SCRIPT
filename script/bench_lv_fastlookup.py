"""Time metadata queries from the sealed bytes only and independently compare outputs."""

from pathlib import Path
import sys, time, tracemalloc
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, Expanded
from script_core.lv_fastlookup import Fast


def sample(data, rng):
    n = len(data)
    idx = set(
        rng.choice(n, 32, replace=False).tolist() + [0, 1, 15, 16, 17, n - 2, n - 1]
    )
    for x in [
        np.flatnonzero(data["reset"]),
        np.flatnonzero(np.any(data["state"][1:] != data["state"][:-1], axis=1)) + 1,
    ]:
        if len(x):
            idx.update(x[[0, len(x) // 2, -1]].tolist())
    return sorted(idx)


def cost(task):
    t = time.process_time_ns()
    result = task()
    return result, time.process_time_ns() - t


def peak(task):
    tracemalloc.start()
    try:
        result = task()
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def run(root):
    assert (
        reader.sha(root / "design.json")
        == "4ca1a17ff52aaf5a6871348bb96d6834a127432e3a0e4ed6e5bba4c608ccf47c"
    )
    cfg = read(root / "design.json")
    src = ROOT / cfg["source"]
    assert reader.sha(src / "sealed.json") == cfg["sha"]
    rng = np.random.default_rng(1214)
    rows = {}
    for k, v in sorted(read(src / "sealed.json")["results"].items()):
        f = src / "states" / k
        assert reader.sha(f) == v["sha"]
        buf = f.read_bytes()
        stores = [Expanded.restore(buf), Fast.restore(buf)]
        ordinary = stores[0].records()
        ids = sample(ordinary, rng)
        n = len(ordinary)
        order = rng.permutation(n).tolist()
        counts = dict(row=n, records=1, snapshot=len(ids), latest=16)
        info = {}
        for name, count in counts.items():

            def tasks(obj):
                return {
                    "row": lambda: [obj.at(i) for i in order],
                    "records": obj.records,
                    "snapshot": lambda: [obj.snapshot(i) for i in ids],
                    "latest": lambda: [obj.snapshot() for _ in range(count)],
                }[name]

            baseline = None
            times = [0, 0]
            for j in rng.permutation(2):
                value, times[j] = cost(tasks(stores[j]))
                if baseline is None:
                    baseline = value
                elif name == "records":
                    assert np.array_equal(baseline, value)
                else:
                    assert baseline == value
            info[name] = dict(count=count, ns=times)
        assert all(s.encode() == buf for s in stores)
        rows[k] = info
    assert len(rows) == 83
    longest = max(rows, key=lambda k: rows[k]["row"]["count"])
    buf = (src / "states" / longest).read_bytes()
    peaks = []
    for cls in [Expanded, Fast]:
        obj = cls.restore(buf)
        peaks.append(
            dict(
                records=peak(obj.records),
                snapshot=peak(obj.snapshot),
                row=peak(lambda: obj.at(15)),
            )
        )
    summary = {}
    for key in info:
        count = sum(v[key]["count"] for v in rows.values())
        times = np.array([v[key]["ns"] for v in rows.values()])
        summary[key] = dict(
            n=count,
            mean_us=(times.sum(0) / count / 1000).tolist(),
            faster=int(sum(times[:, 0] > times[:, 1])),
        )
    print(summary, peaks)
    write(
        root / "report.json",
        dict(summary=summary, peaks=peaks, longest=longest, rows=rows),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
