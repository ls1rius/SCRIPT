"""Logical access counters and isolated Python allocations for two-sided lookups."""

import sys, time, tracemalloc
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_evict import inputs, read, write, reader, DESIGN
from script_core.lv_change_pairs import Paired, trace_pair, HEAD, META, HEADER, PACKED
from script_core.lv_change_evict import History


class Meter:
    __slots__ = ()

    @property
    def header(self):
        self.cost += HEAD.size
        return super().header

    @property
    def info(self):
        self.cost += META.size
        return super().info

    def at(self, i):
        self.cost += PACKED.size
        return super().at(i)

    def ordinal(self, j):
        self.cost += 4
        return super().ordinal(j)

    def words(self):
        self.cost += 4096
        return super().words()


class Original(Meter, Paired):
    __slots__ = ("cost",)
    cost_default = 0

    def __getattr__(self, name):
        if name == "cost":
            return 0
        raise AttributeError(name)


class Updated(Meter, History):
    __slots__ = ("cost",)

    def __getattr__(self, name):
        if name == "cost":
            return 0
        raise AttributeError(name)


def profile(path, arm, events):
    raw = path.read_bytes()
    cls = Paired if arm == "H" else History
    instrumented = Original if arm == "H" else Updated
    state = cls.restore(raw)
    proxy = instrumented.restore(raw)
    measurements = []
    for r in events:
        proxy.cost = 0
        item = trace_pair(proxy, r["field"], r["i"], images=True)
        meta = proxy.cost
        frames = [item[side]["image"] for side in ("old", "new") if item[side]["image"]]
        jpeg = sum(len(v["jpeg"]) for v in frames)
        assert (len(frames) == 2) == bool(r[arm])
        measurements.append([meta + len(frames) * HEADER.size, jpeg, len(frames)])
    if not events:
        return [], 0, 0
    t = time.process_time_ns()
    for r in events:
        trace_pair(state, r["field"], r["i"], images=True)
    ns = time.process_time_ns() - t
    # The store and inputs predate tracing. Sample highest JPEG load per stream.
    r = events[max(range(len(events)), key=lambda j: measurements[j][1])]
    tracemalloc.start()
    result = trace_pair(state, r["field"], r["i"], images=True)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert result["ordinal"] == r["i"]
    return measurements, ns, peak


def run(root):
    inputs(root)
    cp = ROOT / read(root / "design.json")["source"]
    report = read(root / "report.json")
    assert report["design"] == DESIGN
    meta = read(root / "metrics.json")
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["sha"]
    stats = {}
    for a in "HGBE":
        data = []
        ns = peak = 0
        for k, m in meta.items():
            path = (cp if a == "H" else root) / "states" / (k + "_" + a)
            assert reader.sha(path) == m["sha"][a]
            events = [r for r in report["events"] if r["k"] == k]
            y, t, p = profile(path, a, events)
            data.extend(y)
            ns += t
            peak = max(peak, p)
        arr = np.array(data)
        assert len(arr) == 6866 and sum(arr[:, 2] == 2) == report["stats"][a]
        row = dict(
            metadata=float(arr[:, 0].mean()),
            jpeg=float(arr[:, 1].mean()),
            max_bytes=int(arr[:, :2].sum(1).max()),
            p95_bytes=float(np.percentile(arr[:, :2].sum(1), 95)),
            images=int(arr[:, 2].sum()),
            microseconds=ns / len(arr) / 1000,
            python_sample_peak=peak,
        )
        print(a, row)
        stats[a] = row
    write(root / "reads.json", dict(sha=reader.sha(root / "report.json"), stats=stats))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
