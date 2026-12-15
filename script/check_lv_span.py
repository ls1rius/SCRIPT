"""Forward audit on independent version records. No access to raw video."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, write, reader, sources, Journal
from script.report_lv_change_pairs import test
from script_core.lv_dispute import Dispute, ordinal, HEADER, MAX, LIMIT


from script_core.lv_span import Span


def independent(events, small, a):
    retained = []
    credits = {}
    for i in sorted(set(events) | set(small)):
        if i in events:
            fields = events[i]
            left = max(fields[min(fields)])
            retained.append((left, i))
            credits[i] = (
                sum(max(s) - 1 <= left <= max(s) for s in fields.values())
                if a == "W"
                else 0
            )
        cap = LIMIT - (i in small)
        while len(retained) > cap:
            candidates = [
                (credits[y[1]], z[1] - x[1], y[1], y)
                for x, y, z in zip(retained, retained[1:], retained[2:])
            ]
            retained.remove(min(candidates)[3])
    return retained


class Guard(Span):
    __slots__ = ("limit",)

    def at(self, i):
        assert i <= self.limit
        return super().at(i)


def run(root):
    spec = read(root / "design.json")
    src = ROOT / spec["source"]
    _, journal, dense = sources(src)
    base = ROOT / read(dense / "design.json")["source"]
    routes = read(base / "routes.json")
    prior = ROOT / spec["trace"] / "report.json"
    assert reader.sha(prior) == spec["trace_sha"]
    ref = {
        (r["key"], r["i"], r["field"]): r["169"]["both"] for r in read(prior)["rows"]
    }
    assert (
        reader.sha(src / "assignments.json")
        == "9b385754308d2c8bccbbe9a850da74a006e375a47bf29b681321cf87877f7774"
    )
    assigned = read(src / "assignments.json")
    seal = read(root / "sealed.json")["results"]
    old = read(src / "sealed.json")["results"]
    assert seal.keys() == old.keys()
    prior_path = ROOT / spec["prior"] / "report.json"
    assert reader.sha(prior_path) == spec["prior_sha"]
    fifo = {(r["key"], r["i"], r["field"]): r["P"] for r in read(prior_path)["rows"]}
    rows = []
    summary = Counter()
    for k, v in seal.items():
        assert v["minimum"] >= MAX - 2048
        assert v["commits"] - v["dropped"] == min(v["commits"], LIMIT)
        jp = journal / "states" / k
        assert reader.sha(jp) == read(journal / "verified" / (k + ".json"))["sha"]
        records = Journal.restore(jp.read_bytes()).records()
        events = {}
        for j in range(5):
            raw = records["raw"][:, j].tolist()
            state = records["state"][:, j].tolist()
            for i, b in enumerate(state):
                if not i or records["reset"][i] or state[i - 1] != b:
                    sites = {}
                if not b:
                    continue
                if raw[i] == raw[i - 1] == b:
                    for t in (i - 1, i):
                        sites[t] = [i - 1, i]
                if raw[i] != b:
                    assert sites and j >= 2
                    events.setdefault(i, {})[j] = sites.copy()
        recent = sorted(events)[-LIMIT:]
        assert len(events) == v["commits"]
        summary.update(
            dict(
                commits=len(events),
                n=len(records),
                resumes=v["resumes"],
                tiny=v["cpu"]["tiny"],
            )
        )
        f = base / "gpu/shards/s0" / (k + ".npz")
        assert reader.sha(f) == routes[k]["inputs"]
        with np.load(f) as z:
            ids = z["uids"].tolist()
            text = z["text"].astype(float)
        both = {}
        for a in "SW":
            path = root / "states" / (k + "_" + a)
            assert reader.sha(path) == v["sha"][a]
            obj = Guard.restore(path.read_bytes())
            obj.limit = len(records) - 1
            names = list(obj.words())
            pairs = [tuple(map(ordinal, p)) for p in obj.pairs()]
            assert pairs == independent(events, set(map(int, v["small"])), a), (k, a)
            buf, _ = obj.unpack()
            assert not any(
                b"".join(obj.images.data[p:q] for p, q in obj.regions())[len(buf) :]
            )
            grid = sorted(obj.images.ordinal(j) for j in range(169))
            thumbs = {t for pair in pairs for t in pair}
            live = thumbs | set(grid)
            summary.update(
                {
                    a + "_entries": len(pairs) * 2,
                    a + "_unique": len(thumbs),
                    a + "_added": len(live) - 169,
                    a + "_push": v["cpu"][a],
                }
            )
            packets = [obj.evidence(i) for i in grid]
            keys = np.stack([np.frombuffer(p[-768:], np.int8) for p in packets]).astype(
                float
            )
            scores = text @ keys.T / np.linalg.norm(keys, axis=1)
            for uid, line in zip(ids, scores, strict=True):
                if uid in assigned:
                    stamps = [
                        HEADER.unpack_from(packets[t])[0] / 1000
                        for t in np.argsort(-line, kind="stable")[:16]
                    ]
                    assert (
                        assigned[uid]["key"] == k
                        and assigned[uid]["times"]["E"] == stamps
                    )
                    summary[a + "_qa"] += 1
            for i, fields in events.items():
                obj.limit = i
                t = time.process_time()
                result = obj.query(i)
                summary[a + "_query"] += time.process_time() - t
                assert result["observation_image"] == (i if i in live else None)
                for j, sites in fields.items():
                    hit = sites.keys() & live
                    full = sites.keys() & set(grid)
                    support = result["fields"][names[j]]["belief_image"]
                    assert bool(hit) == bool(support)
                    if support:
                        s = support["ordinal"]
                        assert s in (full or hit) and sites[s] == support["pair"]
                    grid_both = int(i in grid and bool(full))
                    idx = (k, i, names[j])
                    assert grid_both == ref[idx]
                    both.setdefault(
                        idx,
                        dict(
                            key=k,
                            i=i,
                            field=names[j],
                            recent=i in recent,
                            grid=grid_both,
                            P=fifo[idx],
                            decile=10 * i // len(records),
                        ),
                    )[a] = int(i in live and bool(hit))
        rows.extend(both.values())
    assert (
        len(rows) == len(ref) == 35639
        and summary["W_qa"] == summary["S_qa"] == len(assigned) == 1096
    )
    stat = test([r["key"] for r in rows], [r["W"] - r["S"] for r in rows])
    totals = {}
    for group in ("all", "recent", "early"):
        data = [r for r in rows if group == "all" or r["recent"] == (group == "recent")]
        totals[group] = dict(n=len(data))
        for a in ("grid", "P", "S", "W"):
            hit = [r for r in data if r[a]]
            totals[group][a] = dict(
                fields=len(hit),
                steps=len({(r["key"], r["i"]) for r in hit}),
                deciles=len({(r["key"], r["decile"]) for r in hit}),
            )
    print(summary, totals, stat)
    write(
        root / "report.json", dict(summary=summary, totals=totals, stat=stat, rows=rows)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
