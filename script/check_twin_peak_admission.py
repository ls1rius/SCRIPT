"""Independent schedule audit and hindsight envelope under compulsory insertions."""

from pathlib import Path
import sys, math, itertools
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_twin_peak_gap import read, reader, write, Luma


def available(slots, mask, full):
    values = {mask[i + j] for i in slots for j in (0, 1)}
    return any(x | y == full for x in values for y in values)


def run(root):
    cfg = read(root / "design.json")
    rec = read(root / "report.json")["branches"]
    audit = read(ROOT / cfg["source"] / "audit.json")
    bound = {r["uid"]: r for r in read(ROOT / cfg["bound"] / "report.json")["rows"]}
    rows = {}
    summaries = {}
    for k, r in rec.items():
        p = ROOT / cfg["luma"] / "states" / (k + "_four")
        obj = Luma.restore(p.read_bytes())
        val = {i: obj.at(i + 1)[1] for i in range(obj.header[5] - 1)}
        blocks = {}
        rank = lambda j: (-val[j], j)
        for i in sorted(val, key=rank):
            blocks.setdefault(i // 4, i)
        peaks = sorted(blocks.values())
        accepted = [
            t for h, t in enumerate(peaks) if t in sorted(peaks[: h + 1], key=rank)[:3]
        ]
        assert accepted == r["trace"]["K"] == r["trace"]["M"]
        assert sorted(accepted, key=rank)[:3] == r["peaks"]["K"]
        for mode in ("M", "F"):
            live = []
            writes = []
            for t in accepted if mode == "M" else peaks:
                pool = live + [t]
                if len(pool) < 4:
                    live = pool
                else:
                    first = min(pool, key=rank)
                    candidates = []
                    for j in pool:
                        if j == first or (mode == "M" and j == t):
                            continue
                        v = [i for i in pool if i != j]
                        x, y, z = v
                        gain = (
                            min(y - x, 8)
                            * min(z - y, 8)
                            * (1 + val[x])
                            * (1 + val[y])
                            * (1 + val[z])
                        )
                        candidates.append((-gain, v))
                    live = min(candidates)[1]
                if t in live:
                    writes.append(t)
            assert (
                writes == r["trace"][mode]
                and sorted(live, key=rank) == r["peaks"][mode]
            )
        if not audit[k]["intervals"]:
            continue
        # Reachable states at every accepted prefix. Keep the strongest seen and newest.
        states = {()}
        best = None
        for t in accepted:
            best = t if best is None else min(best, t, key=rank)
            states = {
                z
                for s in states
                for z in itertools.combinations(s + (t,), min(3, len(s) + 1))
                if t in z and best in z
            }
        assert all(tuple(sorted(r["peaks"][a])) in states for a in "KM")
        rows[k] = {}
        for ms in (0, 125):
            iv = [(lo - ms / 1000, hi + ms / 1000) for lo, hi in audit[k]["intervals"]]
            masks = [
                sum(1 << j for j, (lo, hi) in enumerate(iv) if lo <= i / 4 <= hi)
                for i in range(obj.header[5])
            ]
            ok = lambda slots: available(slots, masks, 2 ** len(iv) - 1)
            reachable = next((v for v in sorted(states) if ok(v)), None)
            row = dict(
                proposal=ok(peaks),
                ever=ok(accepted),
                reachable=bool(reachable),
                retained=ok(r["peaks"]["K"]),
            )
            assert list(row.values()) == sorted(row.values(), reverse=True)
            ref = bound[k[:-2]]["witness"][k[-1]][str(ms)]
            assert all(row[a] == bool(ref[a]) for a in ("proposal", "retained"))
            rows[k][ms] = dict(flags=row, example=reachable)
    for uid, r in bound.items():
        for ms in (0, 125):
            g = summaries.setdefault(r["task"] + str(ms), Counter())
            for a in ("proposal", "ever", "reachable", "retained"):
                g[a] += all(rows[uid + "_" + b][ms]["flags"][a] for b in "AB")
    print(summaries)
    write(root / "admission.json", dict(summary=summaries, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
