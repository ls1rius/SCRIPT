"""First-loss accounting from sealed timestamp logs. No reader or raw video."""

from pathlib import Path
import sys
from collections import Counter
from bisect import bisect_right

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import read, write, reader, Linked
from script_core.twin_luma_small import Luma

CHAIN = ["grid", "two", "proposal", "retained", "PL"]


def stab(iv, points):
    # Earliest ending uncovered interval, last admissible point.
    pts = sorted(set(points))
    witness = []
    for lo, hi in sorted(iv, key=lambda z: z[1]):
        if witness and lo <= witness[-1] <= hi:
            continue
        j = bisect_right(pts, hi) - 1
        if j < 0 or pts[j] < lo:
            return None
        witness.append(pts[j])
    return witness


def diagnose(iv, ts, peaks):
    allsites = list(range(len(ts)))

    def sides(p):
        return [j for i in p for j in (i, i + 1)]

    def solve(indices, limit=2):
        w = stab(iv, [ts[i] for i in indices])
        return w if w and len(w) <= limit else None

    plans = dict(
        grid=solve(allsites, len(iv)),
        two=solve(allsites),
        proposal=solve(sides(peaks)),
        retained=solve(sides(peaks[:3])),
        PL=solve(peaks[:2]),
        three=solve(peaks[:3]),
        six=solve(peaks[:6]),
        eight=solve(peaks[:8]),
    )
    plans["linked"] = next(
        (solve([j, j + 1]) for j in peaks[:3] if solve([j, j + 1])), None
    )
    assert all(not plans[y] or plans[x] for x, y in zip(CHAIN, CHAIN[1:]))
    return plans


def run(d):
    assert (
        reader.sha(d / "design.json")
        == "30ddd6e1a805a814cba7026651819bce652d6f353dcf6a36b855a2769c5a3da0"
    )
    cfg = read(d / "design.json")
    for f, v in cfg["hashes"].items():
        assert reader.sha(ROOT / f) == v
    l, s = ROOT / cfg["source"], ROOT / cfg["luma"]
    audit = read(l / "audit.json")
    seal = read(l / "sealed.json")["results"]
    prior = read(s / "records.json")
    summaries = {}
    rows = []
    for uid in sorted({k[:-2] for k in audit}):
        branches = {}
        for b in "AB":
            k = uid + "_" + b
            ref = prior[k]["arms"]["four"]
            path = s / "states" / (k + "_four")
            assert reader.sha(path) == ref["sha"]
            obj = Luma.restore(path.read_bytes())
            n = ref["n"]
            assert n == seal[k]["n"] == obj.header[5]
            log = [obj.at(i) for i in range(n)]
            ts = [r[0] for r in log]
            assert ts == [i / 4 for i in range(n)]
            scores = [r[1] for r in log[1:]]
            peaks = sorted(
                [
                    max(range(i, min(i + 4, n - 1)), key=scores.__getitem__)
                    for i in range(0, n - 1, 4)
                ],
                key=lambda i: -scores[i],
            )
            path = l / "states" / k
            assert reader.sha(path) == seal[k]["sha"]
            x = Linked.restore(path.read_bytes())
            assert peaks[:3] == seal[k]["peaks"]
            assert sorted([x.info(j)[0] for j in range(6)]) == sorted(
                [i + r for i in peaks[:3] for r in (0, 1)]
            )
            assert sorted(peaks[:2]) == [r[0] for r, _ in x.read("PL")]
            if not audit[k]["intervals"]:
                continue
            branches[b] = {}
            for ms in (0, 125):
                iv = [
                    (lo - ms / 1000, hi + ms / 1000) for lo, hi in audit[k]["intervals"]
                ]
                plans = diagnose(iv, ts, peaks)
                if not ms:
                    assert int(bool(plans["PL"])) == audit[k]["hits"]["PL"]
                branches[b][ms] = plans
        if not branches:
            continue
        assert len(branches) == 2
        task = audit[k]["task"]
        rows.append(dict(uid=uid, task=task, witness=branches))
        for ms in (0, 125):
            c = summaries.setdefault(task + str(ms), Counter())
            both = {m: all(branches[b][ms][m] for b in "AB") for m in plans}
            c.update(both)
            c["n"] += 1
            c["lost_" + next((m for m in CHAIN if not both[m]), "none")] += 1
            c["six_gain"] += int(both["six"] and not both["retained"])
            c["six_loss"] += int(both["retained"] and not both["six"])
    assert len(rows) == 123
    print(summaries)
    write(d / "report.json", dict(summary=summaries, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
