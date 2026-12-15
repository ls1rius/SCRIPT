"""Recover old confirmation endpoints independently by scanning backward from a switch."""

from pathlib import Path
from collections import Counter, defaultdict
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_change_pairs import (
    inputs,
    read,
    write,
    reader,
    Paired,
    ARMS,
    PAIRS,
    FULL,
)


def run(root):
    inputs(root)
    result = read(root / "report.json")
    assert result["sealed"] == reader.sha(root / "sealed.json")
    meta = read(root / "metrics.json")
    assert reader.sha(root / "metrics.json") == read(root / "sealed.json")["sha"]
    events = defaultdict(list)
    for r in result["events"]:
        events[r["k"]].append(r)
    strata = defaultdict(Counter)
    lag = Counter()
    for k, rows in events.items():
        banks = {}
        for a in ARMS:
            f = root / "states" / (k + "_" + a)
            assert reader.sha(f) == meta[k]["sha"][a]
            banks[a] = Paired.restore(f.read_bytes())
        obj = banks["H"]
        names = list(obj.words())
        ids = sorted({r["i"] for r in rows})
        assert len(ids) == obj.info[2]
        fixed = set(obj.ordinal(j) for j in range(FULL))
        live = {
            a: fixed | {s.ordinal(j) for j in range(FULL, s.used())}
            for a, s in banks.items()
        }
        live["U"] = fixed
        for r in rows:
            i = r["i"]
            j = names.index(r["field"])
            v = obj.at(i - 1)[j + 6]
            assert v and obj.at(i)[j + 6] not in (0, v)
            old = set()
            for t in range(i - 1, 0, -1):
                now = obj.at(t)
                if now[-1] or now[6 + j] != v:
                    break
                if now[1 + j] == obj.at(t - 1)[1 + j] == v:
                    old.update((t - 1, t))
            for a, sites in live.items():
                assert r[a] == bool(sites & old and sites & {i - 1, i})
            rank = len(ids) - ids.index(i)
            lag[i - max(old)] += 1
            for group in [
                "retained" if rank <= PAIRS else "earlier",
                "two" if i - max(old) == 2 else "longer",
                r["field"],
            ]:
                c = strata[group]
                c["n"] += 1
                for a in live:
                    c[a] += r[a]
                c["gain"] += r["H"] - r["T"]
    print(dict(strata))
    write(
        root / "checked.json",
        dict(sha=reader.sha(root / "report.json"), lag=dict(lag), strata=dict(strata)),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
