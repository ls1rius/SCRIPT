"""Reconstruct dynamic allocation using a feasible list and frozen score logs."""

import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_state_pair import exact, ranks, raw
from script.run_state_flex import ARMS, Flex, read, reader, tasks, validate, write


def rebuild(z):
    kept = {}
    for j, block in enumerate(z):
        for t, value in enumerate(block):
            slot = 18 * j + t
            rivals = [s for s in kept if slot - s < 4]
            kept[slot] = value
            if rivals or len(kept) > 30:
                victim = min(
                    rivals + [slot] if rivals else kept, key=lambda s: (kept[s], -s)
                )
                del kept[victim]
    return sorted(kept)


def run(root):
    prior = ROOT / read(root / "design.json")["readout"]
    src, _, targets = tasks(prior)
    d = read(root / "report.json")
    lists = {}
    for p in (src / "replay").glob("*.npy"):
        k = p.stem
        z = np.load(p)
        lists[k] = {"fixed": raw(p.with_suffix(".bank"))}
        for i, m in enumerate(ARMS):
            starts = rebuild(z[:, :, i])
            b = Flex.restore((root / "gpu" / m / k).read_bytes())
            assert starts == [validate(a) for a, _ in b.read()]
            lists[k][m] = starts
    assert len(lists) == 139

    def covered(k, m, p):
        return {i for i, s in enumerate(lists[k][m]) if (p - 1) // 10 - s in (0, 1, 2)}

    ev = Counter()
    seen = defaultdict(Counter)
    for row in d["events"]:
        k = row["clip"]
        for m in lists[k]:
            assert bool(covered(k, m, row["pnr"])) == row[m]
        ev[row["video"]] += row["learned"] - row["fixed"]
    assert abs(exact(list(ev.values())) - d["stats"]["events"]["fixed"]["p"]) < 1e-10
    qdiff = Counter()
    for row in d["rows"]:
        k, n = row["clip"], row["noun"]
        label = "repeated" if row["count"] > 1 else "singleton"
        group = seen[label]
        for m in lists[k]:
            folder = prior if m == "fixed" else root
            obj = read(folder / "gpu/shards/s0" / (k + ".json"))
            entry = obj["result"]["learned" if m == "fixed" else m]
            assert entry["starts"] == lists[k][m]
            chosen = set(ranks(entry["scores"][obj["nouns"].index(n)])[:8])
            cover = [covered(k, m, p) for p, _ in targets[k][n]]
            a = sum(bool(v) for v in cover)
            b = sum(bool(v & chosen) for v in cover)
            y = row[m]
            assert (
                a == y["present"]
                and b == y["event"]
                and bool(a) == y["30"]
                and bool(b) == y["8"]
            )
            for t, num in [
                ("events", a),
                ("returned", b),
                ("queries", int(a > 0)),
                ("hits", int(b > 0)),
            ]:
                group[m + "_" + t] += num
        qdiff[row["video"]] += row["learned"]["8"] - row["fixed"]["8"]
    assert abs(exact(list(qdiff.values())) - d["stats"]["query"]["fixed"]["p"]) < 1e-10
    write(
        root / "checked.json",
        {"sha": reader.sha(root / "report.json"), "n": len(lists), "groups": seen},
    )
    print(dict(seen))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
