"""Exact offline bounds for one pair per epoch. Does not read any frames."""

from pathlib import Path
import sys, itertools
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_twin_peak_gap import read, write, reader, Luma
from script_core.twin_local import Y


def ceiling(groups, rank, mask, full):
    # If two hits are possible, they require at most two designated peak pairs.
    # Choose lowest-scoring candidates everywhere else, minimizing competition.
    witness = {}
    available = [
        (p, mask[p], mask[p + 1]) for g in groups for p in g if mask[p] or mask[p + 1]
    ]
    minimum = [max(g, key=rank) for g in groups]
    for (p, a, b), (q, c, d) in itertools.combinations_with_replacement(available, 2):
        if not any(x | y == full for x in (a, b) for y in (c, d)):
            continue
        witness.setdefault("proposal", [p, q])
        if p != q and p // 16 == q // 16:
            continue
        witness.setdefault("epoch", [p, q])
        schedule = minimum.copy()
        schedule[p // 16] = p
        schedule[q // 16] = q
        top = sorted(schedule[:-1], key=rank)[:2] + schedule[-1:]
        if p in top and q in top:
            witness["final"] = dict(required=[p, q], schedule=schedule, top=top)
            break
    return witness


def run(root):
    assert (
        reader.sha(root / "followup.json")
        == "a6637b9d33fa1e93f330d7af23af014b38f9fd6dab3113f574341f563723b153"
    )
    spec = read(root / "design.json")
    audit = read(ROOT / spec["source"] / "audit.json")
    records = read(root / "sealed.json")["results"]
    report = read(root / "report.json")
    out = {}
    for k, r in records.items():
        if not audit[k]["intervals"]:
            continue
        log = Luma.restore(
            (ROOT / spec["luma"] / "states" / (k + "_four")).read_bytes()
        )
        values = [log.at(i)[1] for i in range(1, r["n"])]
        rank = lambda p: (-values[p], p)
        peaks = [
            min(range(i, min(len(values), i + 4)), key=rank)
            for i in range(0, len(values), 4)
        ]
        groups = [peaks[i : i + 4] for i in range(0, len(peaks), 4)]
        local = {}
        for i, p in enumerate(peaks):
            history = [values[j] for j in peaks[max(0, i - 4) : i]]
            local[p] = values[p] / (4 * Y + sum(history) / max(1, len(history)))
        out[k] = {}
        for ms in (0, 125):
            iv = [(l - ms / 1000, h + ms / 1000) for l, h in audit[k]["intervals"]]
            mask = [
                sum(1 << j for j, (l, h) in enumerate(iv) if l <= i / 4 <= h)
                for i in range(r["n"])
            ]
            full = 2 ** len(iv) - 1
            w = ceiling(groups, rank, mask, full)
            f = {a: int(a in w) for a in ("proposal", "epoch", "final")}
            for a, v in r["arms"].items():
                p, q = sorted(v["top"], key=lambda p: (-local[p], p))[:2]
                f[a] = int(mask[p] | mask[q] == full)
                base = report["branches"][k][a][str(ms)]
                assert (
                    f[a] <= base["final"] <= f["final"] <= f["epoch"] <= f["proposal"]
                )
                assert base["ever"] <= f["epoch"]
            out[k][ms] = dict(flags=f, witness=w)
    summary = {}
    for k in out:
        if k.endswith("_B"):
            continue
        for ms in (0, 125):
            g = summary.setdefault(audit[k]["task"] + str(ms), Counter())
            for a, hit in out[k][ms]["flags"].items():
                g[a] += hit * out[k[:-1] + "B"][ms]["flags"][a]
    print(summary)
    write(root / "followup_report.json", dict(summary=summary, rows=out))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
