"""Separate phase alignment from image relevance before inspecting any model answers."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_jitter import jitter, load, reader, write
from script_core.local_read import select
from script_core.recent_key8 import RecentKey8


def presence(end, width, lag):
    n = end + lag

    def hit(steps):
        return int(any(end - width <= i < end for i in steps))

    older = RecentKey8(8).sites(n)
    recent = RecentKey8(32).sites(n)
    picks = select(recent, [0] * 192)
    return {
        "W8": hit(older),
        "W32": hit(recent),
        "uniform": hit(picks["uniform"]),
        "last": hit(picks["last"]),
    }


def audit(root):
    groups, _, gold, _ = load(root)
    questions = [u for g in groups.values() for c in g.values() for u in c["asks"]]
    rows = {}
    for uid in questions:
        lo, hi = map(int, gold[uid]["bounds"])
        r = jitter(uid)
        rows[uid] = {
            "offset": r,
            "width": hi - lo,
            "ages": [presence(hi, hi - lo, d) for d in range(32)],
            "middle": presence(hi, hi - lo, r + 32),
            "remote": presence(hi, hi - lo, r + 568),
        }

    def totals_for(records):
        return {
            key: sum(r[key] for r in records)
            for key in ("W8", "W32", "uniform", "last")
        }

    by_age = [totals_for([r["ages"][i] for r in rows.values()]) for i in range(32)]

    def summarize(subset):
        chosen = [r["ages"][r["offset"]] for r in subset]
        return {
            "questions": len(subset),
            "fixed30": totals_for([r["ages"][30] for r in subset]),
            "random": totals_for(chosen),
            "phase_mean": {
                name: sum(q[name] for r in subset for q in r["ages"]) / 32
                for name in ("W8", "W32", "uniform", "last")
            },
        }

    totals = summarize(list(rows.values()))
    single = summarize([r for r in rows.values() if r["width"] == 1])
    assert len(questions) == 281 and all(v["W32"] == 281 for v in by_age)
    assert all(v["W8"] == 281 for v in by_age[:8])
    assert (
        by_age[30]["uniform"] == 281 - single["questions"]
        and single["phase_mean"]["uniform"] == single["questions"] / 2
    )
    assert all(
        r["middle"]["uniform"] == r["remote"]["uniform"] == 0 for r in rows.values()
    )
    print(totals, single, flush=True)
    write(
        root / "geometry.json",
        {
            "at": reader.now(),
            "by_age": by_age,
            "totals": totals,
            "single": single,
            "rows": rows,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    audit(p.parse_args().out.resolve())
