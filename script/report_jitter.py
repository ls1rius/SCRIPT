"""Paired jitter interactions and per-delay diagnostics, with complete revalidation."""

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.read_boundary_swap import stats
from script.read_jitter import (
    ARMS,
    CHUNKS,
    DESIGN,
    PHASES,
    load,
    read,
    reader,
    validate,
    write,
)
from script.read_prefix_delay import contrast, evidence
from script.read_recent_replica import supported
from script.run_equal_ties import tied


def effects(rows):
    contrasts = {}
    for name, a in [("reserve", "W32"), ("read", "uniform")]:
        b = "W8" if name == "reserve" else "W32"
        test = stats(
            rows, {f"R0_{a}": 1, f"R0_{b}": -1, f"R568_{a}": -1, f"R568_{b}": 1}
        )
        single = {}
        for phase, _ in PHASES:
            terms = {phase + "_" + a: 1, phase + "_" + b: -1}
            single[phase] = stats(rows, terms)
            for field in ("stored", "hits"):
                single[phase][field] = contrast(
                    [{"key": r["key"], "ok": r[field]} for r in rows], terms
                )
        contrasts[name] = {"interaction": test, "delays": single}
    offsets = {}
    for lo in range(0, 32, 8):
        subset = [r for r in rows if lo <= r["offset"] < lo + 8]
        offsets[str(lo)] = {
            "n": len(subset),
            **{
                f: {a: sum(r[f]["R0_" + a] for r in subset) for a in ARMS}
                for f in ("stored", "hits", "ok")
            },
        }
    primary = contrasts["reserve"]["interaction"]["ok"]
    return {
        "contrasts": contrasts,
        "offsets": offsets,
        "primary": primary,
        "supported": supported(primary),
        "totals": {
            f: {tag: sum(r[f][tag] for r in rows) for tag in rows[0][f]}
            for f in ("ok", "credit", "hits", "stored")
        },
    }


def run(root):
    groups, prompts, gold, _ = load(root)
    captures = read(root / "captures.json")
    assert len(captures) == 43 and len({r["key"] for r in captures}) == 43
    assert sum(r["n"] for r in captures) == 198004
    banks = {"8": Counter(), "32": Counter()}
    peaks = {"8": 0, "32": 0}
    backlog = {"8": 0, "32": 0}
    rows = []
    calls = 0
    for part in CHUNKS:
        tasks, images, verified, bank = validate(
            root, part, groups[part], prompts, gold
        )
        assert read(root / part / "verified.json") == {"rows": verified, "bank": bank}
        for w, v in bank.items():
            banks[w].update(v["totals"])
            peaks[w] = max(peaks[w], v["peak"])
            backlog[w] = max(backlog[w], v["max_read_batches"])
        f = root / part / "qa"
        reader.clean.verify(f)
        assert (
            reader.sha(f / "design.json") == DESIGN
            and read(f / "control/queue_status.json")["state"] == "complete"
        )
        assert tasks == read(f / "cases.json")
        d = f / "shards/s0"
        assert read(d / "gate.json")["delta"] <= 0.05
        count = 0
        for k, qs in tasks.items():
            assert images[k] == {
                file.name: file.read_bytes() for file in (f / "data" / k).iterdir()
            }
            for u, q in qs.items():
                r = verified[u]
                r.update(answer=gold[u]["answer"], ok={}, credit={}, prob={}, ties={})
                scores = read(d / (u + ".json"))
                assert set(scores) == set(q["selections"]) and len(scores) == 9
                seen = {}
                for tag, v in scores.items():
                    assert v["image_tokens"] == 1344 and v["times"] == r["times"][tag]
                    assert v["raw"] == seen.setdefault(tuple(v["times"]), v["raw"])
                    z = evidence(v["raw"], r["answer"])
                    r["ok"][tag] = z["accuracy"]
                    r["ties"][tag] = tied(v["raw"])
                    for field in ("prob", "credit"):
                        r[field][tag] = z[field]
                count += len(seen)
                rows.append(r)
        assert count == read(d / "progress.json")["calls"]
        calls += count
    assert (
        len(rows) == len({r["uid"] for r in rows}) == 281
        and len({r["key"] for r in rows}) == 42
    )
    assert all(b["encoded"] + b["skipped"] == 198004 for b in banks.values())
    result = effects(rows)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "calls": calls,
            "banks": banks,
            "peak": peaks,
            "max_query_batches": backlog,
            "rows": rows,
            **result,
        },
    )
    print(result["primary"], result["supported"], result["totals"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args().out.resolve())
