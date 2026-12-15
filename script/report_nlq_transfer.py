"""Verify endpoint packets and score query-specific selections against a matched rotation."""

import argparse
import math
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_replica import exact
from script.read_jitter import RecentKey8
from script.read_mixed import MODEL
from script.report_reference_mask import contrast
from script.run_deferred_transfer import predict, schedule
from script.run_nlq_transfer import DESIGN, HEADER, cohort, read, reader, tape, write
from script_core.age_route import route
from script_core.local_read import select
from script_core.mixed_read import mixed
from script_core.packet_key8 import ROOM
from script_core.reserved_index import fit


def random_hit(n):
    if not 0 <= n <= 192:
        raise ValueError("count outside cache")
    return 1 - math.comb(192 - n, 16) / math.comb(192, 16)


def rotation(uids):
    ids = sorted(uids)
    return {u: ids[(j + 1) % len(ids)] for j, u in enumerate(ids)}


def summarize(rows):
    totals = {
        f: {a: sum(r[f][a] for r in rows) for a in rows[0][f]}
        for f in ["hits", "stored", "expected", "rr"]
    }
    controls = [
        {"key": r["video"], "ok": r["hits"]} for r in rows if r["uid"] != r["donor"]
    ]
    main = contrast(controls, {"W8": 1, "rotated": -1})
    net = Counter()
    for x in controls:
        net[x["key"]] += x["ok"]["W8"] - x["ok"]["rotated"]
    assert exact(list(net.values())) == main["video_sign_flip_p"]
    allrows = [{"key": r["video"], "ok": r["hits"]} for r in rows]
    return {
        "queries": len(rows),
        "totals": totals,
        "primary": main,
        "control_total": {
            a: sum(x["ok"][a] for x in controls) for a in ["W8", "rotated"]
        },
        "secondary": {
            a: contrast(allrows, {a: 1, "W32": -1})
            for a in ["W8", "mix", "hard", "adaptive"]
        },
        "recent": sum(r["recent"] for r in rows),
        "switch": sum(r["switch"] for r in rows),
        "sampled": sum(r["sampled"] for r in rows),
    }


def report(root):
    cases, items, _, plan = cohort(root)
    labels = {q["id"]: q for q in items}
    assert reader.sha(ROOT / plan["age_model"]) == MODEL
    params = read(ROOT / plan["age_model"])
    rows = []
    counts = {}
    drops = {w: schedule(540, w) for w in (8, 32)}
    lengths = read(root / "sizes/lengths.json")
    for w in drops:
        out = root / f"gpu-{w}"
        reader.clean.verify(out)
        assert (
            reader.sha(out / "design.json") == DESIGN
            and read(out / "cases.json") == cases
        )
        assert read(out / "control/queue_status.json")["state"] == "complete"
        counts[w] = Counter()
    for k, c in cases.items():
        f = root / "sizes" / f"{k}.json"
        assert reader.sha(f) == lengths[k]
        sizes = read(f)
        packet = root / f"{k}.tape"
        assert reader.sha(packet) == sizes["source"]
        checked = {}
        snapshots = {}
        for w in drops:
            d = root / f"gpu-{w}/shards/s0"
            rec = read(d / f"{k}.json")
            path = d / k / "540.bin"
            assert rec["hashes"] == {"540.bin": reader.sha(path)}
            raw = path.read_bytes()
            bank = RecentKey8.restore(raw, w)
            assert bank.n == 540 and not bank.pending and bank.dump() == raw
            meas = rec["measurement"]
            assert meas == predict(sizes["sizes"], w, {540}, drops[w])["deferred"]
            counts[w].update(meas["totals"])
            counts[w]["peak"] = max(counts[w]["peak"], meas["peak"])
            assert bank.size <= meas["peak"] <= 2**20
            times = list(bank.entries)
            for i, v in bank.entries.items():
                assert (
                    checked.setdefault(i, v) == v
                    and HEADER.unpack_from(v)[0] == 1000 * i
                )
            assert set(rec["rows"]) == set(c["asks"])
            snapshots[w] = times, rec["rows"]
        with packet.open("rb") as stream:
            for i, v in enumerate(tape(stream)):
                if i in checked:
                    x = checked.pop(i)
                    _, n = HEADER.unpack_from(x)
                    assert fit(v, ROOM) == x[: 8 + n]
            assert i == 539 and not checked
        for u, donor in rotation(c["asks"]).items():
            g = labels[u]
            assert g["clip"] == k
            lo, hi = g["lo"], g["hi"]
            positive = {i for i in range(540) if lo <= i / 3 < hi}
            r = {
                "uid": u,
                "donor": donor,
                "clip": k,
                "video": g["video"],
                "sampled": bool(positive),
                "recent": bool(positive.intersection(range(508, 540))),
                "rr": {},
                "expected": {},
                "stored": {},
            }
            selections = {}
            for w, (times, answers) in snapshots.items():
                a = f"W{w}"
                z = answers[u]["end"]
                s = z["scores"]
                assert len(s) == 192 and all(math.isfinite(x) for x in s)
                ranks = sorted(range(192), key=lambda j: (-s[j], j))
                assert (
                    z["n"] == 540 and sorted(times[j] for j in ranks[:16]) == z["times"]
                )
                n = len(positive.intersection(times))
                r["expected"][a] = random_hit(n)
                r["stored"][a] = int(n > 0)
                r["rr"][a] = next(
                    (1 / i for i, j in enumerate(ranks, 1) if times[j] in positive), 0
                )
                selections[a] = z["times"]
                if w == 8:
                    selections["rotated"] = answers[donor]["end"]["times"]
                else:
                    switch = route(s, params) == "uniform"
                    r["switch"] = switch
                    selections["mix"] = mixed(times, s)
                    selections["hard"] = (
                        select(times, s)["uniform"] if switch else z["times"]
                    )
                    selections["adaptive"] = selections["mix"] if switch else z["times"]
            r["hits"] = {
                a: int(bool(positive.intersection(ts))) for a, ts in selections.items()
            }
            rows.append(r)
    assert len(rows) == len(labels) == 444
    result = summarize(rows)
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            **result,
            "counts": counts,
            "rows": rows,
        },
    )
    print(result, flush=True)


def watch(root):
    while True:
        lines = ["# Ego4D NLQ 区间定位", "", reader.now(), ""]
        if (root / "progress.json").exists():
            lines.append(f"已解码 {read(root / 'progress.json')['clips']}/101 段")
        lines.extend(
            [
                "",
                f"已测量 {len(list((root / 'sizes').glob('*.json'))) - int((root / 'sizes/lengths.json').exists())}/101 段",
                "",
            ]
        )
        states = []
        for w in (8, 32):
            out = root / f"gpu-{w}"
            status = out / "control/queue_status.json"
            state = read(status)["state"] if status.exists() else "准备中"
            states.append(state)
            progress = out / "shards/s0/progress.json"
            n = read(progress).get("completed", 0) if progress.exists() else 0
            lines.extend([f"W{w}　{state}　{n}/101 段", ""])
        if states == ["complete"] * 2 and (root / "sizes/lengths.json").exists():
            report(root)
            lines.append("[核查完成](report.json)")
        tmp = root / "STATUS.tmp"
        tmp.write_text("\n".join(lines) + "\n")
        tmp.replace(root / "STATUS.md")
        if (root / "report.json").exists() or "failed" in states:
            return
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    (watch if a.watch else report)(a.out.resolve())
