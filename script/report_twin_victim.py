"""Recompute admission times and exact final image IDs independently."""

from pathlib import Path
import sys, hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_victim import (
    sources,
    read,
    reader,
    write,
    metadata,
    Ledger,
    ARMS,
    Matched,
    DESIGN,
)
from script.report_twin_ledger import normalized, paired, metrics


def simulate(ledger):
    keys = np.unpackbits(
        np.frombuffer(
            b"".join(ledger.at(i)[4] for i in range(ledger.n)), np.uint8
        ).reshape(-1, 96),
        axis=1,
    )
    delta = (keys[1:] != keys[:-1]).sum(axis=1)
    keep = {a: [] for a in ARMS}
    accepted = copies = 0
    for g, start in enumerate(range(0, len(delta), 4)):
        seq = delta[start : start + 4]
        copies += 1 + int(np.count_nonzero(np.diff(np.maximum.accumulate(seq)) > 0))
        x = start + int(seq.argmax())
        if g >= 8:
            p = keep["P"]
            weak = min(p, key=lambda i: (delta[i], -i))
            if delta[x] <= delta[weak]:
                continue
            p.remove(weak)
            sites = np.array([0] + keep["T"] + [x])
            gaps = np.diff(sites)
            costs = gaps[:-1] * gaps[1:]
            keep["T"].pop(7 - int(np.argmin(costs[::-1])))
            keep["R"].pop(hashlib.sha256(f"victim-v1/{g}".encode()).digest()[-1] % 8)
        for ids in keep.values():
            ids.append(x)
        accepted += 1
    return keep, accepted, copies


def compare(rows, field):
    return dict(
        n=len(rows),
        totals={a: sum(r[field][a] for r in rows) for a in ARMS},
        tests={
            a: paired(
                [r["stem"] for r in rows], [r[field]["P"] - r[field][a] for r in rows]
            )
            for a in "TR"
        },
    )


def audit(root):
    edge, src = sources(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert reader.sha(root / "records.json") == read(d / "protocol.json")["records"]
    records = read(root / "records.json")
    cases = read(d / "cases.json")
    rows = []
    overlap = {a: 0 for a in "TR"}
    for uid, q in metadata(src).items():
        r = dict(uid=uid, stem=normalized(q), task=q["task"])
        if q["evidence_intervals"]:
            r["coverage"] = dict.fromkeys(ARMS, 0)
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            rec = records[k]
            ledger = Ledger((src / "gpu/shards/s0" / (k + ".bin")).read_bytes())
            picks, w, copies = simulate(ledger)
            assert (w, copies) == (rec["accepted"], rec["copies"])
            prior = read(edge / "7b/shards/s0" / (k + ".json"))["P"]
            assert c["archived"]["P"] == prior
            for a in ARMS:
                p = root / "states" / (k + "_" + a + ".bin")
                assert reader.sha(p) == rec["hashes"][a]
                data = Matched.restore(p.read_bytes())
                assert data.header[4:6] == (w, copies)
                ids = [c["ordinals"][i] for i in c["arms"][a]]
                assert ids == picks[a] == [m[0] for m, _ in data.read()]
                if a != "P":
                    overlap[a] += len(set(ids) & set(picks["P"]))
                if "coverage" in r:
                    ts = [ledger.at(i)[1] for i in ids]
                    r["coverage"][a] += (
                        int(
                            all(
                                any(lo <= t <= hi for t in ts)
                                for lo, hi in q["evidence_intervals"][b]
                            )
                        )
                        / 2
                    )
        rows.append(r)
    stats = {
        t: compare([r for r in rows if r["task"] == t and "coverage" in r], "coverage")
        for t in ("HSR", "EOR")
    }
    totals = {
        k: sum(r[k] for r in records.values())
        for k in ("n", "commits", "accepted", "copies", "cpu")
    }
    write(
        root / "audit.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            rows=rows,
            totals=totals,
            stats=stats,
            overlap=overlap,
        ),
    )
    print(totals, overlap, {t: v["totals"] for t, v in stats.items()})


def report(root):
    edge, src = sources(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    f = d / "shards/s0"
    assert read(f / "progress.json")["completed"] == 284
    cases = read(d / "cases.json")
    rows = read(root / "audit.json")["rows"]
    meta = metadata(src)
    assert len(rows) == len(meta) == 142
    seconds = 0.0
    for r in rows:
        uid = r["uid"]
        q = meta[uid]
        pred = []
        for b in "AB":
            k = uid + "_" + b
            s = read(f / (k + ".json"))
            assert list(s) == list(ARMS) and len({v["tokens"] for v in s.values()}) == 1
            assert all(
                v["image_tokens"] == 672 and len(v["raw"]) == len(q["options"])
                for v in s.values()
            )
            for a, v in cases[k]["archived"].items():
                assert s[a]["raw"] == v["raw"]
            seconds += sum(v["seconds"] or 0 for v in s.values())
            pred.append(s)
        y, w = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        r.update(correct={}, individual={})
        for a in ARMS:
            x, z = [s[a]["raw"] for s in pred]
            r["correct"][a] = metrics(x, z, y, w)[0]["common_rule"]
            r["individual"][a] = (
                sum(int(i[g] == max(i)) / i.count(max(i)) for i, g in [(x, y), (z, w)])
                / 2
            )
    stats = {
        t: {
            field: compare([r for r in rows if r["task"] == t], field)
            for field in ("correct", "individual")
        }
        for t in ("HSR", "EOR")
    }
    passed = all(
        x["ci95"][0] > 0 and x["sign_p"] < 0.05
        for x in stats["HSR"]["correct"]["tests"].values()
    )
    write(
        root / "report.json",
        dict(
            at=reader.now(),
            complete=True,
            design=DESIGN,
            passed=passed,
            stats=stats,
            rows=rows,
            seconds=seconds,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    {"audit": audit, "report": report}[sys.argv[1]](Path(sys.argv[2]).resolve())
