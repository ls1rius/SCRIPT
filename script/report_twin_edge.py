"""Independent vectorized edge replay and paired reader outcomes."""

from pathlib import Path
import hashlib, sys
import numpy as np
import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import (
    source,
    metadata,
    read,
    reader,
    write,
    Ledger,
    ARMS,
    Edge,
    SIZE,
    DESIGN,
)
from script_core.twin_edge import start
from script.report_twin_ledger import paired, metrics, normalized


def validate(root, k, q, rec, c, ledger):
    n = ledger.n
    assert n == c["n"] == rec["n"]
    assert (
        c["options"] == q["options"]
        and c["question"] == q["question"]
        and c["untimed"] == list(ARMS)
    )
    code = np.frombuffer(b"".join(ledger.at(i)[4] for i in range(n)), np.uint8).reshape(
        n, 96
    )
    bits = np.unpackbits(code, axis=1)
    jump = np.count_nonzero(bits[:-1] != bits[1:], axis=1)
    groups = np.pad(jump, (0, (-len(jump)) % 4), constant_values=-1).reshape(-1, 4)
    loc = groups.argmax(axis=1) + np.arange(len(groups)) * 4
    rank = np.argsort(-jump[loc], kind="stable")
    winners = loc[np.sort(rank[:8])]
    accepted = sum(
        np.count_nonzero(jump[loc[:i]] >= jump[j]) < 8 for i, j in enumerate(loc)
    )
    frames = np.load(root / "7b/frames" / (k + ".npy"))
    assert sorted(set(sum(c["arms"].values(), []))) == list(range(len(frames)))
    evidence = q["evidence_intervals"]
    out = {}
    for a in ARMS:
        path = root / "states" / (k + "_" + a + ".bin")
        ref = rec["arms"][a]
        assert reader.sha(path) == ref["sha"]
        obj = Edge.restore(path.read_bytes())
        assert obj.header[:6] == (
            a.encode(),
            True,
            n,
            len(loc),
            accepted,
            ref["copies"],
        )
        assert not any(obj.data[start(8) :]) and len(obj.data) == SIZE
        idx = {"P": winners, "D": winners + 1, "F": winners // 4 * 4}[a]
        ts = []
        for pos, (entry, buf), i, b in zip(
            c["arms"][a], obj.read(), idx, winners, strict=True
        ):
            t = ledger.at(i)[1]
            assert (
                entry == (i, t, jump[b], b)
                and t == c["times"][pos] < q["t_query"]
                and i == c["ordinals"][pos]
            )
            assert hashlib.sha256(buf).hexdigest() == rec["fingerprints"][i]
            rgb = cv2.cvtColor(
                np.frombuffer(buf, np.uint8).reshape(294, 336), cv2.COLOR_YUV2RGB_I420
            )
            assert np.array_equal(rgb, frames[pos])
            ts.append(t)
        out[a] = dict(
            ids=idx.tolist(),
            commits=len(loc),
            accepted=int(accepted),
            copies=ref["copies"],
            cpu=ref["cpu"],
        )
        if evidence:
            hits = [any(lo <= t <= hi for t in ts) for lo, hi in evidence[k[-1]]]
            out[a].update(all=int(all(hits)), any=int(any(hits)), hits=sum(hits))
    return out


def compare(rows, field):
    vals = {a: sum(r[field][a] for r in rows) for a in ARMS}
    tests = {
        a: paired(
            [r["stem"] for r in rows], [r[field]["P"] - r[field][a] for r in rows]
        )
        for a in ("D", "F")
    }
    return dict(pairs=len(rows), totals=vals, tests=tests)


def audit(root):
    src = source(root)
    d = root / "7b"
    reader.clean.verify(d)
    assert read(d / "protocol.json")["records"] == reader.sha(root / "records.json")
    cases = read(d / "cases.json")
    records = read(root / "records.json")
    folder = src / "gpu/shards/s0"
    hashes = read(folder / "hashes.json")
    assert set(cases) == set(records) == set(hashes) and len(records) == 284
    rows = []
    cv2.setNumThreads(1)
    for uid, q in metadata(src).items():
        r = dict(uid=uid, stem=normalized(q), task=q["task"], branches=[])
        for b in "AB":
            k = uid + "_" + b
            p = folder / (k + ".bin")
            assert reader.sha(p) == hashes[k]
            r["branches"].append(
                validate(root, k, q, records[k], cases[k], Ledger(p.read_bytes()))
            )
        if q["evidence_intervals"]:
            r["coverage"] = {
                a: sum(b[a]["all"] for b in r["branches"]) / 2 for a in ARMS
            }
        rows.append(r)
    totals = {
        a: {
            f: sum(b[a][f] for r in rows for b in r["branches"])
            for f in ("commits", "accepted", "copies", "cpu")
        }
        for a in ARMS
    }
    stats = {
        t: compare([r for r in rows if r["task"] == t and "coverage" in r], "coverage")
        for t in ["HSR", "EOR"]
    }
    write(
        root / "audit.json",
        dict(
            at=reader.now(),
            design=DESIGN,
            stats=stats,
            totals=totals,
            total_cpu=sum(v["total_cpu"] for v in records.values()),
            rows=rows,
        ),
    )
    print(totals, stats)


def report(root):
    d = root / "7b"
    reader.clean.verify(d)
    assert read(d / "control/queue_status.json")["state"] == "complete"
    folder = d / "shards/s0"
    assert read(folder / "progress.json")["completed"] == 284
    meta = metadata(source(root))
    audit_data = read(root / "audit.json")
    assert audit_data["design"] == DESIGN
    rows = audit_data["rows"]
    assert len(rows) == 142 and {r["uid"] for r in rows} == set(meta)
    seconds = 0
    for r in rows:
        uid = r["uid"]
        q = meta[uid]
        scores = []
        for b in "AB":
            z = read(folder / (uid + "_" + b + ".json"))
            assert list(z) == list(ARMS) and len({x["tokens"] for x in z.values()}) == 1
            assert all(
                x["image_tokens"] == 672 and len(x["raw"]) == len(q["options"])
                for x in z.values()
            )
            seconds += sum(x["seconds"] or 0 for x in z.values())
            scores.append(z)
        y, w = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
        r["correct"] = {}
        r["individual"] = {}
        for a in ARMS:
            x, v = [s[a]["raw"] for s in scores]
            r["correct"][a] = metrics(x, v, y, w)[0]["common_rule"]
            r["individual"][a] = (
                sum(int(s[i] == max(s)) / s.count(max(s)) for s, i in [(x, y), (v, w)])
                / 2
            )
    stats = {
        t: {
            f: compare([r for r in rows if r["task"] == t], f)
            for f in ("correct", "individual")
        }
        for t in ["HSR", "EOR"]
    }
    passed = all(
        v["sign_p"] < 0.05 and v["ci95"][0] > 0
        for v in stats["HSR"]["correct"]["tests"].values()
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            at=reader.now(),
            design=DESIGN,
            passed=passed,
            stats=stats,
            seconds=seconds,
            rows=rows,
        ),
    )
    print(passed, stats)


if __name__ == "__main__":
    {"audit": audit, "report": report}[sys.argv[1]](Path(sys.argv[2]).resolve())
