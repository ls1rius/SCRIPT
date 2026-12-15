"""Posthoc evaluation of label timing on the eight preserved transition pairs."""

import sys, itertools, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_edge import source, metadata, read, reader, write, Edge, Ledger
from script.audit_twin_scale import interval, exact_flip
from script.report_twin_ledger import normalized

DESIGN = "767cad779d0fe458754accb711dabf7aee0a721a54deb30dcdc3115568a30512"
OFFSETS = (-1, -0.5, -0.25, 0, 0.25, 0.5, 1)
KS = (1, 2, 4, 8)


def covers(times, windows, shift=0):
    return int(all(any(a + shift <= t <= b + shift for t in times) for a, b in windows))


def branch(arms, ev, first, last):
    t = {a: [info[1] for info, _ in v] for a, v in arms.items()}
    diff = []
    codes = []
    for (p, x), (d, y) in zip(arms["P"], arms["D"], strict=True):
        assert p[0] + 1 == d[0] and p[2:] == d[2:] and p[1] < d[1]
        lum = lambda b: np.frombuffer(b, np.uint8, count=196 * 336).astype(np.int16)
        diff.append(float(np.abs(lum(x) - lum(y)).mean()))
        codes.append(p[2])
    order = np.argsort(-np.array(diff), kind="stable").tolist()
    spans = list(zip(t["P"], t["D"]))

    def cuts(ids):
        return dict(
            ends=sum(any(spans[i][0] <= b < spans[i][1] for i in ids) for a, b in ev),
            starts=sum(any(spans[i][0] < a <= spans[i][1] for i in ids) for a, b in ev),
        )

    row = dict(
        shared=min(x for x, y in ev) - 1 >= first and max(y for x, y in ev) + 1 <= last,
        intervals=len(ev),
        lum=diff,
        codes=codes,
        cuts=dict(
            any=cuts(range(8)),
            luma=cuts(order[:1]),
            hamming=cuts([int(np.argmax(codes))]),
        ),
        shifts={a: [covers(seq, ev, off) for off in OFFSETS] for a, seq in t.items()},
    )
    row["prefix"] = {}
    for k in KS:
        selected = covers([t["P"][i] for i in order[:k]], ev)
        hits = sum(covers(seq, ev) for seq in itertools.combinations(t["P"], k))
        row["prefix"][k] = [selected, hits]
    return row


def run(root):
    assert reader.sha(root / "boundary_design.txt") == DESIGN
    src = source(root)
    records = read(root / "records.json")
    assert (
        reader.sha(root / "records.json") == read(root / "7b/protocol.json")["records"]
    )
    ref = {r["uid"]: r for r in read(root / "audit.json")["rows"]}
    rows = []
    for uid, q in metadata(src).items():
        if not q["evidence_intervals"]:
            continue
        for j, b in enumerate("AB"):
            k = uid + "_" + b
            arms = {}
            for a in "PDF":
                f = root / "states" / (k + "_" + a + ".bin")
                assert reader.sha(f) == records[k]["arms"][a]["sha"]
                arms[a] = Edge.restore(f.read_bytes()).read()
            state = Ledger((src / "gpu/shards/s0" / (k + ".bin")).read_bytes())
            r = branch(
                arms,
                q["evidence_intervals"][b],
                state.at(0)[1],
                state.at(state.n - 1)[1],
            )
            assert all(
                r["shifts"][a][3] == ref[uid]["branches"][j][a]["all"] for a in arms
            )
            rows.append(dict(r, uid=k, stem=normalized(q), task=q["task"]))
    stats = {}
    for task in ("HSR", "EOR"):
        s = [r for r in rows if r["task"] == task]
        stems = [r["stem"] for r in s]
        shifts = {
            scope: {
                a: np.sum([r["shifts"][a] for r in sub], axis=0).tolist() for a in "PDF"
            }
            for scope, sub in [("all", s), ("common", [r for r in s if r["shared"]])]
        }
        cuts = {
            a: {b: sum(r["cuts"][a][b] for r in s) for b in ("ends", "starts")}
            for a in ("any", "luma", "hamming")
        }
        prefix = {}
        for k in KS:
            x, y = np.array([r["prefix"][k] for r in s]).T
            den = math.comb(8, k)
            d = x * den - y
            _, ids = np.unique(stems, return_inverse=True)
            p = exact_flip(np.bincount(ids, weights=d).astype(int).tolist())
            prefix[k] = dict(
                top=int(x.sum()),
                average=float(y.sum() / den),
                p=p,
                **interval(stems, d / den)
            )
        stats[task] = dict(
            n=len(s),
            common=sum(r["shared"] for r in s),
            intervals=sum(r["intervals"] for r in s),
            shifts=shifts,
            cuts=cuts,
            prefix=prefix,
        )
        print(
            task,
            stats[task]["common"],
            shifts,
            cuts,
            [(k, v["top"], v["average"], v["p"]) for k, v in prefix.items()],
        )
    write(
        root / "boundary.json",
        dict(at=reader.now(), design=DESIGN, offsets=OFFSETS, stats=stats, rows=rows),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
