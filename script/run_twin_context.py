"""Audit contrast against pairwise Hamming distances and against old G traces."""

import sys, time
from fractions import Fraction
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_twin_peak_gap import read, reader, write, Luma, normalized, test
from script.report_twin_local import flags
from script_core.twin_ledger import Ledger
from script_core.twin_context import Context, SIZE


def verify(items, log, keys, n, a):
    def dist(x, y):
        return Fraction(sum((u ^ v).bit_count() for u in x for v in y), len(x) * len(y))

    def value(i):
        if a == "E":
            return 0
        if a == "G":
            return log[i + 1][1]
        if a == "I":
            return (keys[i] ^ keys[i + 1]).bit_count()
        x = keys[max(i - 3, 0) : i + 1]
        y = keys[i + 1 : min(n, i + 5)]
        return dist(x, y) - (dist(x, x) + dist(y, y)) / 2

    expected = sorted(items[:-1], key=lambda i: (-value(i), i))[:2] + items[-1:]
    return {i: value(i) for i in expected}


def run(d):
    assert (
        reader.sha(d / "design.json")
        == "35670e2181a94b669b6f33facde0a653695039bb2a6a1020ef93b2f5b516f6ab"
    )
    cfg = read(d / "design.json")
    for f, v in cfg["hashes"].items():
        assert reader.sha(ROOT / f) == v
    led = ROOT / cfg["ledger"]
    assert reader.sha(led / "hashes.json") == cfg["ledger_sha"]
    hashes = read(led / "hashes.json")
    old = ROOT / cfg["local"] / "sealed.json"
    assert reader.sha(old) == cfg["local_sha"]
    data = read(old)["results"]
    audit = read(ROOT / cfg["source"] / "audit.json")
    cases = read(ROOT / cfg["source"] / "7b/cases.json")
    small = ROOT / cfg["luma"]
    prior = read(small / "records.json")
    counts = Counter()
    branches = {}
    (d / "states").mkdir()
    for k, v in data.items():
        p = small / "states" / (k + "_four")
        f = led / (k + ".bin")
        assert (
            reader.sha(p) == prior[k]["arms"]["four"]["sha"]
            and reader.sha(f) == hashes[k]
        )
        luma = Luma.restore(p.read_bytes())
        ledger = Ledger(f.read_bytes())
        n = v["n"]
        assert n == luma.header[5] == ledger.n
        obj = {a: Context(a) for a in "GCIE"}
        log = []
        keys = []
        seq = []
        for j in range(n):
            row = luma.at(j)
            _, t, _, _, key = ledger.at(j)
            assert row[0] == t == j / 4
            log.append(row)
            keys.append(int.from_bytes(key, "big"))
            for a, x in obj.items():
                tic = time.process_time()
                x.push(key, row[1])
                counts[a + "_cpu"] += time.process_time() - tic
                if j % 103 == 22:
                    obj[a] = Context.restore(x.data)
            if j and j % 16 == 0:
                seq.append(obj["G"].header[3])
                for a, x in obj.items():
                    assert {i: Fraction(u, w) for i, _, u, w in x.sites()} == verify(
                        seq, log, keys, j + 1, a
                    )
        if (n - 1) % 16:
            seq.append(obj["G"].header[3])
        assert seq == v["arms"]["G"]["commits"]
        counts.update(n=n, writes=len(seq))
        branches[k] = {}
        for a, x in obj.items():
            x.close()
            path = d / "states" / (k + "_" + a)
            path.write_bytes(x.data)
            z = Context.restore(path.read_bytes())
            assert {i: Fraction(u, w) for i, _, u, w in z.sites()} == verify(
                seq, log, keys, n, a
            )
            assert all(log[t + 1][1] == score for t, score, _, _ in z.sites())
            sites = [r[0] for r in z.sites()]
            if a == "G":
                assert sites == v["arms"]["G"]["top"]
            counts[a + "_changed"] += sites != v["arms"]["G"]["top"]
            entry = dict(sites=sites, sha=reader.sha(path))
            if audit[k]["intervals"]:
                for ms in (0, 125):
                    iv = [
                        (l - ms / 1000, h + ms / 1000) for l, h in audit[k]["intervals"]
                    ]
                    entry[ms] = flags(iv, [r[0] for r in log], seq, sites)
            branches[k][a] = entry
    assert len(branches) == 284 and counts["writes"] == 4018
    print(counts)
    summary = {}
    for task in ("HSR", "EOR"):
        for ms in (0, 125):
            rows = []
            for k, r in audit.items():
                if not k.endswith("_A") or not r["intervals"] or task != r["task"]:
                    continue
                row = dict(uid=k[:-2], stem=normalized(cases[k]))
                for a in obj:
                    for m in ("final", "PL"):
                        row[a + m] = int(
                            all(branches[k[:-1] + s][a][ms][m] for s in "AB")
                        )
                rows.append(row)
            totals = {
                m: sum(r[m] for r in rows) for m in rows[0] if m not in ("uid", "stem")
            }
            stat = test(
                [r["stem"] for r in rows], [r["Cfinal"] - r["Gfinal"] for r in rows]
            )
            print(task, ms, totals, stat["gain"], stat["loss"], stat["p"], stat["ci"])
            summary[task + str(ms)] = dict(rows=rows, totals=totals, stat=stat)
    write(
        d / "report.json",
        dict(counts=counts, summary=summary, branches=branches, bytes=SIZE),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
