"""Keep only live endpoint codes, then match clauses after close."""

import sys, itertools, time
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_context import (
    Context,
    SIZE,
    Luma,
    Ledger,
    read,
    reader,
    write,
    normalized,
    test,
)
from script_core.twin_context import BASE, RING
from script.report_twin_ledger import split


def replay(mode, ledger, luma):
    x = Context(mode)
    slots = bytearray(576)
    for i in range(ledger.n):
        key = ledger.at(i)[-1]
        x.push(key, luma.at(i)[1])
        if not i or (i % 16 and i < ledger.n - 1):
            continue
        if i % 16:
            # The last partial pair is still present in the ring when close clears it.
            pending = x.header[3]
            pair = b"".join(
                x.data[BASE + 96 * (j % RING) : BASE + 96 * (j % RING + 1)]
                for j in (pending, pending + 1)
            )
            x.close()
        else:
            pending = x.header[3]
            pair = b"".join(
                x.data[BASE + 96 * (j % RING) : BASE + 96 * (j % RING + 1)]
                for j in (pending, pending + 1)
            )
        pos = next(j for j in range(min(3, (i + 15) // 16)) if x.entry(j)[0] == pending)
        slots[pos * 192 : (pos + 1) * 192] = pair
        if i == ledger.n - 1 and not i % 16:
            x.close()
    return x, slots


def query(x, slots, clauses, text):
    count = min(3, x.header[2] // 16 + int(x.header[2] % 16 > 1))
    codes = {}
    for j in range(count):
        i = x.entry(j)[0]
        for off in range(2):
            p = 192 * j + 96 * off
            buf = bytes(slots[p : p + 96])
            assert codes.setdefault(i + off, buf) == buf
    ids = sorted(codes)
    first = [e[0] for e in x.sites()]
    mat = (
        np.unpackbits(np.frombuffer(b"".join(codes[i] for i in ids), np.uint8))
        .reshape(-1, 768)
        .astype(float)
        * 2
        - 1
    )
    terms = np.stack([text[t] for t in clauses]).astype(float)
    sim = mat @ terms.T / np.linalg.norm(terms, axis=1) / np.sqrt(768)
    pairs = []
    for i, j in itertools.combinations(range(len(ids)), 2):
        score = sim[i, :, None] + sim[j, None, :]
        if len(clauses) > 1:
            np.fill_diagonal(score, -np.inf)
        u, v = map(int, np.unravel_index(score.argmax(), score.shape))
        pairs.append(
            dict(
                ids=[ids[i], ids[j]],
                match=float(score[u, v]),
                terms=[u, v],
                free=float(sim[i].max() + sim[j].max()),
            )
        )
    sources = [r for r in pairs if set(r["ids"]) <= set(first)]
    picked = dict(
        PL=sorted(first[:2]),
        M=max(pairs, key=lambda r: r["match"])["ids"],
        I=max(pairs, key=lambda r: r["free"])["ids"],
        S=max(sources, key=lambda r: r["match"])["ids"],
    )
    return dict(
        ids=ids, clauses=clauses, scores=sim.tolist(), pairs=pairs, picked=picked
    )


def run(d):
    assert (
        reader.sha(d / "read_design.json")
        == "adfd7ecdcfc69cf5d08f468cc43ccd7fb27907fcb8cecad4c3659a4de4b6e3bd"
    )
    spec = read(d / "read_design.json")
    assert reader.sha(d / "report.json") == spec["sha"]
    cfg = read(d / "design.json")
    root = ROOT / cfg["source"]
    cases = read(root / "7b/cases.json")
    audit = read(root / "audit.json")
    led = ROOT / cfg["ledger"]
    f = led.parents[2] / "text.npz"
    assert reader.sha(f) == spec["text_sha"]
    with np.load(f) as z:
        text = dict(zip(z["phrases"].tolist(), z["features"]))
    small = ROOT / cfg["luma"]
    report = read(d / "report.json")
    rows = {}
    cpu = Counter()
    for k, arms in report["branches"].items():
        ledger = Ledger((led / (k + ".bin")).read_bytes())
        luma = Luma.restore((small / "states" / (k + "_four")).read_bytes())
        rows[k] = {}
        for a, v in arms.items():
            x, slots = replay(a, ledger, luma)
            assert x.data == (d / "states" / (k + "_" + a)).read_bytes()
            q = dict(task=audit[k]["task"], options=cases[k]["options"])
            terms = sorted(set(sum(split(q), [])))
            start = time.process_time()
            r = query(x, slots, terms, text)
            cpu[a] += time.process_time() - start
            rows[k][a] = r
            for j in range(len(x.sites())):
                p = x.entry(j)[0]
                assert (
                    slots[j * 192 : (j + 1) * 192]
                    == ledger.at(p)[-1] + ledger.at(p + 1)[-1]
                )
    write(d / "read_choices.json", rows)
    results = {}
    for task in ("HSR", "EOR"):
        answers = []
        for k, v in audit.items():
            if not k.endswith("_A") or not v["intervals"] or v["task"] != task:
                continue
            row = dict(uid=k[:-2], stem=normalized(cases[k]))
            for a in rows[k]:
                for m in ("PL", "M", "I", "S"):
                    row[a + m] = int(
                        all(
                            all(
                                any(
                                    lo <= i / 4 <= hi
                                    for i in rows[k[:-1] + b][a]["picked"][m]
                                )
                                for lo, hi in audit[k[:-1] + b]["intervals"]
                            )
                            for b in "AB"
                        )
                    )
            answers.append(row)
        totals = {
            m: sum(r[m] for r in answers)
            for m in answers[0]
            if m not in ("uid", "stem")
        }
        for a in rows[k]:
            assert totals[a + "PL"] == report["summary"][task + "0"]["totals"][a + "PL"]
        stat = test([r["stem"] for r in answers], [r["CM"] - r["CPL"] for r in answers])
        print(task, totals, stat)
        results[task] = dict(totals=totals, rows=answers, stat=stat)
    print(cpu)
    write(
        d / "read_report.json", dict(summary=results, cpu=cpu, bytes=SIZE + 576 + 192)
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
