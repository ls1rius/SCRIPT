"""Exploratory timing cues, archive-only scores and matched permutation controls."""

from pathlib import Path
import sys, time
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_luma_write_qa import (
    sources,
    path_for,
    read,
    reader,
    write,
    normalized,
    credit,
    contrast,
    HEAD,
    INFO,
    start,
)
from script.report_lv_change_pairs import test
from script_core.twin_timecue import cue, plans


def summary(rows, cols, key):
    m = np.array([[r[key][a] for a in cols] for r in rows])
    idx = np.array(
        [
            cols.index(r["route"] if key != "qa" else "U" if r["route"] == "O" else "L")
            for r in rows
        ]
    )
    x = np.arange(len(rows))
    routed = m[x, idx]
    order = np.random.default_rng(1214).permuted(np.tile(idx, (20000, 1)), axis=1)
    sims = m[x, order].sum(1)
    ref = float(m[:, idx].sum() / len(rows))
    fixed = dict(zip(cols, m.sum(0).tolist()))
    stat = (
        None
        if key == "qa"
        else test([r["stem"] for r in rows], routed - m[:, cols.index("L")])
    )
    return dict(
        n=len(rows),
        routes=Counter(r["route"] for r in rows),
        fixed=fixed,
        routed=float(routed.sum()),
        expected=ref,
        p=float((1 + (sims >= routed.sum() - 1e-9).sum()) / 20001),
        test=stat,
    )


def run(d):
    assert (
        reader.sha(d / "design.json")
        == "f3bb0c5f83b6dc857e28baebbedba7898de59ab92ba3153132e70d7e4cd8607d"
    )
    cfg = read(d / "design.json")
    src = ROOT / cfg["source"]
    cpu = 0
    for f, k in (
        ("7b/frozen_hashes.json", "manifest"),
        ("report.json", "report"),
        ("records.json", "records"),
    ):
        assert reader.sha(src / f) == cfg[k]
    reader.clean.verify(src / "7b")
    _, lu, meta, data = sources(src)
    cases = read(src / "7b/cases.json")
    outputs = {}
    for k, c in cases.items():
        path = path_for(src, lu, k, "P", data)
        with path.open("rb") as f:
            magic, closed, n, g, *_ = HEAD.unpack(f.read(HEAD.size))
            assert closed and magic == b"D" and g >= 8
            headers = []
            for j in range(8):
                f.seek(start(j))
                headers.append(INFO.unpack(f.read(INFO.size)))
        tick = time.process_time()
        route = cue(c["question"])
        pos = plans(headers)
        cpu += time.process_time() - tick
        picks = {a: [headers[j][0] for j in seq] for a, seq in pos.items()}
        times = {a: [headers[j][1] for j in seq] for a, seq in pos.items()}
        for a in "LU":
            assert picks[a] == [c["ordinals"][j] for j in c["arms"]["P" + a]]
        outputs[k] = dict(route=route, picks=picks, times=times)
    write(d / "choices.json", outputs)
    rows = []
    qa = {}
    for u, q in meta.items():
        route = outputs[u + "_A"]["route"]
        assert route == outputs[u + "_B"]["route"]
        row = dict(uid=u, stem=normalized(q), task=q["task"], route=route)
        a, b = [
            read(src / "7b/shards/s0" / (u + "_" + side + ".json")) for side in "AB"
        ]
        qa[u] = {
            m: credit(a["P" + m]["raw"], ord(q["answer_a"]) - 65)
            * credit(b["P" + m]["raw"], ord(q["answer_b"]) - 65)
            for m in "LU"
        }
        row["qa"] = {m: float(v.mean()) for m, v in qa[u].items()}
        if q["evidence_intervals"]:
            for ms in (0, 125):
                row[str(ms)] = {
                    m: int(
                        all(
                            all(
                                any(
                                    lo - ms / 1000 <= t <= hi + ms / 1000
                                    for t in outputs[u + "_" + s]["times"][m]
                                )
                                for lo, hi in q["evidence_intervals"][s]
                            )
                            for s in "AB"
                        )
                    )
                    for m in "OTELU"
                }
        rows.append(row)
    stats = {}
    for task in ("HSR", "EOR"):
        g = [r for r in rows if r["task"] == task]
        h = [r for r in g if "0" in r]
        z = {ms: summary(h, "OTELU", ms) for ms in ("0", "125")}
        z["qa"] = summary(g, "LU", "qa")
        m = np.stack(
            [
                qa[r["uid"]]["U" if r["route"] == "O" else "L"] - qa[r["uid"]]["L"]
                for r in g
            ]
        )
        z["qa"]["test"] = contrast([r["stem"] for r in g], m)
        for a in "LU":
            assert (
                z["qa"]["fixed"][a]
                == read(src / "report.json")["stats"][task]["totals"]["P" + a]
            )
        for key, v in z.items():
            print(
                task,
                key,
                v["routes"],
                v["fixed"],
                v["routed"],
                v["expected"],
                v["p"],
                v["test"].get("p", v["test"].get("sign_p")),
            )
        stats[task] = z
    write(d / "report.json", dict(stats=stats, rows=rows, cpu=cpu))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
