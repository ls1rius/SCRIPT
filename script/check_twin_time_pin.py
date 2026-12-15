"""Seal from two available archives and evaluate an opening-frame slot."""

import sys, hashlib, re
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import sources, read, reader, write, Linked, SIZE
from script_core.twin_ledger import Ledger, HEAD as LH, LIVE, YUV
from script_core.twin_linked import INFO, start
from script.run_twin_luma_write_qa import rgb
from script_core.twin_timecue import cue
from script.report_twin_timecue import summary
from script.report_twin_ledger import normalized


def seal(d, linked, cfg, edge):
    led = ROOT / cfg["ledger"]
    assert (
        reader.sha(led / "hashes.json") == cfg["sha"]
        and reader.sha(linked / "sealed.json") == cfg["seal"]
    )
    hashes = read(led / "hashes.json")
    inputs = read(edge / "records.json")
    out = {}
    for k, v in read(linked / "sealed.json")["results"].items():
        ref = linked / "states" / k
        f = led / (k + ".bin")
        assert reader.sha(ref) == v["sha"] and reader.sha(f) == hashes[k]
        dest = d / "pins" / k
        if not dest.exists():
            obj = Linked.restore(ref.read_bytes())
            old = Ledger(f.read_bytes())
            assert old.slots()[0] == (0, 0.0) and obj.header[2] == old.n
            begin = LH.size + LIVE.size
            initial = bytes(old.data[begin : begin + YUV])
            assert hashlib.sha256(initial).hexdigest() == inputs[k]["fingerprints"][0]
            obj.store(9, 0, 0.0, 0, initial)
            obj.data[0] = ord("Z")
            dest.write_bytes(obj.data)
        assert dest.stat().st_size == SIZE
        out[k] = reader.sha(dest)
    write(d / "pins.json", out)
    return out


def fetch(f, pin):
    with f.open("rb") as fp:
        assert fp.read(1) == b"Z"
        peaks = []
        for j in (0, 2, 4):
            fp.seek(start(j))
            i, t, _, score = INFO.unpack(fp.read(INFO.size))
            peaks.append((-score, i, j))
        peaks.sort()
        if pin:
            pick = [(0, 0, 9), next(item for item in peaks if item[1])]
        else:
            pick = sorted(peaks[:2], key=lambda item: item[1])
        images = []
        for _, i, j in pick:
            fp.seek(start(j) + INFO.size)
            images.append(hashlib.sha256(rgb(fp.read(YUV)).tobytes()).hexdigest())
        return dict(ids=[i for _, i, j in pick], images=images)


def run(d):
    assert (
        reader.sha(d / "pin_design.json")
        == "0dc24935bc7f84cc7c8d886dddcf6f0d2696fac9f25d0f929238966076e22d8a"
    )
    cfg = read(d / "pin_design.json")
    l = ROOT / cfg["linked"]
    _, edge, _, meta = sources(l)
    (d / "pins").mkdir(exist_ok=True)
    hashes = seal(d, l, cfg, edge)
    cases = read(l / "7b/cases.json")
    rows = []
    for u, q in meta.items():
        row = dict(
            uid=u,
            task=q["task"],
            stem=normalized(q),
            V=bool(re.search(r"\b(start|beginning)\b", q["question"].lower())),
            B=cue(q["question"]) == "O",
            arms={},
        )
        for b in "AB":
            k = u + "_" + b
            f = d / "pins" / k
            assert reader.sha(f) == hashes[k]
            row["arms"][b] = {a: fetch(f, a == "Z") for a in "LZ"}
            c = cases[k]
            assert row["arms"][b]["L"]["ids"] == [
                c["ordinals"][i] for i in c["arms"]["PL"]
            ]
        row["same"] = {
            a: int(row["arms"]["A"][a]["images"] == row["arms"]["B"][a]["images"])
            for a in "LZ"
        }
        if q["evidence_intervals"]:
            row["hit"] = {
                a: int(
                    all(
                        all(
                            any(lo <= i / 4 <= hi for i in row["arms"][b][a]["ids"])
                            for lo, hi in q["evidence_intervals"][b]
                        )
                        for b in "AB"
                    )
                )
                for a in "LZ"
            }
            row["zero"] = int(
                all(
                    any(lo <= 0 <= hi for lo, hi in q["evidence_intervals"][b])
                    for b in "AB"
                )
            )
        rows.append(row)
    results = {}
    for task in ("HSR", "EOR"):
        for mode in "VB":
            subset = [
                dict(r, route="Z" if r[mode] else "L")
                for r in rows
                if r["task"] == task
            ]
            annotated = [r for r in subset if "hit" in r]
            hit = summary(annotated, "LZ", "hit")
            same = summary(subset, "LZ", "same")
            zero = sum(r["zero"] for r in annotated if r[mode])
            print(
                task,
                mode,
                zero,
                hit["routes"],
                hit["fixed"],
                hit["routed"],
                same["fixed"],
                same["routed"],
            )
            results[task + mode] = dict(hit=hit, same=same, zero=zero)
    write(d / "pin_report.json", dict(results=results, rows=rows))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
