"""Cross-tabulate real-window hits and QA flips, by phase and source."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_suffix_qa import DESIGN, PHASES, read, reader, summarize, write


def check(root):
    assert reader.sha(root / "design.json") == DESIGN
    qa = read(root / "report.json")
    spec = read(root / "design.json")
    d = ROOT / spec["source"]
    assert (
        qa["complete"]
        and qa["design"] == DESIGN
        and reader.sha(d / "choices.json") == spec["sha"]
    )
    assert qa["stats"] == summarize(qa["rows"])
    details = read(root / "details.json")
    labels = {
        r["uid"]: r for r in read(ROOT / read(d / "design.json")["labels"])["rows"]
    }
    hits = {
        (r["uid"], r["phase_name"]): r
        for r in read(d / "report.json")["rows"]
        if r["w"] == 32
    }
    tables = {}
    for r in qa["rows"]:
        u = r["uid"]
        group = "jitter" if r["group"] == "jitter" else "fixed"
        lo, hi = labels[u]["interval"]
        for p in PHASES:
            h = hits[u, p]
            a = details[u]["phases"][p]
            assert r["key"] == labels[u]["key"] == h["key"] and h["stop"] == a["stop"]
            for m, seq in a["times"].items():
                assert seq == [v / 1000 for v in h["ticks"][m]]
                assert int(any(lo <= t < hi for t in seq)) == h["ok"][m]
            delta = h["ok"]["suffix"] - h["ok"]["full"]
            change = r["ok"][p + "_suffix"] - r["ok"][p + "_full"]
            mat = tables.setdefault(group + "_" + p, [[0] * 3 for _ in range(3)])
            mat[delta + 1][change + 1] += 1
    for tag, mat in tables.items():
        g, p = tag.split("_")
        result = qa["stats"][g]["tests"][p + "_full"]
        assert [sum(row[i] for row in mat) for i in range(3)] == [
            result["histogram"].get(str(i), 0) for i in (-1, 0, 1)
        ]
        print(tag, mat)
    write(
        root / "cross.json",
        {
            "at": reader.now(),
            "tables": tables,
            "axes": "rows hit difference, columns correctness difference, each ordered -1,0,+1 for suffix minus full",
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    check(p.parse_args().out)
