"""Descriptive switches only. Membership depends on storage and readout outcomes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_prefix_switches import tabulate
from script.report_jitter import PHASES, contrast, read, reader, write


def run(root):
    assert read(root / "answers_check.json")["complete"]
    data = read(root / "report.json")
    rows = data["rows"]
    results = {}
    for label, a, b in [("reserve", "W32", "W8"), ("read", "uniform", "W32")]:
        changes = {}
        mix = []
        for p, _ in PHASES:
            left, right = p + "_" + b, p + "_" + a
            hits = tabulate(rows, left, right)
            net = sum(v["net"] for v in hits.values())
            assert net == data["contrasts"][label]["delays"][p]["ok"]["net"]
            new = [r for r in rows if r["stored"][right] and not r["stored"][left]]
            changes[p] = {
                "hit_groups": hits,
                "newly_stored": {
                    "n": len(new),
                    "read": sum(r["hits"][right] for r in new),
                    "net": sum(r["ok"][right] - r["ok"][left] for r in new),
                },
            }
            mix.extend(
                {"key": r["key"], "ok": {a: r["ok"][right], b: r["ok"][left]}}
                for r in rows
            )
        results[label] = {
            "phases": changes,
            "equal_three": contrast(mix, {a: 1, b: -1}),
        }
        print(label, results[label]["equal_three"])
    write(
        root / "switches.json",
        {"at": reader.now(), "posthoc": True, "results": results},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
