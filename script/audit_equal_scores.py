"""Sensitivity to hard ties, log probability and storage-versus-display changes."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_order_scores import evidence
from script.report_equal_bytes import collect, read, reader, write
from script_core.order_cross import video_interval


def analyze(root):
    report = read(root / "report.json")
    rows, _ = collect(root)
    assert report["complete"] and report["rows"] == rows
    index = {r["uid"]: r for r in rows}
    for part in sorted(root.glob("part-*")):
        archive = read(part / "archived.json")
        for uid, y in read(part / "evaluation.json").items():
            r = index[uid]
            result = read(part / "shards/s0" / (uid + ".json"))
            result.update(archive[uid])
            assert r["key"] == y["video"] and "scores" not in r
            r["scores"] = {
                k: evidence(v["raw"], y["answer"]) for k, v in result.items()
            }
            r["types"] = y["types"]
            for k, s in r["scores"].items():
                assert r["pred"][k] == s["pred"] and r["ok"][k] == s["accuracy"]
    keys = [r["key"] for r in rows]
    vals = {
        arm: {
            field: np.array([r["scores"][arm][field] for r in rows])
            for field in ("accuracy", "credit", "logp", "brier", "confidence", "gap")
        }
        for arm in rows[0]["scores"]
    }
    summary = {
        a: {
            "ties": int((s["gap"] == 0).sum()),
            **{f: float(x.mean()) for f, x in s.items()},
        }
        for a, s in vals.items()
    }
    effects = {}
    for name, pair in report["comparisons"].items():
        a, b = pair["terms"].keys()
        assert pair["terms"] == {a: 1, b: -1}
        stats = {}
        for f, x in vals[a].items():
            obj = video_interval(keys, x - vals[b][f])
            del obj["per_video_sum"]
            stats[f] = obj
        assert abs(stats["accuracy"]["mean"] * 100 - pair["pp"]) < 1e-8
        effects[name] = stats

    def bygroup(group):
        return {
            "n": len(group),
            "correct": {a: sum(r["ok"][a] for r in group) for a in vals},
        }

    groups = {
        t: bygroup([r for r in rows if t in r["types"]])
        for t in sorted({v for r in rows for v in r["types"]})
    }
    switches = {
        a + "_" + b: bygroup(
            [
                r
                for r in rows
                if r["hit"]
                and r["hit"]["compact"] == bool(int(a))
                and r["hit"]["k192"] == bool(int(b))
            ]
        )
        for a in "01"
        for b in "01"
    }
    assert sum(v["n"] for v in switches.values()) == 900
    return {
        "at": reader.now(),
        "summary": summary,
        "effects": effects,
        "types": groups,
        "compact_full_hits": switches,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out
    x = analyze(out)
    write(out / "sensitivity.json", x)
    print(x["summary"])
    for c, v in x["effects"].items():
        print(c, v["credit"], v["logp"])
    print(x["types"], x["compact_full_hits"])
