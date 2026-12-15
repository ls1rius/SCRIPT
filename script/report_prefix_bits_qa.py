"""Verify packet routing and aggregate paired changes on the same 350 pairs."""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_capacity_order import interval, metrics, normalized
from script.run_prefix_bits_qa import DESIGN, MODES, REF, collect, read, reader, write


def effects(x):
    out = {tag: x[tag + "N"] - x[tag + "B"] for tag in "EAPFG"}
    for t, u in (
        ("P", "G"),
        ("F", "G"),
        ("G", "A"),
        ("P", "A"),
        ("F", "A"),
        ("P", "E"),
        ("F", "E"),
        ("P", "F"),
        ("E", "A"),
    ):
        out[t + u + "_order"] = out[t] - out[u]
        for mark in "NB":
            out[t + u + "_" + mark] = x[t + mark] - x[u + mark]
    return out


def summarize(rows, full=True):
    arms = list(rows[0]["rules"])
    stems = [r["stem"] for r in rows]
    if full:
        assert len(rows) == 350 and len(set(stems)) == 329
    totals = {
        a: {k: sum(r[a][k] for r in rows) for k in ("first", "common_rule", "tie")}
        for a in arms
    }
    tests = {}
    for field in ("common_rule", "first", "signed"):
        vals = {a: np.array([r[a][field] for r in rows], float) for a in arms}
        for tag, v in effects(vals).items():
            tests.setdefault(tag, {})[field] = interval(stems, v)
    for tag, v in effects(
        {a: np.stack([r["rules"][a] for r in rows]).sum(0) for a in arms}
    ).items():
        assert np.isclose(v.mean(), tests[tag]["common_rule"]["mean"] * len(rows))
        tests[tag]["range"] = [int(v.min()), int(v.max())]
    return {
        "totals": totals,
        "tests": tests,
        "pairs": len(rows),
        "stems": len(set(stems)),
    }


def aggregate(root, data, mode, design):
    prior, tasks, assign, groups, meta, sha = data
    d = root / mode
    reader.clean.verify(d)
    cfg = read(d / "protocol.json")
    assert (
        reader.sha(d / "design.json") == design
        and cfg["trace"] == sha
        and cfg["parent"] == reader.sha(prior / f"{mode}_report.json")
    )
    assert assign == read(d / "assignments.json") and tasks == read(d / "cases.json")
    assert read(d / "control/queue_status.json")["state"] == "complete"
    f = d / "shards/s0"
    assert len(tasks) == cfg["questions"] == read(f / "progress.json")["completed"]
    got = {u: read(f / (u + ".json")) for u in tasks}
    anchor = next(iter(tasks))
    for a in "NB":
        assert got[anchor][a]["raw"] == tasks[anchor]["archived"][a]["raw"]
    old = read(prior / f"{mode}_report.json")
    prev = {r["uid"]: r for r in old["rows"]}
    rows = []
    changes = {k: {a: [0, 0, 0] for a in "NB"} for k in MODES}
    for g, pairs in groups.items():
        for pair in pairs:
            q = meta[pair]
            y, z = ["ABCDEF".index(q["answer_" + b]) for b in "ab"]
            row = {"uid": pair, "group": g, "stem": normalized(q), "rules": {}}
            arms = []
            for b in "AB":
                u = pair + "_" + b
                v = read(prior / mode / "shards/s0" / (u + ".json"))
                for k in MODES:
                    loc = assign[u][k]
                    for a in "NB":
                        ref = v[REF[k] + a]
                        r = got[loc][a] if loc else ref
                        assert (
                            r["tokens"] == ref["tokens"]
                            and r["image_tokens"] == 672
                            and len(r["raw"]) == len(q["options"])
                        )
                        v[k + a] = r
                        diff = changes[k][a]
                        diff[0] += int(bool(loc))
                        diff[1] += int(r["raw"] != ref["raw"])
                        diff[2] += int(np.argmax(r["raw"]) != np.argmax(ref["raw"]))
                arms.append(v)
            for a in arms[0]:
                row[a], row["rules"][a] = metrics(*(v[a]["raw"] for v in arms), y, z)
                if a[0] in "EA":
                    assert prev[pair][a] == row[a]
            rows.append(row)
    stats = summarize(rows)
    assert stats["tests"]["EA_order"] == old["all"]["tests"]["interaction"]
    trace = read(ROOT / read(root / "design.json")["source"] / "report.json")
    safe = [r for r in rows if trace["pairs"][r["uid"]]["pool"]["introduced"] == 0]
    sens = summarize(safe, False) if 0 < len(safe) < len(rows) else None
    for r in rows:
        del r["rules"]
    return {
        "at": reader.now(),
        "complete": True,
        "design": design,
        "all": stats,
        "introduced_pairs": len(rows) - len(safe),
        "excluding_introduced": sens,
        "input_score_answer_changes": changes,
        "rows": rows,
    }


def run(root):
    result = aggregate(root, collect(root), "7b", DESIGN)
    write(root / "report.json", result)
    print(result["all"]["totals"], result["input_score_answer_changes"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    root = p.parse_args().out.resolve()
    run(root)
