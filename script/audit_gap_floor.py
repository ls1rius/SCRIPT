"""Freeze coverage-constrained reads without labels, then evaluate their localization."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_cell_transfer import (
    banks,
    collect,
    indices,
    read,
    reader,
    spread,
    write,
)
from script.report_reference_mask import contrast
from script_core.cell_geometry import coverage, own_other
from script_core.gap_floor import certified, controls, gap_sums, select
from script_core.order_cross import video_interval

DESIGN = "8e7b46644dade917ed7f8a046a55e5cb9470fd8a7f2ec7a6d4d2c5fce6b983b8"
ARMS = ("k64", "floor", "equal", "winner", "k192")


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    geometry = ROOT / read(root / "design.json")["source"]
    audit = ROOT / read(geometry / "design.json")["source"]
    return geometry, audit, read(audit / "design.json")


def streams(spec, tag):
    if tag == "lv":
        data, src = collect(ROOT / spec["source"])
        for k, qs in data.items():
            d = src[k]
            m = read(d / "sources.json")[k]
            grid = m["grids"]
            cap = 1000 * read(d / "states" / k / "metadata.json")["samples"]
            z = read(
                Path(read(d / "protocol.json")["source"])
                / "qa"
                / d.name
                / "shards/s0"
                / (k + ".retrieval.json")
            )
            ticks, coarse = [
                np.rint(np.array(grid[a]) * 1000).astype(np.int64)
                for a in ("k192", "k64")
            ]
            assert z["uids"] == list(qs)
            yield k, z["uids"], ticks, coarse, cap, np.array(z["scores"]), qs
    else:
        fine = np.array(spread(532, 184) + list(range(532, 540)))
        base = np.array(spread(532, 56) + list(range(532, 540)))
        for k, ids, _, ts, scores in banks(ROOT / spec["nlq"], False):
            assert np.array_equal(ts, fine / 3)
            if len(ids) > 1:
                yield k, ids, fine, base, 540, scores, None


def choose(root):
    _, _, spec = inputs(root)
    dest = root / "choices.json"
    if dest.exists():
        raise FileExistsError(dest)
    result = {}
    for tag in ("lv", "nlq"):
        clips = {}
        for key, ids, t, base, cap, scores, archived in streams(spec, tag):
            cases = {}
            for u, z in zip(ids, scores, strict=True):
                start = time.process_time_ns()
                selected = indices(t, base, z)
                initial = selected["k64"]
                mid = time.process_time_ns()
                new, steps = select(t, cap, z, initial)
                end = time.process_time_ns()
                changed = len(set(new) - set(initial))
                selected.update(floor=new, equal=controls(z, initial, changed))
                if archived is not None:
                    assert all(
                        (t[selected[a]] / 1000).tolist() == archived[u]["selections"][a]
                        for a in ("k64", "winner", "k192", "proxy")
                    )
                flags = {}
                totals = {}
                for a in ARMS:
                    ix = selected[a]
                    assert len(ix) == 16
                    cert = certified(t[ix], t[initial], cap)
                    assert cert == bool(
                        (gap_sums(t[ix], cap) <= gap_sums(t[initial], cap)).all()
                    )
                    flags[a] = cert
                    totals[a] = float(z[ix].sum())
                assert flags["floor"] and totals["floor"] >= totals["k64"] - 1e-10
                assert (
                    totals["floor"] <= totals["equal"] + 1e-10 <= totals["k192"] + 2e-10
                )
                cases[u] = {
                    "pos": {a: selected[a].tolist() for a in ARMS},
                    "steps": steps,
                    "changed": changed,
                    "flags": flags,
                    "score": totals,
                    "cpu_ms": (end - mid) / 1e6,
                    "init_ms": (mid - start) / 1e6,
                }
            clips[key] = {"ticks": t.tolist(), "span": int(cap), "queries": cases}
        result[tag] = clips
        print(
            tag, len(clips), sum(len(c["queries"]) for c in clips.values()), flush=True
        )
    write(dest, dict(result, at=reader.now(), design=DESIGN))
    write(root / "selection.json", {"at": reader.now(), "hash": reader.sha(dest)})


def summary(rows):
    scores = {a: sum(r["ok"][a] for r in rows) for a in ARMS}
    others = {a: sum(r["other"][a] for r in rows) for a in ARMS}
    chance = {a: np.mean([r["coverage"][a] for r in rows]) for a in ARMS}
    tests = {}
    keys = [r["key"] for r in rows]
    for a in ARMS:
        if a == "floor":
            continue
        main = contrast(rows, {"floor": 1, a: -1})
        for k in ("other", "coverage", "paired"):
            values = [r[k]["floor"] - r[k][a] for r in rows]
            v = video_interval(keys, values)
            del v["per_video_sum"]
            main[k] = v
        tests[a] = main
    primary = tests["k64"]
    return {
        "n": len(rows),
        "totals": scores,
        "others": others,
        "coverage": chance,
        "tests": tests,
        "passed": bool(primary["ci_pp"][0] > 0 and primary["video_sign_flip_p"] < 0.05),
        "changed": float(np.mean([r["changed"] for r in rows])),
        "steps": float(np.mean([r["steps"] for r in rows])),
        "cpu_ms": np.quantile([r["cpu_ms"] for r in rows], [0.5, 0.95, 1]).tolist(),
        "violate": {a: sum(not r["flags"][a] for r in rows) for a in ARMS},
        "score_sum": {a: sum(r["score"][a] for r in rows) for a in ARMS},
    }


def report(root):
    geometry, _, spec = inputs(root)
    assert reader.sha(root / "choices.json") == read(root / "selection.json")["hash"]
    picks = read(root / "choices.json")
    assert picks["design"] == DESIGN
    old = read(geometry / "report.json")
    out = {}
    for tag in ("lv", "nlq"):
        if tag == "lv":
            labels = {
                r["uid"]: r["interval"]
                for r in read(ROOT / spec["source"] / "locations.json")["rows"]
                if r["interval"]
            }
        else:
            labels = {
                g["id"]: (g["lo"], g["hi"])
                for g in read(
                    ROOT
                    / read(ROOT / spec["nlq"] / "design.json")["input"]
                    / "matches.json"
                )["val"]
            }
        ref = {r["uid"]: r for r in old[tag]["rows"]}
        rows = []
        for key, c in picks[tag].items():
            times = np.array(c["ticks"]) / (1000 if tag == "lv" else 3)
            span = c["span"] / (1000 if tag == "lv" else 3)
            cases = c["queries"]
            t = times[np.array([[q["pos"][a] for a in ARMS] for q in cases.values()])]
            for i, (u, q) in enumerate(cases.items()):
                if u not in labels:
                    continue
                lo, hi = labels[u]
                hit = own_other(((lo <= t) & (t < hi)).any(axis=-1), i)
                chance = coverage(t[i], min(hi, span) - max(lo, 0), span)
                assert chance[1] >= chance[0] - 1e-10
                r = ref[u]
                assert r["clip"] == key
                for a, src in (("k64", 0), ("winner", 2), ("k192", 3)):
                    j = ARMS.index(a)
                    prior = np.array(r["levels"]["actual"])
                    np.testing.assert_allclose(
                        hit[:, j], prior[0, :, src], atol=1e-12, rtol=0
                    )
                    assert abs(chance[j] - prior[1, 0, src]) < 1e-11
                row = {
                    "uid": u,
                    "key": r["key"],
                    "clip": key,
                    **{
                        k: q[k]
                        for k in ("changed", "steps", "flags", "cpu_ms", "score")
                    },
                }
                for name, values in [
                    ("ok", hit[0]),
                    ("other", hit[1]),
                    ("paired", hit[0] - hit[1]),
                    ("coverage", chance),
                ]:
                    row[name] = dict(zip(ARMS, values.tolist(), strict=True))
                rows.append(row)
        assert len(rows) == len(ref) and {r["uid"] for r in rows} == set(ref)
        stats = summary(rows)
        out[tag] = {"rows": rows, "all": stats}
        print(
            tag,
            stats["totals"],
            stats["violate"],
            stats["tests"]["k64"]["ci_pp"],
            stats["passed"],
        )
    write(
        root / "report.json",
        dict(
            out,
            design=DESIGN,
            complete=True,
            at=reader.now(),
            run_qa=out["lv"]["all"]["passed"],
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["choose", "report"])
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    (choose if a.cmd == "choose" else report)(a.out.resolve())
