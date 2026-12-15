"""Verify every assigned list and evaluate own and balanced-donor performance."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_joint_readers import scale
from script.report_codec_cross import choices, projection_boundary, validate
from script.run_index_route import (
    ARMS,
    DESIGN,
    LEASE,
    VIEWS,
    inputs,
    read,
    reader,
    write,
)


def stat(keys, y, unit=1):
    if y.shape != (len(keys), 25) or unit <= 0:
        raise ValueError("expected 24 priorities and projection")
    totals = y[:, :24].sum(0) / unit
    return {
        "mean_rule": scale(keys, y[:, :24].sum(1), 24 * unit),
        "bf16": scale(keys, y[:, 0], unit),
        "projection": scale(keys, y[:, -1], unit),
        "range": [float(totals.min()), float(totals.max())],
    }


def comparisons(keys, views, semantic):
    data = {}
    for t, orig in semantic.items():
        data[t + "_route"] = stat(keys, views["N"][t] - orig)
    for t, u in ("KH", "KS", "SH"):
        changes = {p: v[t] - v[u] for p, v in views.items()}
        own = changes["N"]
        data[t + u] = stat(keys, own)
        if "F" in views:
            donor = changes["F"] + changes["B"]
            data[t + u + "_donor"] = stat(keys, donor, 2)
            data[t + u + "_match"] = stat(keys, 2 * own - donor, 2)
    return data


def summarize(keys, clock, views, semantic):
    out = {}
    for tag, mask in (
        ("all", np.ones(len(keys), bool)),
        ("clock", clock),
        ("other", ~clock),
    ):
        k = keys[mask]
        x = {p: {t: z[mask] for t, z in v.items()} for p, v in views.items()}
        y = {t: z[mask] for t, z in semantic.items()}
        totals = {
            p: {
                t: [
                    int(z[:, 0].sum()),
                    float(z[:, :24].sum() / 24),
                    int(z[:, -1].sum()),
                ]
                for t, z in v.items()
            }
            for p, v in {**x, "semantic": y}.items()
        }
        out[tag] = {
            "questions": len(k),
            "videos": len(set(k)),
            "totals": totals,
            "tests": comparisons(k, x, y),
        }
    return out


def verify(root, mode):
    jobs, banks, plan, anchors = inputs(root, mode)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert (
        read(d / "routes.json") == plan
        and read(d / "queries.json") == jobs
        and read(d / "anchors.json") == anchors
    )
    for name, path in banks.items():
        assert (d / "banks" / name).resolve(strict=True) == path.resolve(strict=True)
    f = d / "shards/s0"
    assert read(f / "gate.json")["delta"] == 0
    for tag, v in anchors.items():
        u = v["uid"]
        got = read(f / (u + ".json"))
        validate(got, jobs[tag + "_control"][u])
        assert got["matched"]["raw"] == v["raw"]
    return plan, {u: q for g in jobs.values() for u, q in g.items()}


def checked(path, tag, times, exceptions):
    v = read(path)[tag]

    def record(_, z):
        exceptions.append(
            {
                "path": str(path),
                "arm": tag,
                "sha": reader.sha(path),
                **projection_boundary(z),
            }
        )

    validate({tag: v}, {"views": {tag: times}}, projection_audit=record)
    return v


def compute(root, mode, full, verified):
    d = root / mode
    f = d / "shards/s0"
    status = read(d / "control/queue_status.json")["state"]
    count = read(f / "progress.json")["completed"]
    assert count >= 1810
    if full:
        assert status == "complete" and count == 5070
    plan, queries = verified
    cfg = read(root / "design.json")
    eq = ROOT / cfg["eq"]
    mid = ROOT / read(eq / "design.json")["mid"]
    inv = ROOT / cfg["inv"][mode]
    parent = read(inv / "report.json")
    assert parent["complete"] and parent["design"] == reader.sha(inv / "design.json")
    old = {z["uid"]: z for z in parent["rows"]}
    labels = {z["uid"]: z for z in read(eq / (mode + "_report.json"))["rows"]}
    ids = sorted(plan)
    assert plan.keys() == old.keys() == labels.keys()
    keys = np.array([plan[u]["key"] for u in ids])
    clock = np.array([plan[u]["clock"] for u in ids])
    matrix = {p: {t: [] for t in ARMS} for p in ("NFB" if full else "N")}
    nominal = {t: [] for t in ARMS}
    used = set()
    costs = {}
    exceptions = []
    for uid, z in plan.items():
        assert labels[uid]["key"] == old[uid]["key"] == z["key"]
    for uid in ids:
        z = plan[uid]

        def score(path, tag, seq, u=uid):
            v = checked(path, tag, seq, exceptions)
            assert costs.setdefault(u, v["tokens"]) == v["tokens"]
            return choices(v["raw"], v["projected"], labels[u]["gold"]).astype(int)

        def forward(t, p, seq, u=uid):
            name = t + p + "_" + u
            assert name not in used and queries[name] == {
                "prompt": plan[u]["prompt"],
                "views": {"read": seq},
            }
            used.add(name)
            return score(f / (name + ".json"), "read", seq)

        for j, t in enumerate(ARMS):
            for p, v in matrix.items():
                source = plan[z["assign"][p]]
                if t == "K" or source["clock"]:
                    ans = forward(t, p, source["routed"][t])
                if t != "K" and (not source["clock"] or p == "N"):
                    name = VIEWS[p][j]
                    if p == "B":
                        path = (
                            inv / mode / "shards/s0" / (ARMS[t] + "_" + uid + ".json")
                        )
                        tag = "inverse"
                    else:
                        path = (
                            (mid if t == "H" else eq)
                            / f"{mode}-{z['part']}"
                            / "shards/s0"
                            / (uid + ".json")
                        )
                        tag = name
                    base = score(path, tag, source["semantic"][t])
                    assert (
                        base[0] == old[uid]["ok"][name]
                        and base[-1] == old[uid]["fp"][name]
                    )
                    if not source["clock"]:
                        ans = base
                    if p == "N":
                        nominal[t].append(base)
                if t == "K" and p == "N":
                    nominal[t].append(
                        forward(t, "X", z["semantic"][t]) if z["clock"] else ans
                    )
                v[t].append(ans)
    assert len(used) == (5068 if full else 1808)
    matrix = {p: {t: np.stack(z) for t, z in v.items()} for p, v in matrix.items()}
    nominal = {t: np.stack(z) for t, z in nominal.items()}
    stats = summarize(keys, clock, matrix, nominal)
    primary = stats["all"]["tests"]["KH"]["mean_rule"]
    tag = mode + ("_report" if full else "_own")
    if full:
        prev = read(root / (mode + "_own.json"))
        for k, a in stats.items():
            for field in ("tests", "totals"):
                assert all(a[field][t] == v for t, v in prev["stats"][k][field].items())
    np.savez_compressed(
        root / (tag + ".npz"),
        uids=ids,
        keys=keys,
        clock=clock,
        **{t + p: v for p, r in matrix.items() for t, v in r.items()},
        **{t + "X": v for t, v in nominal.items()},
    )
    write(
        root / (tag + ".json"),
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "reader": mode,
            "full": full,
            "primary": mode == "32b",
            "passed": primary["ci"][0] > 0 and primary["p"] < 0.05,
            "stats": stats,
            "exceptions": exceptions,
            "matrix_sha": reader.sha(root / (tag + ".npz")),
        },
    )
    print(tag, primary, "exceptions", len(exceptions), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=list(LEASE), required=True)
    p.add_argument("--watch", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    d = root / a.mode

    def ready(full):
        state = read(d / "control/queue_status.json")["state"]
        if state == "failed":
            raise RuntimeError("worker failed")
        f = d / "shards/s0/progress.json"
        return state == "complete" or (
            not full and f.exists() and read(f)["completed"] >= 1810
        )

    if a.check:
        print("verified", len(verify(root, a.mode)[1]))
    else:
        verified = None
        for full in (False, True):
            while a.watch and not ready(full):
                time.sleep(20)
            if not ready(full):
                break
            verified = verified or verify(root, a.mode)
            compute(root, a.mode, full, verified)
