"""Verify the reciprocal frame assignment and estimate effects under a shared tie rule."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_index_route import checked, choices, stat, validate
from script.run_reciprocal import DESIGN, inputs, read, reader, write

ARMS = ("OO", "PO", "OP", "PP")


def effects(x):
    a = np.asarray(x)
    if a.ndim != 3 or a.shape[1:] != (4, 25) or not np.isin(a, [0, 1]).all():
        raise ValueError("expected binary outcome by question, arm and rule")
    oo, po, op, pp = np.moveaxis(a.astype(int), 1, 0)
    target = oo - po + op - pp
    context = oo - op + po - pp
    assert np.array_equal(target + context, 2 * (oo - pp))
    return {
        "target": (target, 2),
        "context": (context, 2),
        "full": (oo - pp, 1),
        "interaction": (oo - po - op + pp, 1),
        "target_own": (oo - po, 1),
        "target_other": (op - pp, 1),
    }


def summarize(keys, x):
    assert len(set(keys)) >= 2
    return {
        "n": len(keys),
        "videos": len(set(keys)),
        "totals": {
            t: [int(v[:, 0].sum()), float(v[:, :24].sum() / 24), int(v[:, -1].sum())]
            for t, v in zip(ARMS, np.moveaxis(x, 1, 0), strict=True)
        },
        "tests": {k: stat(keys, y, d) for k, (y, d) in effects(x).items()},
    }


def wait_parent(root, mode, watch):
    assert reader.sha(root / "design.json") == DESIGN
    parent = ROOT / read(root / "design.json")["source"]
    path = parent / (mode + "_own.json")
    while watch and not path.is_file():
        state = read(parent / mode / "control/queue_status.json")["state"]
        if state == "failed":
            raise RuntimeError("parent failed")
        time.sleep(15)
    report = read(path)
    data = parent / (mode + "_own.npz")
    assert (
        report["complete"]
        and not report["full"]
        and report["reader"] == mode
        and report["design"] == reader.sha(parent / "design.json")
        and report["matrix_sha"] == reader.sha(data)
    )
    with np.load(data) as npz:
        return dict(zip(npz["uids"], npz["KN"], strict=True))


def report(root, mode, ref):
    jobs, banks, pairs, anchors = inputs(root, mode)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    for k, z in (("queries", jobs), ("pairs", pairs), ("anchors", anchors)):
        assert read(d / (k + ".json")) == z
    for k, path in banks.items():
        assert (d / "banks" / k).resolve(strict=True) == path
    folder = d / "shards/s0"
    assert read(folder / "gate.json")["delta"] == 0
    for t, z in anchors.items():
        u = z["uid"]
        out = read(folder / (u + ".json"))
        validate(out, jobs[t + "_control"][u])
        assert out["matched"]["raw"] == z["raw"]
    if ref is not None:
        assert (
            read(d / "control/queue_status.json")["state"] == "complete"
            and read(folder / "progress.json")["completed"] == 2 * len(pairs) + 2
        )
    src = ROOT / read(root / "design.json")["source"]
    cfg = read(src / "design.json")
    labelpath = ROOT / cfg["eq"] / (mode + "_report.json")
    assert reader.sha(labelpath) == cfg["eq_sha"][mode]
    labels = {r["uid"]: r for r in read(labelpath)["rows"]}
    routes = read(src / mode / "routes.json")
    scores = []
    exceptions = []
    for p in pairs:
        key = p["key"]
        for u in p["uids"]:
            path = folder / (u + ".json")
            if ref is None and not path.is_file():
                continue
            assert labels[u]["key"] == key and set(read(path)) == set(ARMS[1:])
            v = jobs["index_pair_" + key][u]["views"]
            row = [checked(path, t, v[t], exceptions) for t in ARMS[1:]]
            if ref is not None:
                own = routes[u]["routed"]["K"]
                row.insert(
                    0,
                    checked(
                        src / mode / "shards/s0" / ("KN_" + u + ".json"),
                        "read",
                        own,
                        exceptions,
                    ),
                )
            assert len({z["tokens"] for z in row}) == 1
            y = [choices(z["raw"], z["projected"], labels[u]["gold"]) for z in row]
            if ref is not None:
                assert np.array_equal(y[0], ref[u])
            scores.append(y)
    if ref is None:
        print("verified triples", len(scores), "exceptions", len(exceptions))
        return
    ids = [u for p in pairs for u in p["uids"]]
    keys = np.array([p["key"] for p in pairs])
    x = np.asarray(scores).reshape(len(keys), 2, 4, 25)
    single = np.array([p["m"] == 1 for p in pairs])
    results = {
        "all": summarize(keys.repeat(2), x.reshape(-1, 4, 25)),
        "single": summarize(keys[single].repeat(2), x[single].reshape(-1, 4, 25)),
        "both": summarize(keys, x.prod(1)),
    }
    primary = results["all"]["tests"]["target"]["mean_rule"]
    passed = primary["ci"][0] > 0 and primary["p"] < 0.05
    np.savez_compressed(
        root / (mode + "_pairs.npz"),
        uids=np.array(ids).reshape(-1, 2),
        arms=ARMS,
        keys=keys,
        outcomes=x,
        single=single,
    )
    write(
        root / (mode + "_report.json"),
        {
            "complete": True,
            "at": reader.now(),
            "design": DESIGN,
            "offline_only": True,
            "passed": passed,
            "stats": results,
            "exceptions": exceptions,
        },
    )
    if mode == "7b":
        p = root / "decision"
        p.with_suffix(".tmp").write_text("eligible" if passed else "not_eligible")
        p.with_suffix(".tmp").replace(p)
    print(mode, primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b"], required=True)
    g = p.add_mutually_exclusive_group()
    for flag in ("watch", "parent", "check"):
        g.add_argument("--" + flag, action="store_true")
    a = p.parse_args()
    root = a.out.resolve()
    ref = None if a.check else wait_parent(root, a.mode, a.watch or a.parent)
    if not a.parent:
        report(root, a.mode, ref)
