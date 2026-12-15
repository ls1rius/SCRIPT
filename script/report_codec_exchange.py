"""Paired comparisons of timestamped evidence and same-count controls."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_codec_cross import choices, inference, projection_boundary, validate
from script.run_codec_exchange import DESIGN, LEASE, inputs, read, reader, write
from script_core.capacity_exchange import effects

ARMS = ("mt", "mp", "ht", "hp")


def estimate(keys, y):
    """All contrasts are in quarter units to keep sign flips exact."""

    def summarize(delta):
        r = inference(keys, delta)
        for field in ("net", "pp", "equal_video_pp"):
            r[field] /= 4
        for field in ("ci", "leave_one_range", "equal_ci"):
            r[field] = [a / 4 for a in r[field]]
        return r

    totals = y[:, :24].sum(0) / 4
    return {
        "bf16": summarize(y[:, 0]),
        "fp_ties": summarize(y[:, -1]),
        "range": [float(totals.min()), float(totals.max())],
    }


def contrasts(base, selected, gain):
    """base [case, priority, HH/HL/LH/LL], selected [case, priority, display, arm]."""
    base = np.asarray(base, int)
    selected = np.asarray(selected, int)
    assert selected.shape == base.shape[:-1] + (2, 4)
    assert base.shape == (len(gain), 25, 4)
    hit = np.where(gain[:, None, None], base[:, :, :2], base[:, :, 2:])
    miss = np.where(gain[:, None, None], base[:, :, 2:], base[:, :, :2])
    values = effects(hit, miss, *np.moveaxis(selected, -1, 0))
    out = {k: 4 * v.mean(axis=-1) for k, v in values.items()}
    a, b = np.moveaxis(values["specific"], -1, 0)
    out.update(high=4 * a, low=4 * b, interaction=4 * (a - b))
    assert np.array_equal(out["specific"], out["target"] - out["placebo"])
    assert np.array_equal(out["total"], out["target"] + out["rest"])
    assert np.array_equal(
        out["specific"],
        (selected[:, :, :, [0, 2]] - selected[:, :, :, [1, 3]]).sum((2, 3)),
    )
    assert all(np.array_equal(v, v.astype(int)) for v in out.values())
    return {k: v.astype(int) for k, v in out.items()}


def analyze(root, mode, partial=False):
    src, jobs, banks, meta, refs = inputs(root)
    d = root / mode
    reader.clean.verify(d)
    assert reader.sha(d / "design.json") == DESIGN
    assert read(root / "selection.json") == meta
    assert read(d / "queries.json") == jobs and read(d / "anchors.json") == refs[mode]
    assert all((d / "banks" / k).resolve() == path for k, path in banks.items())
    f = d / "shards/s0"
    assert read(f / "gate.json")["delta"] == 0
    count = read(f / "progress.json")["completed"]
    if not partial:
        assert (
            count == 246
            and read(d / "control/queue_status.json")["state"] == "complete"
        )
    exceptions = []
    scores = {}

    def verify(uid, q):
        path = f / (uid + ".json")
        z = read(path)

        def audit(arm, v):
            exceptions.append(
                {
                    "uid": uid,
                    "arm": arm,
                    "sha": reader.sha(path),
                    **projection_boundary(v),
                }
            )

        validate(z, q, projection_audit=audit)
        assert len({v["tokens"] for v in z.values()}) == 1
        return z

    for group in jobs.values():
        for u, q in group.items():
            if len(scores) < count:
                scores[u] = verify(u, q)
    assert len(scores) == count
    for r in refs[mode].values():
        assert scores[r["uid"]]["matched"]["raw"] == r["raw"]
    print(mode, "checked", count, "rounding exceptions", len(exceptions), flush=True)
    if partial:
        return
    eq = ROOT / read(src / "design.json")["source"]
    labels = {r["uid"]: r for r in read(eq / f"{mode}_report.json")["rows"]}
    with np.load(src / f"{mode}_correct.npz") as data:
        indices = {u: i for i, u in enumerate(data["uids"])}
        idx = [indices[u] for u in meta]
        keys = data["keys"][idx]
        base = data["correct"][idx, :, 0, :].astype(int)
    rows = []
    for key, u in zip(keys, meta, strict=True):
        assert meta[u]["key"] == key == labels[u]["key"]
        displays = [scores[tag + u] for tag in ("H_", "L_")]
        assert len({v["tokens"] for g in displays for v in g.values()}) == 1
        rows.append(
            np.stack(
                [
                    np.stack(
                        [
                            choices(g[a]["raw"], g[a]["projected"], labels[u]["gold"])
                            for a in ARMS
                        ],
                        1,
                    )
                    for g in displays
                ],
                1,
            )
        )
    x = np.stack(rows)
    gain = np.array([r["gain"] for r in meta.values()])
    exact = np.array([r["shift"] == 0 for r in meta.values()])
    values = contrasts(base, x, gain)
    tests = {k: estimate(keys, y) for k, y in values.items()}
    prior = ROOT / read(root / "design.json")["source"]
    old = read(prior / "report.json")["by_reader"][mode]["own"]["tests"]["mean"]
    for a, b in (("bf16", "bf16"), ("fp_ties", "fp")):
        assert tests["total"][a]["net"] == old[b]["net"]
    sub = {}
    for name, mask in [
        ("exact_position", exact),
        ("high_only", gain),
        ("low_only", ~gain),
    ]:
        sub[name] = {
            "questions": int(mask.sum()),
            "videos": len(set(keys[mask])),
            **estimate(keys[mask], values["specific"][mask]),
        }
    primary = tests["specific"]["bf16"]
    np.savez_compressed(
        root / f"{mode}_correct.npz", uids=list(meta), keys=keys, correct=x, base=base
    )
    write(
        root / f"{mode}_report.json",
        {
            "design": DESIGN,
            "at": reader.now(),
            "complete": True,
            "reader": mode,
            "questions": len(keys),
            "videos": len(set(keys)),
            "arms": list(ARMS),
            "displays": ["H", "L"],
            "bf16": x[:, 0].sum(0).tolist(),
            "fp_ties": x[:, -1].sum(0).tolist(),
            "exceptions": exceptions,
            "tests": tests,
            "subsets": sub,
            "passed": primary["ci"][0] > 0 and primary["p"] < 0.05,
        },
    )
    print(mode, primary, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--check", choices=list(LEASE))
    a = p.parse_args()
    root = a.out.resolve()
    if a.check:
        analyze(root, a.check, True)
    else:
        pending = set(LEASE)
        while pending:
            for m in sorted(pending):
                state = read(root / m / "control/queue_status.json")["state"]
                if state == "failed":
                    raise RuntimeError(m)
                if state == "complete":
                    analyze(root, m)
                    pending.remove(m)
            if pending:
                time.sleep(20)
        write(
            root / "report.json",
            {
                "at": reader.now(),
                "complete": True,
                "design": DESIGN,
                "readers": {m: read(root / f"{m}_report.json") for m in LEASE},
            },
        )
