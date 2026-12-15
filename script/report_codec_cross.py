"""Matched 2x2 JPEG diagnostics with exact video sign tests and tie sensitivities."""

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_equal_scale import validate
from script.report_mid_ties import choices, inference
from script.run_codec_cross import DESIGN, LEASE, inputs, original, read, reader, write

CELLS = ("HH", "HL", "LH", "LL")


def effects(x):
    """Use twice the effect to keep video sign tests exact under half contributions."""
    hh, hl, lh, ll = np.moveaxis(x, -1, 0)
    s = hh - lh + hl - ll
    d = hh - hl + lh - ll
    assert np.array_equal(s + d, 2 * (hh - ll)) and np.array_equal(s - d, 2 * (hl - lh))
    return {
        "selection": s,
        "display": d,
        "selection_minus_display": s - d,
        "combined": s + d,
        "interaction": 2 * (hh + ll - hl - lh),
    }


def scaled(keys, delta):
    r = inference(keys, delta)
    for k in ("net", "pp", "equal_video_pp"):
        r[k] /= 2
    for k in ("ci", "leave_one_range", "equal_ci"):
        r[k] = [v / 2 for v in r[k]]
    return r


def describe(keys, x):
    n = len(keys)
    assert x.shape == (n, 25, 2, 4)
    own, donor = x[:, :, 0], x[:, :, 1]
    out = {}
    for field, v in [("own", own), ("donor", donor), ("advantage", own - donor)]:
        tests = {}
        for tag, y in effects(v).items():
            totals = y[:, :24].sum(0) / 2
            tests[tag] = {
                "bf16": scaled(keys, y[:, 0]),
                "fp_ties": scaled(keys, y[:, -1]),
                "range": [float(totals.min()), float(totals.max())],
            }
        out[field] = {
            "tests": tests,
            "bf16": dict(zip(CELLS, v[:, 0].sum(0).tolist(), strict=True)),
            "fp_ties": dict(zip(CELLS, v[:, -1].sum(0).tolist(), strict=True)),
        }
    primary = out["own"]["tests"]["selection_minus_display"]
    lo, hi = primary["bf16"]["ci"]
    out["passed"] = bool((lo > 0 or hi < 0) and primary["bf16"]["p"] < 0.05)
    bounds = primary["range"] + [primary["fp_ties"]["net"]]
    out["consistent"] = bool(min(bounds) > 0 or max(bounds) < 0)
    return out


def projection_boundary(v):
    """Allow only a single adjacent rounding step with a stable, unique winner."""
    orig, back, proj = [
        np.asarray(v[k], np.float32) for k in ("original", "roundtrip", "projected")
    ]
    for x in (orig, back, proj):
        assert x.shape == (4,) and np.isfinite(x).all()
        assert np.sum(x == x.max()) == 1
    assert orig.argmax() == back.argmax() == proj.argmax()
    assert np.count_nonzero(orig != back) == 1
    idx = int(np.flatnonzero(orig != back)[0])
    # Round the high-precision vector to nearest even BF16 independently of torch.
    bits = proj.view(np.uint32)
    rounded = ((bits + 32767 + ((bits >> 16) & 1)) >> 16) << 16
    assert np.array_equal(rounded.view(np.float32), back)
    assert orig[idx] * back[idx] > 0
    assert abs(int(orig.view(np.uint32)[idx]) - int(back.view(np.uint32)[idx])) == 65536
    midpoint = (float(orig[idx]) + float(back[idx])) / 2
    distance = abs(float(proj[idx]) - midpoint) / abs(float(np.spacing(proj[idx])))
    assert distance <= 4
    return {
        "index": idx,
        "midpoint": midpoint,
        "fp32_steps": distance,
        "original": v["original"],
        "roundtrip": v["roundtrip"],
        "projected": v["projected"],
        "winner": int(orig.argmax()),
    }


def checks(root, mode, partial=False):
    eq, jobs, banks, meta, refs = inputs(root)
    d = root / mode
    reader.clean.verify(d)
    assert read(d / "queries.json") == jobs and read(d / "anchors.json") == refs[mode]
    assert reader.sha(d / "design.json") == DESIGN
    for key, path in banks.items():
        assert (d / "banks" / key).resolve() == path
    f = d / "shards/s0"
    assert read(f / "gate.json")["delta"] == 0
    for tag, r in refs[mode].items():
        z = read(f / (r["uid"] + ".json"))
        validate(z, jobs[tag + "_gate"][r["uid"]])
        assert z["matched"]["raw"] == r["raw"]
    count = read(f / "progress.json")["completed"]
    if not partial:
        assert (
            count == 2550
            and read(d / "control/queue_status.json")["state"] == "complete"
        )
    seen = 0
    exceptions = []

    def verify_one(uid, query):
        path = f / (uid + ".json")

        def audit(arm, v):
            exceptions.append(
                {
                    "uid": uid,
                    "arm": arm,
                    "sha": reader.sha(path),
                    **projection_boundary(v),
                }
            )

        validate(read(path), query, projection_audit=audit)

    for q in jobs.values():
        for uid, v in q.items():
            if seen < count:
                verify_one(uid, v)
                seen += 1
    assert seen == count
    if not partial:
        write(
            root / f"{mode}_rounding.json",
            {
                "at": reader.now(),
                "checked": seen,
                "exceptions": exceptions,
                "decision": "raw logits unchanged",
            },
        )
    print(mode, "validated", seen, flush=True)
    return eq, f, meta


def analyze(root, mode):
    eq, f, meta = checks(root, mode)
    baseline = read(eq / f"{mode}_report.json")
    assert (
        baseline["complete"]
        and baseline["design"] == read(root / "design.json")["source_sha"]
    )
    refs = {r["uid"]: r for r in baseline["rows"]}
    prior = ROOT / "workdirs/online-mid-ties-20261213-r1/checked.npz"
    assert (
        reader.sha(prior)
        == "07c09884489f440eb360751965a7b0b05a6ac79c52c13df0533f035ef0124481"
    )
    with np.load(prior) as buf:
        high = dict(zip(buf["uids"], buf[mode], strict=True))
    keys = []
    rows = []
    for u, (i, k, old, links) in meta.items():
        name = u + ".json"
        ref = refs.pop(u)
        assert ref["key"] == k
        hh = read(old / "shards/s0" / name) if mode == "32b" else original(links, u)
        ll = read(eq / f"{mode}-{i}/shards/s0" / name)
        hl, lh = [read(f / (a + "_" + name)) for a in ("HL", "LH")]
        row = []
        for arm, h, l, idx in [
            ("own", "matched", "compact", 2),
            ("donor", "rotated", "donor_compact", 4),
        ]:
            assert hh[h]["presentation"] == hl[arm]["presentation"]
            assert ll[l]["presentation"] == lh[arm]["presentation"]
            assert len({z["tokens"] for z in [hh[h], hl[arm], lh[arm], ll[l]]}) == 1
            variants = [high[u][:, idx]]
            for z in (hl[arm], lh[arm], ll[l]):
                variants.append(choices(z["raw"], z["projected"], ref["gold"]))
            for j, a in [(0, h), (3, l)]:
                assert (
                    variants[j][0] == ref["ok"][a] and variants[j][-1] == ref["fp"][a]
                )
            row.append(np.stack(variants, axis=1))
        rows.append(np.stack(row, axis=1))
        keys.append(k)
    assert not refs and len(set(keys)) == 83 and len(rows) == 1274
    data = np.stack(rows)
    stats = describe(keys, data)
    np.savez_compressed(
        root / f"{mode}_correct.npz", uids=list(meta), keys=keys, correct=data
    )
    write(
        root / f"{mode}_report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "n": len(rows),
            "stats": stats,
        },
    )
    print(mode, stats["own"], flush=True)


def run(root):
    eq = ROOT / read(root / "design.json")["source"]
    pending = set(LEASE)
    while pending:
        for mode in sorted(pending):
            path = root / mode / "control/queue_status.json"
            state = read(path)["state"] if path.exists() else "pending"
            if state == "failed":
                raise RuntimeError(mode)
            if state == "complete" and (eq / f"{mode}_report.json").exists():
                analyze(root, mode)
                pending.remove(mode)
        if pending:
            time.sleep(20)
    with np.load(root / "32b_correct.npz") as a, np.load(root / "7b_correct.npz") as b:
        for key in ("uids", "keys"):
            assert np.array_equal(a[key], b[key])
        difference = describe(a["keys"], a["correct"] - b["correct"])
    write(
        root / "report.json",
        {
            "at": reader.now(),
            "complete": True,
            "design": DESIGN,
            "readers": {k: read(root / f"{k}_report.json")["stats"] for k in LEASE},
            "difference": difference,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--check", choices=list(LEASE))
    a = p.parse_args()
    root = a.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if a.check:
        checks(root, a.check, True)
    else:
        run(root)
