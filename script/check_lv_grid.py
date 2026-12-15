"""All circular rotations of the nested readout mask; resample videos only."""

from pathlib import Path
import sys, math
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_path import read, reader, write, inputs
from script.run_lv_residual import batches
from script.report_lv_mini import COUNT, ROOM, spread
from script.report_mid_ties import inference
from script.audit_lv_answers import verify

CFG = "ece3d282447661010d4ac10d13408bf826eabee4e8d306ccdb11d3cd9ae8faec"


def contrast(rows, name):
    keys = [r["key"] for r in rows]
    x = np.array([COUNT * r["D" + name] - sum(r["rot" + name]) for r in rows])
    g = math.gcd(COUNT, *map(int, x))
    scale = COUNT // g
    z = inference(keys, x // g)
    result = dict(
        net=int(x.sum()) / COUNT,
        pp=z["pp"] / scale,
        ci=(np.array(z["ci"]) / scale).tolist(),
        p=z["p"],
    )
    verify(keys, x // g, scale, result)
    return result


def summarize(rows):
    out = dict(n=len(rows))
    for k in ["hit", "stored"]:
        y = np.array([r["rot" + k] for r in rows]).sum(0)
        dense = sum(r["D" + k] for r in rows)
        out[k] = dict(
            dense=dense,
            zero=int(y[0]),
            avg=float(y.mean()),
            minimum=int(y.min()),
            maximum=int(y.max()),
            greater_equal_D=int((y >= dense).sum()),
            below_zero=int(sum(y < y[0])),
            contrast=contrast(rows, k),
            by_offset=y.tolist(),
        )
    return out


def diagnostic(rows):
    ranks = np.array([r["rank"] for r in rows])
    return dict(
        n=len(rows),
        median=float(np.median(ranks)),
        hist=np.histogram(ranks, [1, 17, 33, 65, 129, 257, 385])[0].tolist(),
        mean_images=float(np.mean([r["images"] for r in rows])),
    )


def run(root, rs):
    assert reader.sha(root / "grid_design.json") == CFG
    design = read(root / "grid_design.json")
    assert reader.sha(root / "inputs.json") == design["inputs"]
    cfg, _ = inputs(root)
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"] is not None
    }
    old = {r["uid"]: r for r in read(root / "inputs.json")["rows"]}
    rows = []
    mismatches = []
    masks = Counter()
    for k, state, ids, text in batches(rs):
        pos = sorted(range(COUNT), key=state.ordinal)
        indices = np.array([state.ordinal(i) for i in pos])
        times = np.array([state.at(i)[0] for i in indices]) / 1000
        x = np.array(
            [np.frombuffer(state.slot(i), np.int8, offset=ROOM + 4) for i in pos],
            np.float32,
        )
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        rank = np.argsort(-(text @ x.T), kind="stable")
        mask = np.isin(indices, spread(state.header[2], 152))
        rotations = mask[
            (np.arange(COUNT)[None, :] - np.arange(COUNT)[:, None]) % COUNT
        ]
        assert mask.sum() == 152 and np.all(rotations.sum(0) == 152)
        masks[len(np.unique(rotations, axis=0))] += 1
        for u, order in zip(ids, rank, strict=True):
            if u not in old:
                continue
            prev = old[u]
            assert (
                prev["key"] == k
                and sorted(times[order[:16]].tolist()) == prev["times"]["D"]
            )
            ranked = rotations[:, order]
            take = ranked & (np.cumsum(ranked, axis=1, dtype=np.int16) <= 16)
            assert np.all(take.sum(1) == 16)
            alt = sorted(times[order[take[0]]].tolist())
            if alt != prev["times"]["F"]:
                mismatches.append(dict(uid=u, alt=alt))
            if u not in labels:
                continue
            lo, hi = labels[u]
            hit = (times[order] >= lo) & (times[order] < hi)
            stored = ranked[:, hit].any(axis=1)
            found = take[:, hit].any(axis=1)
            assert hit.sum() == prev["dense"] and hit[:16].sum() == prev["D"]
            assert stored[0] == bool(prev["small"])
            if alt == prev["times"]["F"]:
                assert found[0] == bool(prev["F"])
            for offset in [0, 1, 191, 383]:
                positions = order[np.roll(mask, offset)[order]]
                assert found[offset] == any(lo <= t < hi for t in times[positions[:16]])
            rows.append(
                dict(
                    uid=u,
                    key=k,
                    short=hi - lo <= 8,
                    images=int(hit.sum()),
                    rank=int(hit.argmax() + 1) if hit.any() else None,
                    Dhit=int(hit[:16].any()),
                    Dstored=int(hit.any()),
                    rothit=found.astype(int).tolist(),
                    rotstored=stored.astype(int).tolist(),
                )
            )
    assert len(rows) == len(labels) == 1089
    stats = {
        a: summarize(group)
        for a, group in [
            ("all", rows),
            ("short", [r for r in rows if r["short"]]),
            ("long", [r for r in rows if not r["short"]]),
        ]
    }
    diag = {
        k: diagnostic(
            [
                r
                for r in rows
                if old[r["uid"]]["storage"] + "_" + old[r["uid"]]["hit"] == k
            ]
        )
        for k in ["new_00", "common_01", "common_00"]
    }
    v = stats["all"]["hit"]["contrast"]
    write(
        root / "grid.json",
        dict(
            complete=True,
            design=CFG,
            passed=v["p"] < 0.05 and v["ci"][0] > 0,
            stats=stats,
            diagnostic=diag,
            unique_masks=dict(masks),
            differences=mismatches,
            rows=rows,
        ),
    )
    print("different", len(mismatches), masks, diag)
    for a, t in stats.items():
        for key in ["hit", "stored"]:
            print(a, key, {k: v for k, v in t[key].items() if k != "by_offset"})


if __name__ == "__main__":
    run(*map(Path, sys.argv[1:]))
