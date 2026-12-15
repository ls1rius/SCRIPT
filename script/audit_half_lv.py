"""Question-blind LVBench timestamp replay and integer-boundary localization."""

import argparse
import struct
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_half_gap import DESIGN, read, reader, spec, write
from script.report_codec_exchange import inference
from script_core.early_memory import spread
from script_core.half_gap import advance, gap, guaranteed
from script_core.minimax_prefix import readout, sites


def geometry(length):
    live = {8: (), 16: ()}
    worst = {}
    for n in range(1, length + 1):
        h = (n + 1) // 2
        out = {}
        for r, m in ((8, 3), (16, 6)):
            live[r] = advance(live[r], n, r, m)
            x = tuple(i for i in live[r] if i < h)
            assert len(x) == min(r, h) and guaranteed(n, x, m)
            out["H" + str(r + m)] = x
            out["S" + str(r + m)] = tuple(spread(n, r + m)[:r])
            out["E" + str(2 * r)] = tuple(spread(n, 2 * r)[:r])
        out["Q11"] = readout(sites(n, 11), n)
        for k, v in out.items():
            u = gap(n, v)
            if n == 1 or u / h > worst[k][0]:
                worst[k] = (u / h, n, u)
        yield n, out, worst.copy()


def verify_times(n, stored, chosen):
    # Unrounded frame selection takes only the first arrival of each new
    # integer second. An archived time rounding to j.xxx at ordinal j
    # certifies no second was skipped up to and including that ordinal.
    ids = spread(n, 192)
    if [t // 1000 for t in stored] != ids or max(chosen) > ids[-1]:
        raise ValueError("unverified sampling bins")


def streams(labels):
    inputs = ROOT / "workdirs/online-capacity-20261213-r1/test"
    seen = set()
    for folder in sorted(inputs.glob("batch-*")):
        frozen = read(folder / "frozen_hashes.json")

        def checked(name, root=folder, hashes=frozen):
            path = root / name
            assert reader.sha(path) == hashes[name]
            return path

        assert read(folder / "report.json")["complete"]
        for key, cases in read(checked("cases.json")).items():
            f = checked("states/" + key + "/compressed.bin")
            buf = f.read_bytes()
            n = struct.unpack_from("<I", buf)[0]
            stored = [
                struct.unpack_from("<I", buf, 4 + 16384 * j)[0] for j in range(192)
            ]
            assert key not in seen
            seen.add(key)
            for u, q in cases.items():
                lab = labels[u]
                assert lab["key"] == key
                times = q["selections"]["k192"]
                assert set(times) <= {v / 1000 for v in stored}
                if lab["interval"]:
                    lo, hi = lab["interval"]
                    assert type(lo) is type(hi) is int and lo < hi
                    assert any(lo <= t < hi for t in times) == lab["hits"]["k192"]
            yield key, n, stored, list(cases), frozen[str(f.relative_to(folder))]
    assert len(seen) == 83


def table(rows):
    keys = np.array([z["key"] for z in rows])
    counts = {t: np.array([z["hit"][t] for z in rows], int) for t in rows[0]["hit"]}
    diffs = {}
    for r in ("Q11", "S11", "E16", "S22", "E32"):
        h = "H22" if r in ("S22", "E32") else "H11"
        x = counts[h] - counts[r]
        diffs[h + "-" + r] = {
            **inference(keys, x),
            "win": int((x > 0).sum()),
            "loss": int((x < 0).sum()),
        }
    return {
        "questions": len(keys),
        "videos": len(set(keys)),
        "hits": {t: int(z.sum()) for t, z in counts.items()},
        "contrasts": diffs,
    }


def run(root):
    cfg, _ = spec(root)
    path = ROOT / cfg["labels"]
    assert reader.sha(path) == cfg["labels_sha"]
    labels = {z["uid"]: z for z in read(path)["rows"]}
    records = list(streams(labels))
    lengths = {r[1] for r in records}
    grids = {n: (out, w) for n, out, w in geometry(max(lengths)) if n in lengths}
    vids = {}
    rows = []
    for k, n, stored, ids, sha in records:
        out, worst = grids[n]
        verify_times(n, stored, [j for v in out.values() for j in v])
        h = (n + 1) // 2
        vids[k] = {
            "n": n,
            "times": out,
            "sha": sha,
            "final": {t: gap(n, v) / h for t, v in out.items()},
            "worst": worst,
        }
        for uid in ids:
            interval = labels[uid]["interval"]
            if not interval:
                continue
            lo, hi = interval
            hit = {t: int(any(lo <= i < hi for i in v)) for t, v in out.items()}
            rows.append(
                {
                    "key": k,
                    "uid": uid,
                    "interval": interval,
                    "early": 0 <= lo and hi <= h,
                    "hit": hit,
                }
            )
    assert len(labels) == 1274 and len(rows) == len({z["uid"] for z in rows}) == 1262
    summary = {"all": table(rows), "early": table([z for z in rows if z["early"]])}
    g = {
        t: {
            "mean_final": float(np.mean([v["final"][t] for v in vids.values()])),
            "max_final": max(v["final"][t] for v in vids.values()),
            "worst": grids[max(lengths)][1][t],
        }
        for t in rows[0]["hit"]
    }
    write(
        root / "lv.json",
        {
            "at": reader.now(),
            "design": DESIGN,
            "geometry": g,
            "summary": summary,
            "videos": vids,
            "rows": rows,
        },
    )
    print(g)
    for tag, t in summary.items():
        print(tag, t["questions"], t["videos"], t["hits"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args().out.resolve())
