"""Does the gain-vs-displacement asymmetry persist under another reader?"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_cell_capacity import collect, read, reader, write
from script_core.order_cross import video_interval

DESIGN = "50bbbbfaed955c156de78f97bef2ad1319e79bfa93d5e839bffb58079d116533"


def inspect(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["exchange"]
    plan = read(src / "design.json")
    data, parts = collect(ROOT / read(ROOT / plan["mid"] / "design.json")["cell"])
    labels = {r["uid"]: r for r in read(ROOT / plan["labels"])["rows"]}
    sel = read(src / "selection.json")
    qs = read(src / "7b" / "queries.json")
    assert qs == read(src / "32b" / "queries.json")
    rows = []
    for k, group in qs.items():
        d = parts[k]
        info = read(d / "sources.json")[k]
        path = (
            Path(read(d / "protocol.json")["source"])
            / "qa"
            / d.name
            / "shards/s0"
            / (k + ".retrieval.json")
        )
        assert reader.sha(path) == info["score_sha"]
        bank = read(path)
        for u, q in group.items():
            m = sel[u]
            v = q["views"]
            score = dict(
                zip(
                    info["grids"]["k192"],
                    bank["scores"][bank["uids"].index(u)],
                    strict=True,
                )
            )
            lo, hi = labels[u]["interval"]
            s = data[k][u]["selections"]
            h, miss = (s["k192"], s["k64"]) if m["gain"] else (s["k64"], s["k192"])
            t = [x for x in h if lo <= x < hi]
            p = sorted(set(v["mp"]) - set(v["mt"]))
            c = sorted(set(miss) - set(v["mt"]))
            assert (t, p, c) == (m["t"], m["p"], m["c"]) and not any(
                lo <= x < hi for x in miss
            )
            assert set(t + p) <= set(h) - set(miss) and set(c) <= set(miss) - set(h)
            assert len(set(t + p + c)) == 3 * len(t)
            for prefix, base in [
                ("h", set(h) - set(t + p) | set(c)),
                ("m", set(miss) - set(c)),
            ]:
                assert v[prefix + "t"] == sorted(base | set(t))
                assert v[prefix + "p"] == sorted(base | set(p))
            shift = sum(
                abs(v[a + "t"].index(x) - v[a + "p"].index(y))
                for a in "hm"
                for x, y in zip(t, p, strict=True)
            )
            assert shift == m["shift"]
            byscore = sorted(h, key=lambda x: (-score[x], x))
            rt = np.array([1 + byscore.index(x) for x in t])
            rp = np.array([1 + byscore.index(x) for x in p])
            rows.append(
                {
                    "key": k,
                    "uid": u,
                    "gain": m["gain"],
                    "n": len(t),
                    "width": hi - lo,
                    "shift": shift,
                    "clock": labels[u]["clock"],
                    "rank_t": float(rt.mean()),
                    "rank_p": float(rp.mean()),
                    "rank_abs": float(abs(rt - rp).mean()),
                    "clip_gap": float(
                        np.mean(
                            [score[x] - score[y] for x, y in zip(t, p, strict=True)]
                        )
                    ),
                    "time_gap": float(np.mean(abs(np.subtract(t, p)))),
                    "edge": float(np.mean([max(lo - x, x - hi, 0) for x in p])),
                }
            )
    assert len(rows) == len(sel) == 183
    return rows


def gap(rows):
    ids = sorted({r["key"] for r in rows})
    a = np.zeros((len(ids), 4))
    for r in rows:
        j = 2 * int(r["gain"])
        a[ids.index(r["key"]), j : j + 2] += [r["effect"], 1]
    samples = np.random.default_rng(1213).integers(len(ids), size=(10000, len(ids)))
    boots = a[samples].sum(axis=1)
    assert np.all(boots[:, [1, 3]] > 0)
    delta = 100 * (boots[:, 0] / boots[:, 1] - boots[:, 2] / boots[:, 3])
    x, n, y, m = a.sum(0)
    return {
        "pp": float(100 * (x / n - y / m)),
        "ci": np.quantile(delta, [0.025, 0.975]).tolist(),
    }


def describe(rows):
    out = {}
    for k in [
        "n",
        "width",
        "shift",
        "rank_t",
        "rank_p",
        "rank_abs",
        "clip_gap",
        "time_gap",
        "edge",
    ]:
        x = [r[k] for r in rows]
        out[k] = [float(np.mean(x)), float(np.median(x))]
    out["fixed"] = sum(r["shift"] == 0 for r in rows)
    out["p_better"] = sum(r["rank_p"] <= r["rank_t"] for r in rows)
    out["n_items"] = len(rows)
    if "effect" in rows[0]:
        v = video_interval([r["key"] for r in rows], [r["effect"] * 100 for r in rows])
        del v["per_video_sum"]
        out["effect"] = v
    return out


def run(root, mode):
    rows = inspect(root)
    if mode != "selection":
        src = ROOT / read(root / "design.json")["exchange"]
        outcomes = {r["uid"]: r for r in read(src / (mode + "_report.json"))["rows"]}
        for r in rows:
            q = outcomes[r["uid"]]
            x = q["ok"]
            r["effect"] = (x["mt"] + x["ht"] - x["mp"] - x["hp"]) / 2
            assert r["effect"] == q["effects"]["specific"] and r["key"] == q["key"]
    stats = {}
    for k, g in [
        ("all", rows),
        ("one", [r for r in rows if r["n"] == 1]),
        ("fixed", [r for r in rows if not r["shift"]]),
        ("no_clock", [r for r in rows if not r["clock"]]),
        ("p_better", [r for r in rows if r["rank_p"] <= r["rank_t"]]),
    ]:
        data = {
            name: describe([r for r in g if r["gain"] == val])
            for val, name in [(True, "gain"), (False, "lost")]
        }
        if mode != "selection":
            data["difference"] = gap(g)
        stats[k] = data
    write(root / (mode + ".json"), {"at": reader.now(), "stats": stats, "rows": rows})
    print(stats["all"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--mode", choices=["7b", "32b", "selection"], required=True)
    a = p.parse_args()
    run(a.out.resolve(), a.mode)
