"""Independently derive top-16 times from all three score archives; verify live outputs."""

import argparse
import hashlib
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_equal_scale import DESIGN, read, reader, write


def top(row, ts):
    assert len(row) == len(ts) and ts == sorted(set(ts)) and np.isfinite(row).all()
    return sorted(ts[i] for i in np.lexsort((ts, -np.asarray(row)))[:16])


def tables(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    mid, low, bank = [ROOT / spec[x] for x in ("mid", "low", "standalone")]
    src = ROOT / read(low / "design.json")["source"]
    scale = ROOT / read(mid / "design.json")["scale"]
    lookup = {}
    for p in sorted(src.glob("part-*")):
        reader.clean.verify(p)
        labels = read(p / "evaluation.json")
        prompts = read(p / "queries.json")
        for k, path in read(p / "sources.json").items():
            original = Path(path)
            info = read(original / "sources.json")[k]
            batch = (
                Path(read(original / "protocol.json")["source"])
                / "qa"
                / original.name
                / "shards/s0"
            )
            f = batch / (k + ".retrieval.json")
            assert reader.sha(f) == info["score_sha"]
            high = read(f)
            high["times"] = info["grids"]["k192"]
            archive = [
                read(bank / "shards/s0" / (k + ".json")),
                high,
                read(low / "encoder/shards/s0" / (k + ".clip.json")),
            ]
            assert [len(a["times"]) for a in archive] == [64, 192, 192]
            assert archive[1]["times"] == archive[2]["times"] and set(
                archive[0]["times"]
            ) <= set(high["times"])
            uids = sorted(
                prompts[k],
                key=lambda u: hashlib.sha256(f"lv-rotate-v1/{k}/{u}".encode()).digest(),
            )
            donor = dict(zip(uids, uids[1:] + uids[:1], strict=True))
            assert donor == info["rotation"] and len(uids) > 1
            rankings = {}
            for name, a in zip(("mid", "matched", "compact"), archive, strict=True):
                assert len(a["uids"]) == len(uids) and set(a["uids"]) == set(uids)
                rankings[name] = {
                    u: top(row, a["times"])
                    for u, row in zip(a["uids"], a["scores"], strict=True)
                }
            for u in uids:
                assert u not in lookup and labels[u]["video"] == k
                times = {}
                for arm, rot in (
                    ("mid", "donor64"),
                    ("matched", "rotated"),
                    ("compact", "donor_compact"),
                ):
                    times[arm] = rankings[arm][u]
                    times[rot] = rankings[arm][donor[u]]
                lookup[u] = (
                    k,
                    prompts[k][u]["prompt"],
                    times,
                    "ABCD".index(labels[u]["answer"]),
                    p / "data" / (k + ".small"),
                )
    assert len(lookup) == 1274
    result = {}
    for mode in ("7b", "32b"):
        seen = set()
        for i in range(2):
            d = root / f"{mode}-{i}"
            reader.clean.verify(d)
            base = mid / f"{mode}-{i}"
            own = read(base / "queries.json")
            big = read(scale / f"qa-{i}/queries.json")
            cases = read(d / "queries.json")
            assert (
                cases.pop("_control64")["control64"]["views"]["matched"]
                == read(d / "reference.json")["times"]
            )
            assert (d / "banks/_control64").stat().st_size == 1048580
            jobs = []
            for k, group in cases.items():
                assert set(group) == set(own[k]) == set(big[k])
                for u, q in group.items():
                    video, prompt, z, gold, path = lookup[u]
                    assert (
                        u not in seen
                        and k == video
                        and (d / "banks" / k).resolve() == path.resolve()
                    )
                    assert path.stat().st_size == 1048516
                    seen.add(u)
                    for rec in (q, own[k][u], big[k][u]):
                        assert prompt == rec["prompt"]
                        for arm, ts in rec["views"].items():
                            if arm != "small" and arm != "middle_rev":
                                assert ts == z[arm]
                    before = read(base / "shards/s0" / (u + ".json"))
                    for a in ("mid", "donor64"):
                        assert before[a]["presentation"] == z[a]
                    jobs.append((u, gold, z, before["mid"]["tokens"]))
            assert len(jobs) + 1 == read(d / "protocol.json")["questions"]
            result[d] = (mode, jobs)
        assert seen == set(lookup)
    return result


def score(r, ts, token_count, gold):
    assert (
        r["presentation"] == ts
        and r["tokens"] == token_count
        and r["image_tokens"] == 1344
    )
    assert r["roundtrip"] == r["original"]
    a, b, c = map(np.asarray, [r["original"], r["raw"], r["projected"]])
    assert np.isfinite([a, b, c]).all() and np.ptp(a - b) < 1e-5
    top = a == max(a)
    return [int(a.argmax() == gold), int(np.where(top, c, -np.inf).argmax() == gold)]


def check(root, watch):
    jobs = tables(root)
    done = {d: 0 for d in jobs}
    out = {"7b": {}, "32b": {}}
    confirmed = set()
    while True:
        for d, (mode, group) in jobs.items():
            path = d / "control/queue_status.json"
            if path.exists() and read(path)["state"] == "failed":
                raise RuntimeError(d)
            base = d / "shards/s0"
            if not (base / "progress.json").exists():
                continue
            completed = read(base / "progress.json")["completed"] - 1
            assert done[d] <= completed <= len(group)
            gate = read(base / "control64.json")["matched"]
            assert (
                gate["raw"] == read(d / "reference.json")["raw"]
                and read(base / "gate.json")["delta"] == 0
            )
            for u, gold, z, tokens in group[done[d] : completed]:
                r = read(base / (u + ".json"))
                out[mode][u] = {
                    k: score(r[k], z[k], tokens, gold)
                    for k in ("compact", "donor_compact")
                }
            done[d] = completed
        for mode in set(out) - confirmed:
            f = root / f"{mode}_report.json"
            if f.exists() and len(out[mode]) == 1274:
                rep = read(f)
                assert rep["complete"] and len(rep["rows"]) == 1274
                for row in rep["rows"]:
                    for k, vals in out[mode][row["uid"]].items():
                        assert vals == [row["ok"][k], row["fp"][k]]
                confirmed.add(mode)
        status = {
            "at": reader.now(),
            "verified": {d.name: v for d, v in done.items()},
            "retrieval_lists": 6 * 1274,
            "reports": sorted(confirmed),
            "complete": len(confirmed) == 2,
        }
        write(root / "audit_progress.json", status)
        print(status, flush=True)
        if status["complete"] or not watch:
            break
        time.sleep(30)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    check(a.out.resolve(), a.watch)
