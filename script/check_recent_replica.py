"""Verify replica scores, delays, influence per video and exact paired tests independently."""

import argparse
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_answers import score_index
from script.read_recent_replica import DESIGN, PHASES, read, reader, write
from script.run_prefix_delay import inputs


def exact(delta):
    weights = [abs(int(v)) for v in delta if v]
    if not weights:
        return 1.0
    coeff = np.array([1], dtype=object)
    for m in weights:
        coeff = np.pad(coeff, (m, 0)) + np.pad(coeff, (0, m))
    extreme = sum(
        c for i, c in enumerate(coeff) if abs(sum(weights) - 2 * i) >= abs(sum(delta))
    )
    return extreme / (2 ** len(weights))


def audit(root):
    assert reader.sha(root / "design.json") == DESIGN
    result = read(root / "report.json")
    verified = read(root / "verified.json")
    labels = {}
    keys = {}
    for chunk, p in read(root / "plan.json").items():
        folder = Path(p["src"])
        cfg = read(folder / "protocol.json")
        if folder not in labels:
            labels[folder] = inputs(Path(cfg["base"]), Path(cfg["source"]))[1]
        for k in p["cases"]:
            assert k not in keys
            keys[k] = (chunk, folder)
    scores = score_index(root)
    old = {
        name: score_index(Path(path))
        for name, path in read(root / "part-0/protocol.json")["prior"].items()
    }
    assert (
        len(keys) == 28
        and len(scores) == len(result["rows"]) == 164
        and result["complete"]
    )
    seen = set()
    calls = 0
    events = []
    for r in result["rows"]:
        u, k = r["uid"], r["key"]
        assert u not in seen
        seen.add(u)
        chunk, folder = keys[k]
        q = labels[folder][u]
        assert r["answer"] == q["answer"] and k == q["video"]
        lo, hi = q["bounds"]
        prev = old["replica" if chunk == "010" else "pilot"][u]
        assert scores[u][:2] == prev[:2] and k == scores[u][0]
        new = scores[u][2]
        calls += len({tuple(z["times"]) for z in new.values()})
        merged = {
            **new,
            **{phase + "_W0": prev[2][phase + "_solo"] for phase in ("E30", "L600")},
        }
        assert set(merged) == set(r["ok"]) == set(r["times"]) and len(new) == 6
        for tag, z in merged.items():
            stamp = hi + 30 + dict(PHASES)[tag.split("_")[0]]
            times = z["times"]
            assert (
                times
                == sorted(set(times))
                == verified["records"][u]["times"][tag]
                == r["times"][tag]
            )
            assert len(times) == 16 and times[-1] < stamp and z["image_tokens"] == 1344
            assert (
                int(any(lo <= t < hi for t in times))
                == r["hits"][tag]
                <= r["stored"][tag]
            )
            raw = np.array(z["raw"])
            maxima = np.flatnonzero(raw == max(raw)).tolist()
            assert maxima == r["ties"][tag]
            truth = "ABCD".index(q["answer"])
            assert r["ok"][tag] == int(maxima[0] == truth) and r["credit"][tag] == (
                truth in maxima
            ) / len(maxima)
        events.append(
            {
                "key": k,
                "chunk": chunk,
                "uid": u,
                "delta": r["ok"]["E30_W32"] - r["ok"]["E30_W8"],
            }
        )
    assert calls == result["calls"] and set(scores) == seen
    out = {}
    for name, stats in result["metrics"].items():
        a, b = stats["ok"]["terms"]
        metrics = {}
        for f in ("ok", "hits", "stored"):
            per = Counter()
            for r in result["rows"]:
                per[r["key"]] += r[f][a] - r[f][b]
            assert len(per) == 27
            d = list(per.values())
            assert (
                exact(d) == stats[f]["video_sign_flip_p"] and sum(d) == stats[f]["net"]
            )
            remaining = [sum(d) - x for x in d]
            metrics[f] = {
                "per_video": dict(per),
                "drop_one_net_range": [min(remaining), max(remaining)],
                "improved_equal_worse": [
                    sum(x > 0 for x in d),
                    d.count(0),
                    sum(x < 0 for x in d),
                ],
            }
        out[name] = metrics
    assert result["primary"] == result["metrics"]["E30_W32_vs_W8"]["ok"]
    groups = {
        t: {
            "n": sum(r["chunk"] == t for r in events),
            "net": sum(r["delta"] for r in events if r["chunk"] == t),
        }
        for t in ("010", "014", "007")
    }
    assert sum(x["net"] for x in groups.values()) == result["primary"]["net"]
    write(
        root / "answers_check.json",
        {
            "at": reader.now(),
            "calls": calls,
            "groups": groups,
            "checks": out,
            "complete": True,
        },
    )
    print(groups, out["E30_W32_vs_W8"]["ok"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    audit(p.parse_args().out.resolve())
