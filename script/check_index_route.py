"""Independent archive check, including raw packets and reused control scores."""

import argparse
import hashlib
import re
import struct
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_equal_scale import top
from script.report_index_route import checked
from script.report_mid_ties import choices
from script.run_index_route import DESIGN, read, reader, write


def packets(path, slots, width):
    data = path.read_bytes()
    assert len(data) == 4 + slots * width
    out = {}
    for i in range(slots):
        p = 4 + i * width
        millis, size = struct.unpack_from("<II", data, p)
        assert 0 < size <= width - 8
        out[millis / 1000] = data[p : p + 8 + size]
    assert len(out) == slots and list(out) == sorted(out)
    return out


def independent(stem, ts, z):
    semantic = top(z, ts)
    points = re.findall(r"\b([0-9]+):([0-9]{2})\b", stem)
    if not points:
        return semantic, semantic
    a, b = [int(mm) * 60 + int(ss) for mm, ss in (points[0], points[-1])]
    return semantic, sorted(
        ts[i] for i in np.lexsort((ts, np.abs(np.array(ts) - (a + b) / 2)))[:16]
    )


def audit(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    eq = ROOT / cfg["eq"]
    spec = read(eq / "design.json")
    mid = ROOT / spec["mid"]
    idx = ROOT / cfg["index"] / "gpu/shards/s0"
    h = ROOT / spec["standalone"]
    plan = read(root / "7b/routes.json")
    groups = defaultdict(list)
    for u, v in plan.items():
        groups[v["key"]].append(u)
    assert len(groups) == 83 and len(plan) == 1274
    queries = read(root / "7b/queries.json")
    reused = {}
    exceptions = []
    for mode in ("7b", "32b"):
        d = root / mode
        reader.clean.verify(d)
        assert plan == read(d / "routes.json") and queries == read(d / "queries.json")
        inv = ROOT / cfg["inv"][mode]
        results = {r["uid"]: r for r in read(inv / "report.json")["rows"]}
        labels = {
            r["uid"]: r["gold"] for r in read(eq / (mode + "_report.json"))["rows"]
        }
        seen = 0
        for k, ids in groups.items():
            ordered = sorted(
                ids,
                key=lambda u: hashlib.sha256(f"lv-rotate-v1/{k}/{u}".encode()).digest(),
            )
            part = plan[ordered[0]]["part"]
            base = mid / f"{mode}-{part}"
            low = eq / f"{mode}-{part}"
            hp = h / "packets" / k
            sp = (low / "banks" / k).resolve()
            kp = idx / (k + ".key8")
            tiny = packets(hp, 64, 16384)
            raw = packets(base / "banks" / k, 192, 16384)
            assert all(raw[t] == buf for t, buf in tiny.items())
            assert (
                list(raw)
                == list(packets(sp, 192, 5461))
                == list(packets(kp, 192, 5461))
            )
            for name, path in (("mid", hp), ("compact", sp), ("index", kp)):
                for p in "NFBX":
                    group = name + "_" + p + "_" + k
                    if group in queries:
                        assert (d / "banks" / group).resolve(
                            strict=True
                        ) == path.resolve()
                if name != "index":
                    assert (inv / mode / "banks" / (name + "_video_" + k)).resolve(
                        strict=True
                    ) == path.resolve()
            scores = {
                "H": read(h / "shards/s0" / (k + ".json")),
                "S": read(sp.parents[1] / "shards/s0" / (k + ".retrieval.json")),
                "K": read(idx / (k + ".json")),
            }
            for j, u in enumerate(ordered):
                row = plan[u]
                assert row["assign"] == {
                    "N": u,
                    "F": ordered[(j + 1) % len(ids)],
                    "B": ordered[j - 1],
                }
                for t, bank in scores.items():
                    z = bank["key8" if t == "K" else "scores"][bank["uids"].index(u)]
                    stem = row["prompt"].split("(A)")[0]
                    orig, selected = independent(stem, bank["times"], z)
                    assert row["semantic"][t] == orig and row["routed"][t] == selected
                    name = {"H": "mid", "S": "compact", "K": "index"}[t]
                    if t == "K" and row["clock"]:
                        assert queries["index_X_" + k]["KX_" + u] == {
                            "prompt": row["prompt"],
                            "views": {"read": orig},
                        }
                    for p, v in row["assign"].items():
                        src = plan[v]
                        ts = src["routed"][t]
                        if t == "K" or src["clock"]:
                            assert queries[name + "_" + p + "_" + k][
                                t + p + "_" + u
                            ] == {"prompt": row["prompt"], "views": {"read": ts}}
                            continue
                        if p == "B":
                            path = inv / mode / "shards/s0" / (name + "_" + u + ".json")
                            tag = "inverse"
                            key = "inv_" + name
                        else:
                            path = (
                                (base if t == "H" else low)
                                / "shards/s0"
                                / (u + ".json")
                            )
                            tag = key = (
                                name
                                if p == "N"
                                else ("donor64" if t == "H" else "donor_compact")
                            )
                        out = checked(path, tag, ts, exceptions)
                        hits = choices(out["raw"], out["projected"], labels[u])
                        assert (
                            hits[0] == results[u]["ok"][key]
                            and hits[-1] == results[u]["fp"][key]
                        )
                        seen += 1
        assert seen == 1096 * 6
        reused[mode] = seen
        print("verified", mode, seen, flush=True)
    annotations = ROOT / "workdirs/online-cell-capacity-20261213-r1/locations.json"
    assert (
        reader.sha(annotations)
        == "d227ab1da88c41138ccbd75bba82d706e84bab879f145f996f51fb1a95bd068d"
    )
    rows = []
    for lab in read(annotations)["rows"]:
        z = plan[lab["uid"]]
        assert z["clock"] == lab["clock"] and z["key"] == lab["key"]
        if not lab["interval"]:
            continue
        a, b = lab["interval"]
        v = {"uid": lab["uid"], "key": z["key"], "clock": z["clock"]}
        for t in "HSK":
            for p, u in {**z["assign"], "X": lab["uid"]}.items():
                seq = plan[u]["semantic" if p == "X" else "routed"][t]
                v[t + p] = int(any(a <= time < b for time in seq))
        rows.append(v)
    assert len(rows) == 1262
    tables = {}
    for flag in (True, False, None):
        subset = [v for v in rows if flag is None or v["clock"] == flag]
        tables[str(flag)] = {
            "n": len(subset),
            **{t + p: sum(v[t + p] for v in subset) for t in "HSK" for p in "NFBX"},
        }
    write(
        root / "verified.json",
        {
            "design": DESIGN,
            "at": reader.now(),
            "reused": reused,
            "exceptions": exceptions,
            "hits": tables,
            "rows": rows,
        },
    )
    print(tables)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    audit(p.parse_args().out.resolve())
