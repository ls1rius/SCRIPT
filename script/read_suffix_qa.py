"""Bind frozen prefix-only readouts to the actual resident JPEG bytes."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.audit_suffix_coverage import HEADER, METHODS, RecentKey8, read, reader
from script.read_mixed import prepare_parts

DESIGN = "44c26d826ffd2f8735dc4d0de3f954f7d97303ca37d784a3097aa0efa4dec6b3"
PHASES = ("early", "late")


def archives(spec):
    lookup = {}
    for g, rel in spec["sources"].items():
        src = ROOT / rel
        old = read(src / "report.json")
        byuid = {row["uid"]: row for row in old["rows"]}
        for p in sorted(src.glob("*/qa" if g == "jitter" else "part-*")):
            if not (p / "cases.json").exists():
                continue
            reader.clean.verify(p)
            assert read(p / "control/queue_status.json")["state"] == "complete"
            cfg = read(p / "protocol.json")
            assert cfg["model"] == str(reader.MODEL_7B) and not cfg.get("untimed_arms")
            for k, qs in read(p / "cases.json").items():
                for u, q in qs.items():
                    assert u not in lookup and byuid[u]["key"] == k
                    lookup[u] = (p, q, byuid[u])
    assert len(lookup) == 556
    return lookup


def construct(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    audit = ROOT / spec["source"]
    assert reader.sha(audit / "choices.json") == spec["sha"]
    assert read(audit / "report.json")["supported"]
    return from_rows(
        read(audit / "design.json"), read(audit / "choices.json")["rows"], METHODS
    )


def from_rows(base, rows, methods):
    src = Path(read(ROOT / base["sources"]["jitter"] / "sources.json")["source"])
    lookup = archives(base)
    tasks, images, info = {}, {}, {}
    for r in rows:
        if r["w"] != 32 or r["phase"] in ("R32", "M60"):
            continue
        k, u, g = r["key"], r["uid"], r["group"]
        phase = "early" if r["phase"] in ("R0", "E30") else "late"
        n = r["stop"]
        d = ROOT / base["sources"][g] / r["part"] / "gpu-32/shards/s0"
        f = d / k / f"{n}.bin"
        assert reader.sha(f) == r["hash"]
        b = RecentKey8.restore(f.read_bytes(), 32)
        assert b.n == n and not b.pending
        p, old, answer = lookup[u]
        tag = r["phase"] + "_W32"
        raw = read(p / "shards/s0" / (u + ".json"))[tag]
        assert (
            raw["image_tokens"] == 1344
            and old["selections"][tag] == raw["times"] == answer["times"][tag]
        )
        assert not raw.get("untimed")
        q = tasks.setdefault(k, {}).setdefault(
            u, {"prompt": old["prompt"], "selections": {}}
        )
        data = info.setdefault(u, {"key": k, "group": g, "phases": {}})
        assert data["key"] == k and data["group"] == g and phase not in data["phases"]
        row = {"stop": n, "raw": raw["raw"], "ok": answer["ok"][tag], "times": {}}
        images.setdefault(k, {})
        for method in methods:
            seq = r["ticks"][method]
            assert len(seq) == 16 and seq == sorted(set(seq)) and seq[-1] < n * 1000
            times = [v / 1000 for v in seq]
            row["times"][method] = times
            if method == "global":
                assert times == raw["times"]
            for ms in seq:
                packet = b.entries[ms // 1000]
                t, size = HEADER.unpack_from(packet)
                assert t == ms
                jpg = packet[8 : 8 + size]
                name = f"{t}.jpg"
                if method == "global":
                    assert (p / "data" / k / name).read_bytes() == jpg
                elif times != raw["times"]:
                    assert images.setdefault(k, {}).setdefault(name, jpg) == jpg
            if method != "global" and times != raw["times"]:
                q["selections"][phase + "_" + method] = times
        data["phases"][phase] = row
    assert len(info) == sum(map(len, tasks.values())) == 556
    assert all(set(v["phases"]) == set(PHASES) for v in info.values())
    parts = [[], []]
    sizes = [0, 0]
    calls = {
        k: sum(len(set(map(tuple, q["selections"].values()))) for q in qs.values())
        for k, qs in tasks.items()
    }
    for k in sorted(tasks, key=lambda k: -calls[k]):
        i = sizes.index(min(sizes))
        sizes[i] += calls[k]
        parts[i].append(k)
    return parts, tasks, images, info, src


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True, type=Path)
    out = p.parse_args().out.resolve()
    prepare_parts(out, *construct(out), DESIGN)
