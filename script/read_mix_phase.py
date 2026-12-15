"""Prepare only new inputs for the first and second recent-bin interventions."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.check_recent_answers import score_index
from script.read_mixed import HEADER, RecentKey8, prepare_parts, read, reader
from script_core.mix_phase import variants

DESIGN = "a991e6ededb03798c082c2b7a176ff88f92ce4440c0b49e6b3dadf18532c3545"
PHASES = ["E30", "L600"]
LOCAL = [
    "workdirs/online-local-read-20261213-r1",
    "workdirs/online-local-replica-20261213-r1",
]


def build(root):
    assert reader.sha(root / "design.json") == DESIGN
    parent = ROOT / read(root / "design.json")["source"]
    assert read(parent / "checked.json")["complete"]
    original = score_index(parent)
    source = set()
    tasks, imgs, details = {}, {}, {}
    refs = {}
    for number, path in enumerate(read(parent / "design.json")["sources"]):
        base = ROOT / path
        global_ = score_index(base)
        uniform = score_index(ROOT / LOCAL[number])
        for gpu in sorted(base.glob("**/gpu-32")):
            d = gpu / "shards/s0"
            src = Path(read(gpu / "protocol.json")["src"])
            source.add(Path(read(src / "protocol.json")["source"]))
            for k, c in read(gpu / "cases.json").items():
                rec = read(d / (k + ".json"))
                for u, q in c["asks"].items():
                    assert (
                        u not in refs
                        and global_[u][:2] == uniform[u][:2] == original[u][:2]
                        and original[u][0] == k
                    )
                    details[u] = {}
                    arms = {}
                    refs[u] = {}
                    for p in PHASES:
                        v = rec["rows"][u][p]
                        n = v["n"]
                        assert n == q["start"] + (0 if p == "E30" else 570)
                        f = d / k / f"{n}.bin"
                        assert reader.sha(f) == rec["hashes"][f.name]
                        bank = RecentKey8.restore(f.read_bytes(), 32)
                        times = [
                            HEADER.unpack_from(x)[0] / 1000
                            for x in bank.entries.values()
                        ]
                        seq, opts = variants(times, v["scores"])
                        assert seq == original[u][2][p]["times"]
                        assert v["times"] == global_[u][2][p + "_W32"]["times"]
                        refs[u][p] = {
                            "mix": original[u][2][p],
                            "global": global_[u][2][p + "_W32"],
                            "uniform": uniform[u][2][p + "_uniform"],
                        }
                        details[u][p] = {"key": k, "n": n, "active": sorted(opts)}
                        for tag, ts in opts.items():
                            arms[p + "_" + tag] = ts
                            for t in ts:
                                x = bank.entries[int(t)]
                                stamp, size = HEADER.unpack_from(x)
                                rgb = x[8 : 8 + size]
                                assert (
                                    stamp == round(t * 1000)
                                    and imgs.setdefault(k, {}).setdefault(
                                        f"{stamp}.jpg", rgb
                                    )
                                    == rgb
                                )
                    if arms:
                        tasks.setdefault(k, {})[u] = {
                            "prompt": original[u][1],
                            "selections": arms,
                        }
    assert len(source) == 1 and len(details) == 275
    buckets = [[] for _ in range(3)]

    def cost(k):
        return sum(len(q["selections"]) for q in tasks[k].values())

    for k in sorted(tasks, key=lambda k: (-cost(k), k)):
        min(buckets, key=lambda ks: sum(cost(j) for j in ks)).append(k)
    return buckets, tasks, imgs, details, source.pop(), refs


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    out = p.parse_args().out.resolve()
    parts, tasks, imgs, details, src, _ = build(out)
    prepare_parts(out, parts, tasks, imgs, details, src, DESIGN)
