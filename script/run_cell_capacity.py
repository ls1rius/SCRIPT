"""Paired storage and retrieval decomposition on the frozen 7B capacity benchmark."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_curve import DESIGN_SHA, bank, read, reader, work, write
from script.run_key8 import freeze
from script_core.cell_capacity import views

DESIGN = "89bc9a14a59b57049be9034f20dc45da3ec78bd9e41bbc1b243cd25369883ad4"
ENTRY = "script/run_cell_capacity.py"
OLD = ("k16", "k64", "k192", "rotated")
NEW = ("rotated64", "proxy", "winner")


def collect(root):
    assert reader.sha(root / "design.json") == DESIGN
    src = ROOT / read(root / "design.json")["source"]
    assert reader.sha(src / "design.json") == DESIGN_SHA
    data = {}
    sources = {}
    for d in sorted((src / "test").glob("batch-*")):
        reader.clean.verify(d)
        p = read(d / "protocol.json")
        assert (
            p["design_sha"] == DESIGN_SHA
            and p["model"] == str(reader.MODEL_7B)
            and not p["reuse"]
        )
        assert read(d / "report.json")["complete"]
        meta = read(d / "sources.json")
        for k, qs in read(d / "cases.json").items():
            assert k not in data
            path = (
                Path(p["source"])
                / "qa"
                / d.name
                / "shards/s0"
                / (k + ".retrieval.json")
            )
            assert reader.sha(path) == meta[k]["score_sha"]
            folder = d / "states" / k
            grid = bank(folder / "compressed.bin")
            n = read(folder / "metadata.json")["samples"]
            selections, donors = views(k, n, grid, read(path))
            assert donors == meta[k]["rotation"] and list(qs) == list(selections)
            data[k] = {}
            for u, q in qs.items():
                assert all(q["selections"][a] == selections[u][a] for a in OLD)
                data[k][u] = {"prompt": q["prompt"], "selections": selections[u]}
            sources[k] = d
    assert (
        len(data) == 83
        and len({u for qs in data.values() for u in qs})
        == sum(map(len, data.values()))
        == 1274
    )
    return data, sources


def prepare(root):
    data, src = collect(root)
    prepare_shards(root, data, src, DESIGN, NEW)


def prepare_shards(root, data, src, design, new):
    bins = [{}, {}]
    for k in data:
        min(bins, key=lambda b: sum(map(len, b.values())))[k] = data[k]
    for i, group in enumerate(bins):
        out = root / f"qa-{i}"
        cases = {}
        cache = {}
        gate = None
        for k, qs in group.items():
            d = src[k]
            state = out / "states" / k
            state.mkdir(parents=True)
            (state / "compressed.bin").symlink_to(
                (d / "states" / k / "compressed.bin").resolve()
            )
            cases[k] = {}
            for u, q in qs.items():
                z = q["selections"]
                old = read(d / "shards/s0" / (u + ".json"))
                assert all(
                    old[a]["times"] == z[a] and old[a]["image_tokens"] == 1344
                    for a in OLD
                )
                arms = list(new)
                if not gate:
                    series = Path(read(d / "protocol.json")["source"])
                    original = read(
                        series / "qa" / d.name / "shards/s0" / (u + ".json")
                    )["compressed"]
                    assert original["times"] == z["k16"]
                    gate = {"uid": u, "prefix_scores": original["raw"]}
                    arms.insert(0, "k16")
                for a in arms:
                    reuse = next((b for b in OLD if z[a] == z[b]), None)
                    if reuse:
                        cache.setdefault(u, {})[a] = old[reuse]
                cases[k][u] = {
                    "prompt": q["prompt"],
                    "selections": {a: z[a] for a in arms},
                }
        write(out / "gate.json", gate)
        write(out / "cases.json", cases)
        write(out / "archived.json", cache)
        count = sum(map(len, cases.values()))
        write(
            out / "protocol.json",
            {
                "design_sha": design,
                "questions": count,
                "model": str(reader.MODEL_7B),
                "at": reader.now(),
                "reuse_source": "prior timed capacity, identical prompt and frames",
            },
        )
        freeze(out, design=design)
        print(i, count, sum(map(len, cache.values())), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    out = a.out.resolve()
    if a.cmd == "prepare":
        prepare(out)
    elif a.cmd == "supervise":
        assert a.gpu
        reader.ROOT = out / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 21504
        reader.supervise(out, list(a.gpu))
    else:
        reader.clean.verify(out)
        work(out)
