"""Read a nested 64-slot memory with both readers under identical untimed inputs."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_capacity_scale import collect, freeze, read, reader, work, write
from script.run_cell_capacity import collect as cells

DESIGN = "95b6052b4671394a0c35cfde1b52c9a26c1bb1d587a017bfa61a9a4ff7001337"
ENTRY = "script/run_mid_capacity.py"
LEASE = {"7b": 21504, "32b": 71680}
NEW = ("mid", "donor64")


def joined(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    s, c = [ROOT / spec[k] for k in ("scale", "cell")]
    for tag, src in (("scale", s), ("cell", c)):
        assert reader.sha(src / "report.json") == spec[tag + "_sha"]
    a, links = collect(s)
    b, orig = cells(c)
    assert a.keys() == b.keys()
    parts = []
    for i in range(2):
        old = s / f"qa-{i}"
        reader.clean.verify(old)
        chunk = {}
        for k, qs in read(old / "queries.json").items():
            assert qs == a[k] and qs.keys() == b[k].keys()
            assert (old / "banks" / k).resolve() == (
                orig[k] / "states" / k / "compressed.bin"
            ).resolve()
            donors = read(orig[k] / "sources.json")[k]["rotation"]
            chunk[k] = {}
            for u, q in qs.items():
                z = b[k][u]["selections"]
                v = q["views"]
                assert q["prompt"] == b[k][u]["prompt"]
                assert (
                    v["matched"] == z["k192"]
                    and v["small"] == z["k16"]
                    and v["rotated"] == z["rotated"]
                )
                assert (
                    u != donors[u]
                    and b[k][donors[u]]["selections"]["k64"] == z["rotated64"]
                )
                assert (
                    z["k192"] == a[k][u]["views"]["matched"]
                    and v["rotated"] == qs[donors[u]]["views"]["matched"]
                )
                views = {} if any(chunk.values()) else {"matched": v["matched"]}
                views.update(mid=z["k64"], donor64=z["rotated64"])
                chunk[k][u] = {"prompt": q["prompt"], "views": views}
        parts.append((chunk, old))
    assert sum(len(qs) for chunk, _ in parts for qs in chunk.values()) == 1274
    return parts, links


def prepare(root):
    parts, links = joined(root)
    for i, (chunk, old) in enumerate(parts):
        k = next(iter(chunk))
        u = next(iter(chunk[k]))
        for size, lease in LEASE.items():
            d = root / f"{size}-{i}"
            (d / "banks").mkdir(parents=True)
            for key in chunk:
                (d / "banks" / key).symlink_to((old / "banks" / key).resolve())
            ref = read(
                (old if size == "32b" else links[k][1]) / "shards/s0" / (u + ".json")
            )["matched" if size == "32b" else "natural"]
            assert ref["presentation"] == chunk[k][u]["views"]["matched"]
            write(
                d / "reference.json",
                {"times": ref["presentation"], "uid": u, "raw": ref["raw"]},
            )
            write(d / "queries.json", chunk)
            write(
                d / "protocol.json",
                {
                    "size": size,
                    "i": i,
                    "model": str(reader.MODEL if size == "32b" else reader.MODEL_7B),
                    "lease": lease,
                    "questions": sum(map(len, chunk.values())),
                    "at": reader.now(),
                },
            )
            freeze(d, design=DESIGN)
            print(d, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root)
    else:
        assert reader.sha(root / "design.json") == DESIGN
        cfg = read(root / "protocol.json")
        size = cfg["size"]
        if a.cmd == "supervise":
            assert a.gpu
            reader.GPU_COUNT = 1
            reader.ROOT = root / "runtime"
            reader.ENTRY = ENTRY
            reader.LEASE_MIB = LEASE[size]
            reader.supervise(root, list(a.gpu))
        else:
            if size == "7b":
                reader.MODEL = reader.MODEL_7B
            assert str(reader.MODEL) == cfg["model"]
            work(
                root,
                per_gpu="18GiB" if size == "7b" else "69GiB",
                reference=read(root / "reference.json"),
            )
