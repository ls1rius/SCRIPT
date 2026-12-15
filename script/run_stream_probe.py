"""Frozen 7B job with a previously scored anchor and a restricted shared lease."""

from pathlib import Path
import argparse, sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand_qa import (
    reader,
    read,
    write,
    freeze,
    work,
    packets,
    frame,
    LEASE,
)
from script import gpu_queue


def replay_packets(path):
    if not path.name.startswith("stream_"):
        return packets(path)
    import struct

    end = path.stat().st_size
    times, refs = [], []
    with path.open("rb") as f:
        while f.tell() < end:
            size, t, n = struct.unpack("<III", f.read(12))
            assert size == n + 8 and n > 0 and f.tell() + n <= end
            times.append(t / 1000)
            refs.append((path, f.tell(), n))
            f.seek(n, 1)
    assert times and times == sorted(set(times))
    return len(times), times, refs


def matched_frame(ref):
    if not isinstance(ref, tuple) or not ref[0].name.startswith("stream_"):
        return frame(ref)
    import io
    from PIL import Image
    from script_core.lv_expand import fit, ROOM

    path, offset, n = ref
    with path.open("rb") as f:
        f.seek(offset - 8)
        packet = fit(f.read(n + 8), ROOM)
    with Image.open(io.BytesIO(packet[8:])) as im:
        assert im.size == (336, 196)
        return im.convert("RGB")


def prepare(root, jobs, banks, ref):
    out = root / "7b"
    (out / "banks").mkdir(parents=True)
    for k, p in banks.items():
        (out / "banks" / k).symlink_to(p.resolve(strict=True))
    write(out / "queries.json", jobs)
    write(out / "reference.json", ref)
    write(
        out / "protocol.json",
        dict(
            at=reader.now(),
            size="7b",
            lease=LEASE["7b"],
            model=str(reader.MODEL_7B),
            questions=sum(map(len, jobs.values())),
        ),
    )
    freeze(out, design=reader.sha(root / "design.json"))


def bridge(root):
    assert (
        reader.sha(root / "design.json")
        == "4a17a24a9a7fac4bea0f6e33b8bd986c184854dd2bbab0c0896712997c99cab7"
    )
    cfg = read(root / "design.json")
    baseline = ROOT / cfg["baseline"]
    assert reader.sha(baseline / "report.json") == cfg["baseline_sha"]
    src = ROOT / read(baseline / "design.json")["source"]
    d = baseline / "7b"
    reader.clean.verify(d)
    old = ROOT / read(baseline / "design.json")["baseline"] / "7b"
    reader.clean.verify(old)
    b, c = read(old / "candidates.json"), read(d / "candidates.json")
    qs = read(old / "queries.json")
    jobs = {}
    banks = {}
    reuse = {}
    for u, v in read(ROOT / cfg["parent"] / "inputs.json").items():
        k = v["key"]
        bank = "expanded_" + k
        path = src / "states" / k
        assert (
            reader.sha(path) == v["sha"]
            and (d / "banks" / bank).resolve() == path.resolve()
        )
        assert qs["journal_" + k][u]["prompt"] == v["prompt"]
        a = c[u]["aliases"]["E"]
        z = read((old if a == "U" else d) / "shards/s0" / (u + ".json"))[
            b[u]["aliases"]["U"] if a == "U" else "E"
        ]
        assert z["presentation"] == v["views"]["Q"]
        reuse[u] = z
        banks[bank] = path
        rows = jobs.setdefault(bank, {})
        if len(reuse) == 1:
            rows["anchor"] = dict(
                prompt=v["prompt"], views=dict(matched=z["presentation"])
            )
            ref = dict(uid="anchor", times=z["presentation"], raw=z["raw"])
        rows[u] = dict(prompt=v["prompt"], views=dict(M=v["views"]["M"]))
    assert len(reuse) == 65
    write(root / "reuse.json", reuse)
    prepare(root, jobs, banks, ref)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", choices=["013"])
    a = p.parse_args()
    d = a.out.resolve()
    if a.cmd == "prepare":
        bridge(d)
    elif a.cmd == "supervise":
        assert a.gpu == "013" and ROOT == d / "runtime"
        reader.GPU_COUNT = 1
        reader.ENTRY = "script/run_stream_probe.py"
        reader.LEASE_MIB = LEASE["7b"]
        acquire = gpu_queue.acquire

        def stable(policy, on_wait):
            assert set(policy["preference"]) <= set("013")
            return acquire(
                dict(
                    policy,
                    stable_observations=6,
                    minimum_free_mib=reader.LEASE_MIB + 10240,
                ),
                on_wait,
            )

        gpu_queue.acquire = stable
        reader.supervise(d, list(a.gpu))
    else:
        reader.MODEL = reader.MODEL_7B
        assert str(reader.MODEL) == read(d / "protocol.json")["model"]
        work(
            d,
            per_gpu="18GiB",
            reference=read(d / "reference.json"),
            archive_loader=replay_packets,
            decode_frame=matched_frame,
        )
