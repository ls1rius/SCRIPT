"""Exchange interval hits for position-matched controls at two display qualities."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from script.audit_codec_hit import inputs as label_inputs
from script.run_codec_cross import LEASE, archive, freeze, read, reader, work, write
from script_core.capacity_exchange import exchange

DESIGN = "82470e0d30ba48430810483ada91a11c21721b642ac3def220807e8920a067ab"
ENTRY = "script/run_codec_exchange.py"


def inputs(root):
    assert reader.sha(root / "design.json") == DESIGN
    spec = read(root / "design.json")
    hitdir = ROOT / spec["source"]
    assert reader.sha(hitdir / "report.json") == spec["report_sha"]
    assert reader.sha(ROOT / "script_core/capacity_exchange.py") == spec["exchange_sha"]
    src, ids, keys, classes = label_inputs(hitdir)
    assert reader.sha(src / "report.json") == spec["cross_sha"]
    for m in LEASE:
        reader.clean.verify(src / m)
    q = read(src / "7b/queries.json")
    jobs = {k: q[k] for k in ("H_gate", "L_gate")}
    loc = ROOT / read(hitdir / "design.json")["labels"]
    bounds = {r["uid"]: r["interval"] for r in read(loc)["rows"]}
    meta = {}
    for u, k, code in zip(ids.tolist(), keys.tolist(), classes[:, 0], strict=True):
        if code not in (1, 2):
            continue
        h = q["L_" + k]["HL_" + u]
        l = q["H_" + k]["LH_" + u]
        assert h["prompt"] == l["prompt"]
        z = exchange(l["views"]["own"], h["views"]["own"], bounds[u])
        assert z and z["gain"] == (code == 2)
        views = z.pop("views")
        for display in ("H_", "L_"):
            jobs.setdefault(display + k, {})[display + u] = {
                "prompt": h["prompt"],
                "views": views,
            }
        meta[u] = {"key": k, "interval": bounds[u], **z}
    assert len(meta) == 122 and len(jobs) == 120 and sum(map(len, jobs.values())) == 246
    assert sum(not r["shift"] for r in meta.values()) == 56
    banks = {k: (src / "7b/banks" / k).resolve(strict=True) for k in jobs}
    assert all((src / "32b/banks" / k).resolve() == v for k, v in banks.items())
    refs = {m: read(src / m / "anchors.json") for m in LEASE}
    return src, jobs, banks, meta, refs


def prepare(root):
    _, jobs, banks, meta, refs = inputs(root)
    write(root / "selection.json", meta)
    for size, lease in LEASE.items():
        d = root / size
        (d / "banks").mkdir(parents=True)
        for key, path in banks.items():
            (d / "banks" / key).symlink_to(path)
        write(d / "reference.json", refs[size]["H"])
        write(d / "anchors.json", refs[size])
        write(d / "queries.json", jobs)
        write(
            d / "protocol.json",
            {
                "size": size,
                "questions": sum(map(len, jobs.values())),
                "lease": lease,
                "at": reader.now(),
                "model": str(reader.MODEL if size == "32b" else reader.MODEL_7B),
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
                archive_loader=archive,
            )
