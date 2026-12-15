"""Bounded online replay with a fixed per-question timing offset."""

import argparse
import shutil
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_jitter import CHUNKS, DESIGN, PHASES, read, reader, write
from script.measure_recent_bytes import measure
from script.run_deferred_transfer import CAPS, POLICY, freeze, predict, schedule, work

ENTRY = "script/run_jitter.py"


def expected(root, out, cases):
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(measure, [(root, out, k) for k in cases]))
    horizon = max(v["n"] for v in cases.values())
    results = {}
    for w in CAPS:
        drops = schedule(horizon, w)
        predictions = {}
        for k, c in cases.items():
            sizes = read(out / (k + ".json"))["sizes"]
            assert len(sizes) == c["n"]
            triggers = {
                q["start"] + lag for q in c["asks"].values() for _, lag in PHASES
            } | {c["n"]}
            assert min(triggers) >= 192 and max(triggers) == c["n"]
            predictions[k] = predict(sizes, w, triggers, drops)
        results[w] = predictions
    return results


def prepare(root, part):
    assert reader.sha(root / "design.json") == DESIGN
    chunk = root / part
    cases = read(root / "cases.json")[part]
    rows = read(chunk / "captures.json")
    assert len(rows) == len(cases) and {r["key"] for r in rows} == set(cases)
    assert all(r == read(root / (r["key"] + ".capture.json")) for r in rows)
    src = Path(read(root / "sources.json")["source"])
    shutil.copyfile(root / "design.json", chunk / "design.json")
    sizes = chunk / "sizes"
    sizes.mkdir(exist_ok=True)
    pred = expected(root, sizes, cases)
    for w, cap in CAPS.items():
        out = chunk / f"gpu-{w}"
        (out / "tapes").mkdir(parents=True)
        for k in cases:
            (out / "tapes" / k).symlink_to(root / (k + ".tape"))
        write(out / "cases.json", cases)
        write(out / "expected.json", pred[w])
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "clip": read(src / "protocol.json")["clip"],
                "reserve": w,
                "cap": cap,
                "policy": POLICY[w],
                "phases": dict(PHASES),
                "part": part,
            },
        )
        freeze(out, design=DESIGN)
        print(
            part,
            w,
            len(cases),
            sum(r["deferred"]["totals"]["inputs"] for r in pred[w].values()),
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "supervise", "work"])
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--chunk", choices=list(CHUNKS))
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "prepare":
        prepare(root, a.chunk)
    elif a.cmd == "supervise":
        if not a.gpu:
            p.error("pass --gpu")
        reader.ROOT = root / "runtime"
        reader.ENTRY = ENTRY
        reader.GPU_COUNT = 1
        reader.LEASE_MIB = 5120
        reader.supervise(root, list(a.gpu))
    else:
        work(root, PHASES)
