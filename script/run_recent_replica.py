"""Reacquire and replay a nonoverlapping reserve comparison at three delays."""

import argparse
import shutil
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.capture_recent_video import one
from script.run_recent_video import freeze, read, reader, target, work, write
from script_core.delay_protocol import PILOT, REPLICA, profile

ENTRY = "script/run_recent_replica.py"
DESIGN = "6d092a3818a2f58f24f1b689d51f3c3af4c4a05e9e1499b6026249ad873dc49b"
PHASES = (("E30", 0), ("M60", 30), ("L600", 570))
CHUNKS = {"010": (9, 33460, 63), "014": (14, 36873, 78), "007": (5, 17881, 23)}


def describe(part, src):
    reader.clean.verify(src)
    assert profile(src) == (REPLICA if part == "010" else PILOT)
    base = Path(read(src / "protocol.json")["base"])
    assert read(base / "summary.json")["exact"]
    refs = [r for r in read(base / "captures.json") if r["batch"] == part]
    orig = read(src / "cases.json")
    cases = {}
    for r in refs:
        k = r["key"]
        c = orig[k]
        assert c["n"] == r["n"]
        cases[k] = {
            "n": c["n"],
            "asks": {
                u: {"stem": c["stems"][u], "start": n}
                for u, n in c["early"].items()
                if target(c["stems"][u]) is None
            },
        }
    assert (
        len(cases),
        sum(c["n"] for c in cases.values()),
        sum(len(c["asks"]) for c in cases.values()),
    ) == CHUNKS[part]
    return base, refs, cases


def capture(root, pilot, replica, series):
    assert reader.sha(root / "design.json") == DESIGN
    specs = read(series / "archives.json")
    exclude = {
        r["key"]
        for r in read(Path(read(replica / "protocol.json")["base"]) / "captures.json")
        if r["batch"] == "011"
    }
    configs = {}
    seen = set()
    for part in CHUNKS:
        src = replica if part == "010" else pilot
        base, refs, cases = describe(part, src)
        assert not set(cases) & (seen | exclude)
        seen.update(cases)
        configs[part] = {
            "src": str(src),
            "base": str(base),
            "refs": refs,
            "cases": cases,
        }
    assert len(seen) == 28 and len(exclude) == 12
    write(root / "plan.json", configs)
    allrows = []
    for part, cfg in configs.items():
        dest = root / part
        dest.mkdir(exist_ok=True)
        manifest = dest / "captures.json"
        if manifest.exists():
            allrows.extend(read(manifest))
            continue
        begin = time.monotonic()
        while not (root / (part + ".ready")).is_file():
            if (root / "STOP").exists() or time.monotonic() - begin > 7200:
                raise RuntimeError("no source")
            time.sleep(5)
        archive = root / (part + ".zip.part")
        assert reader.sha(archive) == specs[part]["sha256"]
        with zipfile.ZipFile(archive) as z:
            files = {
                Path(m.filename).stem: m.filename
                for m in z.infolist()
                if m.filename.endswith(".mp4")
            }
            assert set(files) == set(cfg["cases"])
            assert (
                shutil.disk_usage(root).free
                > sum(z.getinfo(f).file_size for f in files.values()) + 10 * 2**30
            )
        with ProcessPoolExecutor(3) as pool:
            group = list(
                pool.map(
                    one,
                    [
                        (root, Path(cfg["base"]), files[r["key"]], r)
                        for r in cfg["refs"]
                    ],
                )
            )
        assert sum(x["n"] for x in group) == CHUNKS[part][1]
        write(manifest, group)
        allrows.extend(group)
        archive.unlink()
    assert len(allrows) == 28 and sum(r["n"] for r in allrows) == 88214
    write(root / "captures.json", allrows)


def prepare(root, part):
    assert reader.sha(root / "design.json") == DESIGN
    d = root / part
    src = Path(read(root / "plan.json")[part]["src"])
    _, refs, cases = describe(part, src)
    rows = read(d / "captures.json")
    assert [r["key"] for r in rows] == list(cases)
    for r, old in zip(rows, refs):
        assert (
            r["n"] == old["n"]
            and r["verified"] == old["accepted"]
            and reader.sha(root / (r["key"] + ".tape")) == r["sha"]
        )
    shutil.copyfile(root / "design.json", d / "design.json")
    for w in (8, 32):
        out = d / f"gpu-{w}"
        out.mkdir()
        (out / "tapes").mkdir()
        for k in cases:
            (out / "tapes" / k).symlink_to(root / (k + ".tape"))
        write(out / "cases.json", cases)
        write(
            out / "protocol.json",
            {
                "at": reader.now(),
                "reserve": w,
                "src": str(src),
                "clip": read(src / "protocol.json")["clip"],
                "part": part,
                "phases": dict(PHASES),
            },
        )
        freeze(out, design=DESIGN)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["capture", "prepare", "supervise", "work"])
    p.add_argument("--out", type=Path, required=True)
    for k in ("pilot", "replica", "series"):
        p.add_argument("--" + k, type=Path)
    p.add_argument("--chunk", choices=list(CHUNKS))
    p.add_argument("--gpu", choices=["0123"])
    a = p.parse_args()
    root = a.out.resolve()
    if a.cmd == "capture":
        capture(root, a.pilot.resolve(), a.replica.resolve(), a.series.resolve())
    elif a.cmd == "prepare":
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
