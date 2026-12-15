"""Snapshot a question-free 20-view writer from the frozen sampling audit."""
import argparse
from pathlib import Path
import shutil
from script.run_qwen_memory import read, save, sha, verify, replay_packets, segment_times


def freeze(out, smoke):
    cfg = read(Path("configs/qwen_hierarchy.json"))
    trial = Path(cfg["sampling"])
    assert sha(trial/"banks.json") == read(trial/"seal.json")["banks.json"]
    assert read(trial/"report.json")["candidate"] == 20
    q = Path(cfg["cohort"])
    assert sha(q/"cohort.json") == read(q/"cohort_seal.json")["cohort"]
    banks = read(trial/"banks.json")
    assert len(banks) == 20 and set(banks) == {r["key"] for r in read(q/"cohort.json").values()}
    access = read(Path(cfg["access"])/"seal.json")["costs"]
    clips = 0
    for key, b in banks.items():
        tape = Path(cfg["baseline"])/"7b/banks"/("stream_"+key)
        b["tape_sha"] = sha(tape)
        assert b["tape_sha"] == access[key]["stream_sha"]
        assert replay_packets(tape)[1] == b.pop("full")
        clips += len(segment_times(b["20"]))
    cfg.update(smoke=smoke, clips=clips)
    out.mkdir()
    save(out/"design.json", cfg)
    save(out/"banks.json", banks)
    for name in ("script", "script_core"):
        shutil.copytree(name, out/"runtime"/name, ignore=shutil.ignore_patterns("__pycache__"))
    files = [out/"design.json", out/"banks.json"] + sorted((out/"runtime").rglob("*.py"))
    with (out/"writer.sha").open("x") as f:
        for path in files:
            print(sha(path), path.relative_to(out), file=f)
    verify(out, "writer.sha")
    print(out, len(banks), clips)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    freeze(args.out, args.smoke)
