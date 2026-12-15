"""Check the W8 training inputs and packet simulations before fitting a shared ranker."""

import argparse
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.prepare_nlq_train import DESIGN, read, reader, train_cases, write
from script.read_jitter import RecentKey8, top16
from script.run_deferred_transfer import predict, schedule
from script.run_nlq_transfer import tape
from script_core.packet_key8 import DIM, ROOM
from script_core.reserved_index import fit


def verify(root):
    cases, sha, _ = train_cases(root)
    drops = schedule(540, 8)
    keys = set()
    uids = set()
    cnt = Counter()
    hashes = {}
    for j in range(3):
        part = root / f"part-{j}"
        out = part / "gpu-8"
        reader.clean.verify(out)
        assert reader.sha(out / "design.json") == DESIGN
        assert read(out / "control/queue_status.json")["state"] == "complete"
        todo = read(out / "cases.json")
        assert todo == {k: cases[k] for k in sorted(cases)[j::3]}
        assert not keys.intersection(todo)
        keys.update(todo)
        d = out / "shards/s0"
        captures = read(part / "captures.json")
        for v in captures:
            k = v["key"]
            assert v["source"] == sha[k] and v["n"] == 540
            path = part / f"{k}.tape"
            sizes = read(part / "sizes" / f"{k}.json")
            assert sizes["source"] == reader.sha(path) == v["sha"]
            rec = read(d / f"{k}.json")
            state = d / k / "540.bin"
            assert rec["hashes"] == {"540.bin": reader.sha(state)}
            buf = state.read_bytes()
            bank = RecentKey8.restore(buf, 8)
            assert bank.dump() == buf and not bank.pending and bank.n == 540
            assert (
                rec["measurement"]
                == predict(sizes["sizes"], 8, {540}, drops)["deferred"]
            )
            m = rec["measurement"]
            assert len(buf) <= m["peak"] <= 2**20
            cnt.update(m["totals"])
            cnt["peak"] = max(cnt["peak"], m["peak"])
            with path.open("rb") as stream:
                for i, packet in enumerate(tape(stream)):
                    if i in bank.entries:
                        assert fit(packet, ROOM) == bank.entries[i][:-DIM]
            assert i == 539
            assert set(rec["rows"]) == set(cases[k]["asks"])
            for u, row in rec["rows"].items():
                assert u not in uids
                uids.add(u)
                z = row["end"]
                assert z["n"] == 540 and z["times"] == top16(
                    list(bank.entries), z["scores"], range(192)
                )
            hashes[k] = reader.sha(d / f"{k}.json")
    assert len(keys) == len(hashes) == 261 and len(uids) == 1067
    write(
        root / "checked.json",
        {
            "at": reader.now(),
            "complete": True,
            "clips": len(keys),
            "queries": len(uids),
            "counts": cnt,
            "hashes": hashes,
        },
    )
    print(cnt, flush=True)


def watch(root):
    while True:
        states = []
        lines = [
            "# Ego4D NLQ 训练集缓存",
            "",
            reader.now(),
            "",
            "| 分片 | 解码与测量 | 计算检索分数 | 状态 |",
            "|---|---:|---:|---|",
        ]
        for i in range(3):
            part = root / f"part-{i}"
            status = part / "gpu-8/control/queue_status.json"
            cap = part / "progress.json"
            score = part / "gpu-8/shards/s0/progress.json"
            phase = read(status)["state"] if status.exists() else "解码中"
            states.append(phase)
            c = read(cap)["done"] if cap.exists() else 0
            n = read(score)["completed"] if score.exists() else 0
            lines.append(f"| {i} | {c}/87 | {n}/87 | {phase} |")
        complete = states == ["complete"] * 3

        def save(lines=lines):
            tmp = root / "STATUS.tmp"
            tmp.write_text("\n".join(lines) + "\n")
            tmp.replace(root / "STATUS.md")

        save()
        if complete:
            verify(root)
            lines.extend(["", "[核查完成](checked.json)"])
            save()
            return
        if "failed" in states:
            return
        time.sleep(15)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--watch", action="store_true")
    a = p.parse_args()
    (watch if a.watch else verify)(a.out.resolve())
