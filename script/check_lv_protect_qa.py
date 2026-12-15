"""Check actual packet bytes and all five assignments with independent selection."""

from pathlib import Path
from collections import Counter
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_protect_qa import (
    read,
    reader,
    write,
    DESIGN,
    Wide,
    packets,
    frame,
    sources,
    source,
    HEADER,
)
from script_core.lv_keybits import SIGNS
from script.run_lv_mini_qa import packets as mini_packets
from scipy.linalg import hadamard


def run(root):
    cfg = read(root / "design.json")
    assert reader.sha(root / "design.json") == DESIGN
    hh = ROOT / read(ROOT / cfg["source"] / "design.json")["source"]
    _, _, rs = sources(hh)
    _, mini, _, src = source(rs)
    d = root / "7b"
    reader.clean.verify(d)
    prev = ROOT / cfg["baseline"] / "7b"
    prior = read(prev / "queries.json")
    jobs = read(d / "queries.json")
    candidates = read(d / "candidates.json")
    gate = next(iter(jobs))
    assert gate.startswith("index_") and jobs[gate] == prior[gate]
    assert reader.sha(d / "banks" / gate) == reader.sha(prev / "banks" / gate)
    seen = set()
    total = Counter()
    mat = hadamard(256) / 16
    for k, meta in read(hh / "metrics.json").items():
        name = "wide_" + k
        if name not in jobs:
            continue
        path = d / "banks" / name
        assert reader.sha(path) == meta["sha"]
        bank = Wide.restore(path.read_bytes())
        slots = sorted(range(460), key=bank.ordinal)
        times = []
        raw = []
        tags = []
        _, ts, refs = packets(path)
        used = {
            t for v in jobs[name].values() for seq in v["views"].values() for t in seq
        }
        assert used <= set(ts)
        with path.open("rb") as f:
            for j in slots:
                b = bank.slot(j)[4:]
                ms, n = HEADER.unpack_from(b)
                r = bank.at(bank.ordinal(j))
                assert ms == r[0] and ts[j] == ms / 1000
                times.append(ms / 1000)
                tags.append(
                    r[6:11] if np.count_nonzero(r[6:11]) >= 3 else (-1, *r[1:6])
                )
                raw.append(bytes(b[-384:]))
                if ts[j] in used:
                    p, off, size = refs[j]
                    f.seek(off)
                    assert p == path and size == n and f.read(n) == bytes(b[8 : 8 + n])
                    assert frame(refs[j]).size == (336, 196)
                    total["jpeg"] += 1
        _, orig, _ = mini_packets(mini / "states" / k)
        old = set(orig)
        raw = np.frombuffer(b"".join(raw), np.uint8)
        x = np.column_stack([raw % 16, raw // 16]).reshape(460, 768).astype(float) - 7
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y = (x.reshape(-1, 256) @ mat).reshape(460, 768) * SIGNS
        with np.load(src / "gpu/shards/s0" / (k + ".npz")) as z:
            order = np.argsort(-(z["text"].astype(float) @ y.T), kind="stable")
            ids = z["uids"].tolist()
        for u, o in zip(ids, order.tolist(), strict=True):
            if u not in jobs[name]:
                continue
            j = jobs[name][u]
            assert u not in seen and j["prompt"] == prior["mini_" + k][u]["prompt"]
            seen.add(u)
            h = [i for i in o if times[i] in old][:16]
            add = [i for i in o[:16] if i not in h]
            choices = dict(H=h, W=o[:16])
            for a in "VSX":
                keep = add + h[: min(8, 16 - len(add))]
                for i in h[8:]:
                    if len(keep) == 16:
                        break
                    if a == "V":
                        reject = (x[keep] @ x[i]).max() >= 0.90
                    else:
                        shift = 230 if a == "X" else 0
                        reject = tags[(i + shift) % 460] in [
                            tags[(q + shift) % 460] for q in keep
                        ]
                    if not reject:
                        keep.append(i)
                choices[a] = list(dict.fromkeys(keep + h))[:16]
            aliases = candidates[u]["aliases"]
            assert (
                len(set(map(tuple, j["views"].values())))
                == len(j["views"])
                == len(set(aliases.values()))
            )
            total["views"] += len(j["views"])
            for a, choice in choices.items():
                assert sorted(times[i] for i in choice) == j["views"][aliases[a]]
            for a, b in ["VW", "SW", "SX", "WH", "VH", "VS"]:
                total[a + b] += int(aliases[a] != aliases[b])
    assert len(seen) == 1096 and seen == set(candidates)
    print(total)
    write(
        root / "audit.json",
        dict(
            queries=len(seen), counts=total, frozen=reader.sha(d / "frozen_hashes.json")
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
