"""Independent nibble, timestamp, retrieval and interval checks on sealed stores."""

from pathlib import Path
import sys, struct
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand import read, reader, sources, write
from script_core.lv_span_key4 import Keyed
from script.audit_lv_answers import verify


def decode(t):
    scale = t[616:640]
    values = []
    for j, byte in enumerate(t[640:]):
        s = scale[j // 16]
        values.extend(((byte % 16 - 7) * s, (byte // 16 - 7) * s))
    return np.array(values, float)


def run(d):
    report = read(d / "report.json")
    assert reader.sha(d / "choices.json") == report["choices"]
    data = read(d / "choices.json")
    _, _, dense = sources(ROOT / read(d / "design.json")["source"])
    cfg = read(dense / "design.json")
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"]
    }
    ref = {r["uid"]: r for r in report["rows"]}
    assert labels.keys() == ref.keys()
    cnt = Counter()
    for k, arms in data["catalogs"].items():
        with np.load(ROOT / cfg["source"] / "gpu/shards/s0" / (k + ".npz")) as z:
            ids = z["uids"].tolist()
            q = z["text"].astype(float)
        for a, c in arms.items():
            obj = Keyed.restore((d / "states" / (k + "_" + a)).read_bytes())
            rec = obj.records()
            buf = obj.unpack()[0]
            tiny = {}
            pairs = []
            for j in range(4096, len(buf), 2048):
                pair = []
                for off in (j, j + 1024):
                    t = buf[off : off + 1024]
                    ordinal, n = struct.unpack_from("<IH", t)
                    assert 0 < n <= 610 and not any(t[6 + n : 616])
                    stamp = int(rec[ordinal]["ms"]) / 1000
                    tiny[stamp] = decode(t)
                    pair.append(stamp)
                pairs.append(pair)
            grid = {}
            for j in range(169):
                slot = obj.images.slot(j)
                stamp = struct.unpack_from("<I", slot, 4)[0] / 1000
                grid[stamp] = np.frombuffer(slot[-768:], np.int8).astype(float)
            pairs = [p for p in pairs if not set(p) & grid.keys()]
            assert pairs == [[c["times"][i] for i in pair] for pair in c["pairs"]]
            vectors = {**tiny, **grid}
            times = sorted(vectors)
            assert times == c["times"]
            mat = np.stack([vectors[t] for t in times])
            scores = (
                (q @ mat.T)
                / np.linalg.norm(mat, axis=1)
                / np.linalg.norm(q, axis=1)[:, None]
            )
            for u, line in zip(ids, scores, strict=True):
                entry = data["chosen"][u][a]
                np.testing.assert_allclose(line, entry["scores"], atol=1e-12)
                rank = dict(zip(times, entry["scores"]))
                all16 = sorted(times, key=lambda t: -rank[t])[:16]
                base = sorted(sorted(grid), key=lambda t: -rank[t])[:16]
                best = max(pairs, key=lambda p: max(rank[t] for t in p))
                p = entry["selected"]
                assert p["J"] == all16 and p["E"] == base and p["K"] == base[:14] + best
                cnt["scored"] += 1
                if u not in labels:
                    continue
                lo, hi = labels[u]
                for m, selected in p.items():
                    assert ref[u][a + m] == int(any(lo <= t < hi for t in selected))
                cnt[a + "_questions"] += 1
                cnt[a + "_J_changed"] += int(set(all16) != set(base))
                cnt[a + "_J_added_hit"] += int(
                    any(t not in grid and lo <= t < hi for t in all16)
                )
                cnt[a + "_K_new_to_grid"] += int(
                    not any(lo <= t < hi for t in grid)
                    and any(lo <= t < hi for t in best)
                )
                cnt[a + "_J_new_to_grid"] += int(
                    not any(lo <= t < hi for t in grid)
                    and any(lo <= t < hi for t in all16)
                )
    assert cnt["S_questions"] == cnt["W_questions"] == 1089
    for name, t in report["tests"].items():
        a, b = name.split("-")
        verify(
            [r["key"] for r in ref.values()], [r[a] - r[b] for r in ref.values()], 1, t
        )
    print(cnt)
    write(d / "verified.json", dict(counts=cnt, report=reader.sha(d / "report.json")))


if __name__ == "__main__":
    run(Path(sys.argv[1]))
