"""Check exposed inputs against both previous writers without loading new outputs."""

from pathlib import Path
import sys
import numpy as np
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import read, write, sources, reader


def run(root):
    tw, _, _, meta = sources(root)
    d = root / "7b"
    reader.clean.verify(d)
    cases = read(d / "cases.json")
    old = read(tw / "7b/cases.json")
    audit = read(root / "audit.json")
    assert cases.keys() == old.keys() == audit.keys()
    groups = {}
    for uid, q in meta.items():
        g = groups.setdefault(q["task"], Counter())
        g["pairs"] += 1
        g["overlap_pairs"] += any(audit[uid + "_" + b]["overlap"] for b in "AB")
        for b in "AB":
            k = uid + "_" + b
            prior = old[k]
            images = np.load(tw / "7b/frames" / (k + ".npy"))
            c = cases[k]
            arr = np.load(d / "frames" / (k + ".npy"))
            idx = c["arms"]
            assert len(arr) == 4
            for a in ("PL", "DL"):
                assert np.array_equal(arr[idx[a]], images[prior["arms"][a]])
            assert (
                sorted(idx["A"] + idx["B"])
                == sorted(idx["X"] + idx["Y"])
                == list(range(4))
            )

            def stamps(a):
                return [c["ordinals"][j] for j in idx[a]]

            for a in "AB":
                i, j = stamps(a)
                assert i + 1 == j
            p, s = stamps("A")[0], stamps("B")[0]
            assert stamps("X") == sorted([p, s + 1]) and stamps("Y") == sorted(
                [s, p + 1]
            )
            if q["evidence_intervals"]:
                g["annotated"] += 1
                for a in idx:
                    hit = all(
                        any(lo <= i / 4 <= hi for i in stamps(a))
                        for lo, hi in q["evidence_intervals"][b]
                    )
                    assert hit == audit[k]["hits"][a]
                    g[a] += hit
    print(groups)
    write(root / "checked.json", groups)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
