"""Independent priority enumeration, including default argmax."""

import itertools, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_stream_probe import guard, gold_labels, read, write


def audit(d):
    f = guard(d / "7b")
    gold = gold_labels(ROOT / read(d / "design.json")["baseline"])
    report = read(d / "report.json")
    rows = {r["uid"]: r for r in report["rows"]}
    p = []
    masks = []

    def answers(v):
        x = v["original"]
        return [
            next(i for i in order if x[i] == max(x))
            for order in itertools.permutations(range(4))
        ]

    for u, r in read(d / "reuse.json").items():
        m = r["M"] if "M" in r else read(f / (u + ".json"))["M"]
        pred = np.array([answers(v) for v in (r["E"], m)])
        ok = (pred == gold[u]).astype(int)
        assert np.allclose(ok.mean(1), [rows[u]["E"], rows[u]["M"]])
        p.append(np.vstack((ok, pred[0] != pred[1])))
        masks.append(r["probe"])
    p = np.stack(p)
    out = {}
    for name, mask in [
        ("all", np.ones(len(p), bool)),
        ("probe", masks),
        ("other", ~np.array(masks)),
    ]:
        x = p[mask].sum(0)
        assert np.allclose(x.mean(1)[:2], report["stats"][name]["totals"])
        out[name] = dict(
            default_E_M_changes=x[:, 0].tolist(),
            order_mean=x.mean(1).tolist(),
            order_net_range=[int(fn(x[1] - x[0])) for fn in (min, max)],
        )
    print(out)
    write(d / "priority_audit.json", out)


if __name__ == "__main__":
    audit(Path(sys.argv[1]))
