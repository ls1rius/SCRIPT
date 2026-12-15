"""Complete the option-max matched-store baseline without conditioning on hit changes."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_stream_probe import prepare, read, reader, write, packets
from script.report_stream_probe import guard, gold_labels, predict, stats


def build(root):
    assert (
        reader.sha(root / "design.json")
        == "8ddc5e7939d26e6e13082d9f6d67256297d107105bcfeb01d70c283ad573e427"
    )
    cfg = read(root / "design.json")
    alt, base, probe = [ROOT / cfg[a] for a in ("selection", "baseline", "probe")]
    src = ROOT / read(base / "design.json")["source"]
    d = base / "7b"
    old = ROOT / read(base / "design.json")["baseline"] / "7b"
    f = guard(probe / "7b")
    guard(d)
    reader.clean.verify(old)
    b, c = read(old / "candidates.json"), read(d / "candidates.json")
    qs = read(old / "queries.json")
    previous = read(probe / "reuse.json")
    orders = read(alt / "orders.json")
    assert (
        reader.sha(alt / "orders.json")
        == read(ROOT / read(probe / "design.json")["parent"] / "design.json")["orders"]
    )
    archive = read(src / "sealed.json")["results"]
    jobs = {}
    banks = {}
    reuse = {}
    times = {}
    ref = None
    for u, item in orders.items():
        k = item["key"]
        bank = "expanded_" + k
        path = src / "states" / k
        if k not in times:
            assert (
                reader.sha(path) == archive[k]["sha"]
                and (d / "banks" / bank).resolve() == path.resolve()
            )
            times[k] = sorted(packets(path)[1])
        view = lambda a: sorted(times[k][j] for j in item["arms"][a][:16])
        prompt = qs["journal_" + k][u]["prompt"]
        a = c[u]["aliases"]["E"]
        z = read((old if a == "U" else d) / "shards/s0" / (u + ".json"))[
            b[u]["aliases"]["U"] if a == "U" else "E"
        ]
        assert z["presentation"] == view("E")
        candidate = view("M")
        r = dict(key=k, E=z, seq=candidate, probe=u in previous)
        if u in previous:
            assert previous[u] == z
            assert read(probe / "7b/queries.json")[bank][u]["prompt"] == prompt
            r["M"] = read(f / (u + ".json"))["M"]
            assert r["M"]["presentation"] == candidate
        elif candidate == view("E"):
            r["M"] = z
        else:
            banks[bank] = path
            group = jobs.setdefault(bank, {})
            if ref is None:
                group["anchor"] = dict(
                    prompt=prompt, views=dict(matched=z["presentation"])
                )
                ref = dict(uid="anchor", times=z["presentation"], raw=z["raw"])
            group[u] = dict(prompt=prompt, views=dict(M=candidate))
        reuse[u] = r
    assert len(reuse) == 1096 and sum(r["probe"] for r in reuse.values()) == 65
    write(root / "reuse.json", reuse)
    prepare(root, jobs, banks, ref)
    print(len(jobs), sum(map(len, jobs.values())))


def report(root):
    f = guard(root / "7b")
    labels = gold_labels(ROOT / read(root / "design.json")["baseline"])
    reuse = read(root / "reuse.json")
    assert len(reuse) == 1096
    keys = []
    out = []
    rows = []
    for u, r in reuse.items():
        x = r["E"]
        y = r["M"] if "M" in r else read(f / (u + ".json"))["M"]
        assert y["presentation"] == r["seq"] and x["tokens"] == y["tokens"]
        pair = np.stack([predict(i, labels[u]) for i in (x, y)])
        ok = (pair == labels[u]).astype(int)
        out.append(ok)
        keys.append(r["key"])
        rows.append(
            dict(
                uid=u,
                key=r["key"],
                probe=r["probe"],
                E=float(ok[0].mean()),
                M=float(ok[1].mean()),
                tokens=x["tokens"],
                changed=float((pair[0] != pair[1]).mean()),
            )
        )
    mask = np.array([r["probe"] for r in rows])
    result = {}
    for name, idx in [
        ("all", np.ones(len(rows), bool)),
        ("other", ~mask),
        ("probe", mask),
    ]:
        p = np.stack(out)[idx]
        x = p[:, 1] - p[:, 0]
        result[name] = dict(
            n=len(p),
            totals=(p.sum((0, 2)) / 24).tolist(),
            test=stats(np.array(keys)[idx].tolist(), x),
            gain=float((x > 0).sum() / 24),
            loss=float((x < 0).sum() / 24),
        )
    assert result["all"]["totals"][0] == 445.5 and result["probe"]["totals"] == [
        23.0,
        33.0,
    ]
    print(result)
    write(root / "report.json", dict(complete=True, stats=result, rows=rows))


if __name__ == "__main__":
    {"prepare": build, "report": report}[sys.argv[2]](Path(sys.argv[1]))
