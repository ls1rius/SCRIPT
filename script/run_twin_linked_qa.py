"""Frozen paired and crossed readout with identical marginal exposure."""

from pathlib import Path
import sys, argparse
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_linked import DESIGN, sources, read, reader, write, Linked, SIZE
from script.run_twin_luma_write_qa import (
    rgb,
    freeze,
    pilot,
    LEASE,
    HEAD,
    INFO,
    YUV,
    normalized,
    credit,
    contrast,
)
from script_core.twin_linked import ARMS

ENTRY = "script/run_twin_linked_qa.py"


def prepare(root):
    tw, _, _, meta = sources(root)
    old = tw / "7b"
    prev = read(old / "cases.json")
    sealed = read(root / "sealed.json")["results"]
    d = root / "7b"
    (d / "frames").mkdir(parents=True)
    cases = {}
    audit = {}
    count = 0
    for uid, q in meta.items():
        for b in "AB":
            k = uid + "_" + b
            path = root / "states" / k
            assert reader.sha(path) == sealed[k]["sha"]
            obj = Linked.restore(path.read_bytes())
            p, dest = sealed[k]["peaks"][:2]
            expected = dict(
                PL=(p, dest),
                DL=(p + 1, dest + 1),
                A=(p, p + 1),
                B=(dest, dest + 1),
                X=(p, dest + 1),
                Y=(dest, p + 1),
            )
            picks = obj.plan()
            slots = sorted(picks["A"] + picks["B"], key=lambda j: obj.info(j)[0])
            assert (
                sorted(slots) == sorted(picks["X"] + picks["Y"])
                and len(set(slots)) == 4
            )
            ids = [obj.info(j)[0] for j in slots]
            times = [obj.info(j)[1] for j in slots]
            assert max(times) < q["t_query"]
            arms = {a: sorted(slots.index(j) for j in v) for a, v in picks.items()}
            pixels = {}
            for a in ARMS:
                assert [ids[j] for j in arms[a]] == sorted(expected[a])
                for j, (r, buf) in zip(picks[a], obj.read(a), strict=True):
                    assert pixels.setdefault(j, buf) == buf
            frames = np.stack([rgb(pixels[j]) for j in slots])
            for j in range(1, 4):
                if ids[j] == ids[j - 1]:
                    assert np.array_equal(frames[j], frames[j - 1])
            c = prev[k]
            assert c["question"] == q["question"] and c["options"] == q["options"]
            before = np.load(old / "frames" / (k + ".npy"))
            ref = read(old / "shards/s0" / (k + ".json"))
            archived = {}
            for a in ("PL", "DL"):
                ix = c["arms"][a]
                assert [c["ordinals"][j] for j in ix] == [ids[j] for j in arms[a]]
                assert a in c["untimed"] and np.array_equal(frames[arms[a]], before[ix])
                archived[a] = ref[a]
            count += len(ARMS) if not cases else len(ARMS) - 2
            cases[k] = dict(
                ordinals=ids,
                times=times,
                arms=arms,
                untimed=ARMS,
                options=q["options"],
                question=q["question"],
                archived=archived,
            )
            np.save(d / "frames" / (k + ".npy"), frames, allow_pickle=False)
            iv = q["evidence_intervals"]
            audit[k] = dict(
                task=q["task"],
                overlap=len(set(ids)) != 4,
                intervals=iv[b] if iv else None,
                hits=(
                    {
                        a: int(
                            all(
                                any(lo <= times[j] <= hi for j in v) for lo, hi in iv[b]
                            )
                        )
                        for a, v in arms.items()
                    }
                    if iv
                    else {}
                ),
            )
    assert len(cases) == 284
    write(root / "audit.json", audit)
    write(d / "cases.json", cases)
    write(
        d / "protocol.json",
        dict(
            at=reader.now(),
            model=str(reader.MODEL_7B),
            lease=LEASE,
            branches=len(cases),
            bytes=SIZE,
            read_bytes=HEAD.size + 6 * INFO.size + 2 * YUV,
            new=count,
        ),
    )
    freeze(d, design=DESIGN)
    reader.clean.verify(d)
    print(count)


def report(root):
    d = root / "7b"
    assert read(d / "control/queue_status.json")["state"] == "complete"
    reader.clean.verify(d)
    tw, _, _, meta = sources(root)
    audit = read(root / "audit.json")
    cases = read(d / "cases.json")
    rows = []
    costs = []
    for uid, q in meta.items():
        sides = []
        overlap = False
        for b in "AB":
            k = uid + "_" + b
            c = cases[k]
            overlap |= audit[k]["overlap"]
            out = read(d / "shards/s0" / (k + ".json"))
            assert list(out) == ARMS and len({v["tokens"] for v in out.values()}) == 1
            for a in ("PL", "DL"):
                assert out[a]["raw"] == c["archived"][a]["raw"]
            sides.append(
                {
                    a: credit(v["raw"], ord(q["answer_" + b.lower()]) - 65)
                    for a, v in out.items()
                }
            )
            for v in out.values():
                assert v["image_tokens"] == 168 and len(v["raw"]) == len(q["options"])
                if v["seconds"] is not None:
                    costs.append(v["seconds"])
        x, y = sides
        rows.append(
            dict(
                task=q["task"],
                uid=uid,
                stem=normalized(q),
                overlap=overlap,
                pair={a: x[a] * y[a] for a in ARMS},
                single={a: float((x[a] + y[a]).mean() / 2) for a in ARMS},
            )
        )
    assert len(costs) == read(d / "protocol.json")["new"]
    stats = {}
    for task in ("HSR", "EOR"):
        g = [r for r in rows if r["task"] == task]
        keys = [r["stem"] for r in g]
        m = {a: np.stack([r["pair"][a] for r in g]) for a in ARMS}
        totals = {a: float(v.sum() / 720) for a, v in m.items()}
        for a in ("PL", "DL"):
            assert totals[a] == read(tw / "report.json")["stats"][task]["totals"][a]
        diff = m["A"] + m["B"] - m["X"] - m["Y"]
        t = contrast(keys, diff)
        stats[task] = dict(
            totals=totals,
            strict={a: int(v.all(1).sum()) for a, v in m.items()},
            single={a: sum(r["single"][a] for r in g) for a in ARMS},
            double_link_test=t,
            mean_link_net=t["net"] / 2,
            mean_link_ci=[v / 2 for v in t["ci95"]],
            no_overlap_net=float(diff[[not r["overlap"] for r in g]].sum() / 1440),
            A_vs_PL=contrast(keys, m["A"] - m["PL"]),
        )
    for r in rows:
        r["pair"] = {a: float(v.mean()) for a, v in r["pair"].items()}
    h = stats["HSR"]
    passed = bool(
        h["double_link_test"]["sign_p"] < 0.05
        and h["mean_link_ci"][0] > 0
        and h["totals"]["A"] > h["totals"]["PL"]
    )
    write(
        root / "report.json",
        dict(
            complete=True,
            passed=passed,
            stats=stats,
            rows=rows,
            seconds=sum(costs),
            calls=len(costs),
        ),
    )
    print(stats)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["prepare", "work", "report"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    root = args.out.resolve()
    assert reader.sha(root / "design.json") == DESIGN
    if args.cmd == "work":
        reader.clean.verify(root)
        pilot.work(root, ARMS, large=False)
    elif args.cmd == "prepare":
        prepare(root)
    else:
        report(root)
