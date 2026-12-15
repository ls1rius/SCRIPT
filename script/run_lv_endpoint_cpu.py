"""Paired untimed CPU answer test only on questions where a boundary slot changes."""

from pathlib import Path
import sys, re, time, resource, itertools
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_lv_expand_qa import read, write, reader, packets, frame
from script.run_lv_expand import sources
from script.run_twin_time_cpu import CPUReader
from script.report_mid_ties import inference
from script.audit_lv_answers import verify

QA = ROOT / "workdirs/online-lv-linked-qa-20261214-r1"


def prepare(d):
    spec = read(d / "design.json")
    src = ROOT / spec["source"]
    _, _, dense = sources(src)
    cfg = read(dense / "design.json")
    qfile = ROOT / cfg["source"] / "gpu/queries.json"
    assert (
        reader.sha(qfile) == spec["queries"]
        and reader.sha(src / "sealed.json") == spec["seal"]
    )
    qs = read(qfile)
    assert (
        reader.sha(QA / "7b/frozen_hashes.json")
        == "a96f159a268fda7f0c8f887a9b3e98d57efd715369e652ca489b6cf23ca669a1"
    )
    reader.clean.verify(QA / "7b")
    queries = read(QA / "7b/queries.json")
    choices = read(d / "choices.json")
    assigned = read(src / "assignments.json")
    jobs = {}
    for u, v in assigned.items():
        k = v["key"]
        p = choices[u]
        assert v["times"]["E"] == p["times"][0]
        if p["kind"] != "absolute":
            continue
        question = qs[k][u]
        if not re.search(
            r"\b(?:(?:beginning|start|opening|end|ending|closing) of|video (?:begins|starts|ends|finishes))\b",
            question,
            re.I,
        ):
            continue
        path = src / "states" / k
        sha = read(src / "sealed.json")["results"][k]["sha"]
        assert reader.sha(path) == sha
        _, ts, _ = packets(path)
        extreme = (min if p["absolute"] == 1 else max)(ts)
        base = p["times"][0]
        fixed = base if extreme in base else base[:15] + [extreme]
        prompt = queries["journal_" + k][u]["prompt"]
        assert prompt.startswith(question)
        jobs[u] = dict(
            key=k,
            sha=sha,
            prompt=prompt,
            views=dict(E=sorted(base), Z=sorted(fixed)),
            changed=fixed != base,
        )
    assert len(assigned) == 1096
    write(d / "endpoint_inputs.json", jobs)
    labels = {
        r["uid"]: r["interval"]
        for r in read(ROOT / cfg["labels"])["rows"]
        if not r["clock"] and r["interval"]
    }
    hits = {}
    for u, v in jobs.items():
        if u not in labels:
            continue
        lo, hi = labels[u]
        hits[u] = {
            a: int(any(lo <= t < hi for t in seq)) for a, seq in v["views"].items()
        }
    write(d / "endpoint_hits.json", hits)
    print(
        len(jobs),
        sum(v["changed"] for v in jobs.values()),
        len(hits),
        {a: sum(r[a] for r in hits.values()) for a in "EZ"},
    )


def run(d):
    src = ROOT / read(d / "design.json")["source"]
    jobs = read(d / "endpoint_inputs.json")
    model = CPUReader()
    model.prefix = []
    tokens = [model.processor.tokenizer.encode(x, add_special_tokens=False) for x in "ABCD"]
    assert tokens == [[32], [33], [34], [35]]
    model.letters = [x[0] for x in tokens]
    scores = d / "endpoint_scores"
    scores.mkdir(exist_ok=True)
    done = 0
    for u, v in jobs.items():
        if not v["changed"]:
            continue
        done += 1
        dest = scores / (u + ".json")
        if dest.exists():
            assert list(read(dest)) == list("EZ")
            continue
        path = src / "states" / v["key"]
        assert reader.sha(path) == v["sha"]
        _, ts, refs = packets(path)
        index = dict(zip(ts, refs))
        msg = dict(
            head="Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
            prompts=[v["prompt"]],
            untimed_frames=True,
        )
        out = {}
        for a, seq in v["views"].items():
            assert len(set(seq)) == 16 and seq == sorted(seq)
            images = [frame(index[t]) for t in seq]
            start = time.monotonic()
            r = model.letters_of(msg, [], images)
            r.update(seconds=time.monotonic() - start, presentation=seq)
            assert r["image_tokens"] == 1344 and len(r["raw"]) == 4
            if done == 1 and a == "E":
                assert r["raw"] == model.letters_of(msg, [], images)["raw"]
            out[a] = r
        assert out["E"]["tokens"] == out["Z"]["tokens"]
        write(dest, out)
        write(
            d / "endpoint_progress.json",
            dict(
                done=done,
                at=reader.now(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print(done, u, flush=True)


def report(d):
    jobs = {u: v for u, v in read(d / "endpoint_inputs.json").items() if v["changed"]}
    scores = d / "endpoint_scores"
    assert jobs.keys() == {p.stem for p in scores.glob("*.json")}
    src = ROOT / read(QA / "design.json")["source"]
    eq = ROOT / read(src / "design.json")["eq"]
    gold = {r["uid"]: r["gold"] for r in read(eq / "7b_report.json")["rows"]}
    rows = []
    for u, v in jobs.items():
        out = read(scores / (u + ".json"))
        r = dict(uid=u, key=v["key"], gold=gold[u])
        for a, z in out.items():
            assert z["presentation"] == v["views"][a]
            top = {i for i, x in enumerate(z["raw"]) if x == max(z["raw"])}
            r[a] = sum(
                next(i for i in order if i in top) == gold[u]
                for order in itertools.permutations(range(4))
            )
        rows.append(r)
    keys = [r["key"] for r in rows]
    delta = np.array([r["Z"] - r["E"] for r in rows])
    t = inference(keys, delta)
    t.update(net=t["net"] / 24)
    for f in ("ci", "equal_ci", "leave_one_range"):
        t[f] = [x / 24 for x in t[f]]
    for f in ("pp", "equal_video_pp"):
        t[f] /= 24
    verify(keys, delta, 24, t)
    totals = {a: sum(r[a] for r in rows) / 24 for a in "EZ"}
    print(totals, t)
    write(d / "endpoint_report.json", dict(totals=totals, rows=rows, test=t))


if __name__ == "__main__":
    d = Path(sys.argv[1])
    assert (
        reader.sha(d / "endpoint_design.json")
        == "f31411337e978bc1ea3b014530af4c55f0d6e765c505cce3786b6d534b1cb369"
    )
    {"prepare": prepare, "run": run, "report": report}[sys.argv[2]](d)
