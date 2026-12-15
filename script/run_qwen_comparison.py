"""Paired, end-of-video local Qwen 7B reader with exact historical M controls."""
import argparse
import sys
import time
import hashlib
import math
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from script.run_qwen_memory import read, save, sha, verify, verify_batch, leased, load_model
from script.run_stream_probe import replay_packets, matched_frame
from script.report_stream_probe import guard, predict
from script_core.untimed_order import untimed_content
from script_core.qwen_hierarchy import documents, rank_memory, select_views, visual_scores, segment_times


def embedder(path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    path = Path(path).resolve(strict=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModel.from_pretrained(path, local_files_only=True).eval()

    @torch.inference_mode()
    def encode(texts):
        chunks = []
        for i in range(0, len(texts), 32):
            enc = tokenizer(texts[i:i+32], padding=True, return_tensors="pt")
            if enc.input_ids.shape[1] > 512:
                raise ValueError("BGE input too long")
            v = model(**enc).last_hidden_state[:, 0]
            chunks.append(torch.nn.functional.normalize(v).numpy())
        return np.concatenate(chunks)
    return encode


def read_memory(d, key, digest, bank):
    folder = d/key
    f = folder/"sealed.json"
    assert sha(f) == digest
    memory = read(f)
    assert [c["times"] for c in memory["clips"]] == segment_times(bank["20"])
    for name in set(c["call"] for c in memory["clips"]):
        verify_batch(folder/name)
    for w in memory["windows"]:
        if w["span"][1]-w["span"][0] == 1:
            assert w["parsed"] == [0]
            continue
        verify_batch(folder/f"scene-{w['span'][0]:04}")
    return memory


def prepare(d):
    start = time.monotonic()
    verify(d, "writer.sha")
    cfg = read(d/"design.json")
    assert not cfg["smoke"] and read(d/"control/queue_status.json")["state"] == "complete"
    q = Path(cfg["cohort"])
    assert sha(q/"cohort.json") == read(q/"cohort_seal.json")["cohort"]
    cohort = read(q/"cohort.json")
    banks = read(d/"banks.json")
    streams = read(d/"seal.json")["streams"]
    assert set(banks) == set(streams) == {x["key"] for x in cohort.values()}
    old = Path(cfg["baseline"])/"7b"
    folder = guard(old)
    queries = read(old/"queries.json")
    alt = Path(read(Path(cfg["access"])/"design.json")["text"])
    text_seal = read(alt/"seal.json")
    assert sha(alt/"jobs.json") == text_seal["jobs"] and sha(alt/"text.npz") == text_seal["sha"]
    jobs = read(alt/"jobs.json")
    with np.load(alt/"text.npz") as z:
        features = dict(zip(z["texts"].tolist(), z["features"].astype(float)))
    encode = embedder(cfg["encoder"])
    plans, costs = {}, {}
    for k, bank in banks.items():
        memory = read_memory(d, k, streams[k], bank)
        clips = memory["clips"]
        costs[k] = dict(clips=len(clips), bad=sum(not x["valid"] for x in clips),
                        scenes=len(memory["scenes"]), mentions=sum(len(x["entities"]) for x in clips),
                        fallback=sum(w["parsed"] is None for w in memory["windows"]),
                        bytes=(d/k/"sealed.json").stat().st_size)
        docs = encode(documents(memory))
        ids = [u for u, r in cohort.items() if r["key"] == k]
        qvec = encode([cohort[u]["question"] for u in ids])
        f = Path(bank["source"])
        assert sha(f) == bank["sha"]
        with np.load(f) as z:
            ts = z["ts"].astype(float)/1000
            images = z["keys"].astype(float)
        for u, vector in zip(ids, qvec, strict=True):
            question = cohort[u]["question"]
            assert queries["stream_"+k][u]["prompt"] == question
            scores = visual_scores(images, np.stack([features[t] for t in jobs[u]["text"]]))
            baseline = sorted(ts[np.argsort(-scores, kind="stable")[:16]].tolist())
            ref = folder/(u+".json")
            assert baseline == read(ref)["M"]["presentation"]
            ranks = rank_memory(memory, docs, vector)
            sim = dict(zip(ts.tolist(), scores.tolist()))
            routes = {a: select_views(clips, ranks[a], sim) for a in "FH"}
            plans[u] = dict(key=k, question=question, M=baseline, reference=sha(ref),
                            F=routes["F"]["times"], H=routes["H"]["times"],
                            ranks=ranks, routes=routes, source=streams[k],
                            candidates=[[t, sim[t]] for t in bank["20"]])
    assert len(plans) == len(cohort) == 276
    save(d/"plan.json", plans)
    save(d/"prepared.json", dict(plan=sha(d/"plan.json"), seconds=time.monotonic()-start,
                                  costs=costs, encoder=sha(Path(cfg["encoder"])/"model.safetensors")))


HEAD = "Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option."


def answer(d, status):
    import torch
    start = time.monotonic()
    cfg = read(d/"design.json")
    banks = read(d/"banks.json")
    assert sha(d/"plan.json") == read(d/"prepared.json")["plan"]
    plans = read(d/"plan.json")
    proc, model = load_model(cfg, low_memory=True, resident_layers=12)
    base = Path(cfg["baseline"])/"7b"
    raw = d/"qa/raw"
    raw.mkdir()
    previous = None
    digests = {}
    for i, (u, row) in enumerate(plans.items()):
        k = row["key"]
        if k != previous:
            tape = base/"banks"/("stream_"+k)
            assert sha(tape) == banks[k]["tape_sha"]
            _, ts, refs = replay_packets(tape)
            by_time = dict(zip(ts, refs))
            previous = k
        f = base/"shards/s0"/(u+".json")
        assert sha(f) == row["reference"]
        old = read(f)["M"]
        text = proc.apply_chat_template([dict(role="system", content=HEAD),
            dict(role="user", content=untimed_content(16, row["question"]))],
            tokenize=False, add_generation_prompt=True)
        for a in ("MFH" if i == 0 else "FH"):
            if a != "M" and (row[a] == row["M"] or (a == "H" and row[a] == row["F"])):
                continue
            tick = time.monotonic()
            frames = [matched_frame(by_time[t]) for t in row[a]]
            checks = [hashlib.sha256(im.tobytes()).hexdigest() for im in frames]
            enc = proc(text=[text], images=frames, return_tensors="pt")
            tokens = enc.input_ids.shape[1]
            assert tokens == old["tokens"] and int((enc.input_ids == model.config.image_token_id).sum()) == 1344
            dest = raw/f"{u}-{a}"
            save(dest.with_suffix(".input.json"), dict(times=row[a], text=text, images=checks,
                                                       ids=enc.input_ids.tolist()))
            loaded = time.monotonic()
            with torch.inference_mode():
                logits = model(input_ids=enc.input_ids.cuda(), attention_mask=enc.attention_mask.cuda(),
                    pixel_values=enc.pixel_values.cuda().bfloat16(),
                    image_grid_thw=enc.image_grid_thw.cuda(), logits_to_keep=1).logits[0,-1].float()
                letters = logits[[32,33,34,35]].tolist()
            assert all(map(math.isfinite, letters))
            save(dest.with_suffix(".output.json"), dict(original=letters, tokens=tokens, image_tokens=1344,
                seconds=time.monotonic()-loaded, prep=loaded-tick, unrestricted=int(logits.argmax())))
            if a == "M":
                assert letters == old["original"], (letters, old["original"])
            digests[dest.name] = {s: sha(dest.with_suffix("."+s+".json")) for s in ("input","output")}
        status("reading", completed=i+1, planned=len(plans), uid=u)
    save(d/"qa/done.json", dict(hashes=digests, seconds=time.monotonic()-start,
                                 peak_mib=torch.cuda.max_memory_allocated()//2**20))


def summarize(rows):
    correct = {a: np.array([[int(i == r["gold"]) for i in r["pred"][a]]
                             for r in rows.values()]) for a in "MFH"}
    result = dict(n=len(rows), tokens=float(np.mean([r["tokens"] for r in rows.values()])))
    for a, c in correct.items():
        times = [r["measured"][a] for r in rows.values() if a in r["measured"]]
        result[a] = dict(correct=float(c.sum()/24), first=int(c[:, 0].sum()),
                         fresh=len(times), seconds=float(np.mean(times)) if times else None)
    for a, b in ("HF", "HM", "FM"):
        diff = correct[a]-correct[b]
        delta = {}
        for r, z in zip(rows.values(), diff):
            delta[r["key"]] = delta.get(r["key"], 0) + int(z.sum())
        result[a+b] = dict(gain=float((diff > 0).sum()/24), loss=float((diff < 0).sum()/24),
            net=float(diff.sum()/24), videos={k: v/24 for k,v in delta.items()},
            up=sum(v > 0 for v in delta.values()), down=sum(v < 0 for v in delta.values()))
    result["pass"] = all(result[a]["net"] >= 6 and result[a]["up"] > result[a]["down"]
                         for a in ("HF", "HM"))
    return result


def baseline_labels(base):
    # Archived design paths are relative to the project, not the frozen runtime.
    root = Path(base)
    for field in ("sparse", "baseline", "baseline", "source", "eq"):
        root = Path(read(root/"design.json")[field])
    return {str(r["uid"]): r["gold"] for r in read(root/"7b_report.json")["rows"]}


def score(d):
    cfg = read(d/"design.json")
    base = Path(cfg["baseline"])
    folder = guard(base/"7b")
    assert read(d/"qa/control/queue_status.json")["state"] == "complete"
    assert sha(d/"plan.json") == read(d/"prepared.json")["plan"]
    plans = read(d/"plan.json")
    raw = d/"qa/raw"
    digests = read(d/"qa/done.json")["hashes"]
    assert set(f.name for f in raw.iterdir()) == {f"{k}.{s}.json" for k in digests
                                                  for s in ("input", "output")}
    labels = baseline_labels(base)
    rows, expected = {}, set()
    previous = None
    for n, (u, r) in enumerate(plans.items()):
        k = r["key"]
        if previous != k:
            _, ts, refs = replay_packets(base/"7b/banks"/("stream_"+k))
            by_time = dict(zip(ts, refs))
            previous = k
        f = folder/(u+".json")
        assert sha(f) == r["reference"]
        old = read(f)["M"]
        pred, measured, sources = {}, {}, {}
        for a in "MFH":
            src = next(b for b in "MFH" if r[b] == r[a])
            sources[a] = src
            if src != a:
                pred[a] = pred[src]
                continue
            val = old
            if a != "M" or n == 0:
                name = f"{u}-{a}"
                expected.add(name)
                verify_batch_from_done(raw, name, digests[name])
                ip = read(raw/(name+".input.json"))
                val = read(raw/(name+".output.json"))
                assert ip["times"] == r[a] and r["question"] in ip["text"]
                assert ip["images"] == [hashlib.sha256(matched_frame(by_time[t]).tobytes()).hexdigest()
                                         for t in r[a]]
                if a == "M":
                    assert val["original"] == old["original"]
                else:
                    measured[a] = val["seconds"]
            assert val["tokens"] == old["tokens"]
            pred[a] = predict(val, labels[u]).tolist()
        rows[u] = dict(pred=pred, measured=measured, sources=sources, gold=labels[u],
                       tokens=old["tokens"], key=k)
    assert set(digests) == expected and len(rows) == 276
    report = summarize(rows)
    save(d/"cases.json", rows)
    save(d/"report.json", report)
    print(report)


def verify_batch_from_done(raw, name, hashes):
    for s in ("input", "output"):
        assert sha(raw/(name+"."+s+".json")) == hashes[s]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    ap.add_argument("stage", choices=["prepare", "answer", "score"])
    ap.add_argument("--gpu", choices=["01"], required=True)
    args = ap.parse_args()
    root = args.out
    verify(root, "writer.sha")
    if args.stage == "prepare":
        prepare(root)
    elif args.stage == "answer":
        (root/"qa").mkdir()
        leased(root/"qa", args.gpu, read(root/"design.json")["reader_mib"],
               lambda status: answer(root, status))
    else:
        score(root)
