"""Score independent historical requests after causal per-request decisions."""

from pathlib import Path
import sys, time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.report_twin_luma_history import read, reader, write, History, Small, IDX
from script_core.luma_request import lookup, Y
from script.report_mid_ties import inference
from script.audit_lv_answers import verify


def run(root):
    assert (
        reader.sha(root / "request-design.json")
        == "cedc416a22f77eb5330ffe34405ba9845e26847441ba14bc4413c5362b99c5a1"
    )
    assert (
        reader.sha(root / "gate.json") == read(root / "request-design.json")["source"]
    )
    assert reader.sha(root / "report.json") == read(root / "gate.json")["report"]
    assert reader.sha(root / "sealed.json") == read(root / "report.json")["sealed"]
    assert reader.sha(root / "records.json") == read(root / "sealed.json")["records"]
    cfg = read(root / "design.json")
    sm = ROOT / cfg["action"]
    assert reader.sha(sm / "records.json") == cfg["action_sha"]
    refs = read(sm / "records.json")
    records = read(root / "records.json")
    out = {}
    for a in ("BW", "FT"):
        keys = []
        values = {p: [] for p in "GAI"}
        cpu = dict.fromkeys("GAI", 0.0)
        for r in read(root / "report.json")["rows"]:
            k = r["key"]
            n = r["n"]
            f = root / "states" / (k + "_" + a)
            assert reader.sha(f) == records[k]["arms"][a]["sha"]
            s = History.restore(f.read_bytes())
            t = np.array([s.core.at(i)[0] for i in range(n)])
            jumps = np.array([s.core.at(i)[1] for i in range(n)])
            cost = np.cumsum(jumps)
            run = np.cumsum(jumps >= 24 * Y)
            pixels = {i: bytes(s.buf(j)[IDX.size :]) for j, i in enumerate(s.sites())}
            pixels.update({h[0]: buf for h, buf in s.core.read()})
            prev = np.full(n, -1)
            prev[list(pixels)] = list(pixels)
            prev = np.maximum.accumulate(prev)
            base = (prev >= 0) & (run[prev] == run)
            gates = dict(
                G=base,
                A=base & (t - t[prev] <= 1),
                I=base & (cost - cost[prev] < 24 * Y),
            )
            for p, mask in gates.items():
                tick = time.process_time()
                for i in range(n):
                    j, img = lookup(s, i, p)
                    expect = int(prev[i]) if mask[i] else None
                    assert j == expect and img == pixels.get(expect)
                cpu[p] += time.process_time() - tick
            f = sm / "states" / (k + "_P.bin")
            assert reader.sha(f) == refs[k]["arms"]["P"]["sha"]
            ref = Small.restore(f.read_bytes())
            acts = np.array([i - ref.at(i)[3] for i in range(n)])
            correct = acts[prev] == acts
            keys.extend([r["stem"]] * n)
            for p, mask in gates.items():
                values[p].extend(np.where(mask, np.where(correct, 1, -1), 0))
        totals = {}
        tests = {}
        for p, data in values.items():
            totals[p] = [data.count(i) for i in (1, -1, 0)]
        for penalty in [1, 0.5, 2]:
            utility = {
                p: np.array([2 if x == 1 else int(2 * x * penalty) for x in data])
                for p, data in values.items()
            }
            for p in "GA":
                delta = utility["I"] - utility[p]
                t = inference(keys, delta)
                verify(keys, delta, 1, t)
                tests[str(penalty) + p] = dict(
                    net=t["net"] / 2, ci=[x / 2 for x in t["ci"]], p=t["p"]
                )
        out[a] = dict(totals=totals, tests=tests, cpu=cpu)
        print(a, out[a], flush=True)
    passed = all(
        out["BW"]["tests"]["1" + p]["ci"][0] > 0
        and out["BW"]["tests"]["1" + p]["p"] < 0.05
        for p in "GA"
    )
    write(
        root / "request.json",
        dict(
            complete=True,
            passed=passed,
            design=reader.sha(root / "request-design.json"),
            results=out,
        ),
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
