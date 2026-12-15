"""Read a pinned initial state with explicit, counterbalanced frame references."""

import hashlib, resource, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from script.run_twin_time_cpu import (
    CPUReader,
    read,
    write,
    reader,
    INFO,
    YUV,
    start,
    Image,
    rgb,
)


def run(d):
    src = ROOT / read(d / "design.json")["source"]
    jobs = {
        k: v for k, v in read(src / "cpu_inputs.json").items() if len(v["options"]) == 2
    }
    assert len(jobs) == 14
    pins = read(src / "pins.json")
    scores = d / "scores"
    scores.mkdir(exist_ok=True)
    model = CPUReader()
    model.letters = model.all_letters[:2]
    for n, (k, j) in enumerate(jobs.items(), 1):
        dest = scores / (k + ".json")
        if dest.exists():
            assert list(read(dest)) == ["Z1", "Z2", "R1", "R2"]
            continue
        f = src / "pins" / k
        assert reader.sha(f) == pins[k]
        assert j["arms"]["Z"][0] == [0, 9] and j["arms"]["Z"][1][0] > 0
        assert j["arms"]["R"] == j["arms"]["Z"][::-1]
        prompt = (
            j["question"]
            + "\n"
            + "\n".join(f"{l}. {o}" for l, o in zip("AB", j["options"]))
        )
        old = read(src / "cpu_scores" / (k + ".json"))
        out = {}
        for a in "ZR":
            images = []
            with f.open("rb") as fp:
                for i, pos in j["arms"][a]:
                    fp.seek(start(pos))
                    assert INFO.unpack(fp.read(INFO.size))[0] == i
                    images.append(Image.fromarray(rgb(fp.read(YUV))))
            hashes = [hashlib.sha256(im.tobytes()).hexdigest() for im in images]
            assert hashes == old[a]["hashes"]
            for c, word in enumerate(["", "first", "second"]):
                if not c and n != 1:
                    continue
                msg = dict(
                    head="Answer the multiple-choice question using the video frames. Respond with just the letter of the correct option.",
                    prompts=[
                        (
                            f"The {word} frame shows the start of the video.\n"
                            if c
                            else ""
                        )
                        + prompt
                    ],
                    untimed_frames=True,
                )
                t = time.monotonic()
                r = model.letters_of(msg, [], images)
                r.update(seconds=time.monotonic() - t, hashes=hashes, prompt=msg)
                assert r["image_tokens"] == 168 and len(r["raw"]) == 2
                if c:
                    out[a + str(c)] = r
                else:
                    assert r["raw"] == old[a]["raw"]
                    write(d / ("anchor" + a + ".json"), r)
        assert len({v["tokens"] for v in out.values()}) == 1
        write(dest, out)
        write(
            d / "progress.json",
            dict(
                done=n,
                at=reader.now(),
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            ),
        )
        print(n, k, flush=True)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
