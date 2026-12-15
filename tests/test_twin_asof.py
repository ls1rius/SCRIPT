import unittest, json, random
from script_core.twin_asof import AsOf, ARMS
from script_core.twin_thumbs import IMAGE, COUNT
from script_core.twin_small import MODEL, YUV


class TestAsOf(unittest.TestCase):
    def test_loss(self):
        for a in ARMS:
            s = AsOf(
                "clip",
                a,
                json.dumps(dict(prompts=list(range(33)))).encode(),
                bytes(MODEL),
            )
            rng = random.Random(1)
            current = 0
            starts = []
            for i in range(320):
                if rng.random() < 0.18 and i % 33 != current % 33:
                    current = i
                starts.append(current)
                if i >= 128 and i % 4 == 3:
                    old = sorted(s.ordinal(j) for j in range(COUNT))
                    new = next(
                        (j for j in range(i - 3, i + 1) if j == starts[j]), i - 3
                    )
                    sites = old + [new]

                    def objective(idx):
                        kept = sites[:idx] + sites[idx + 1 :]
                        ranges = [0] + [x // 4 for x in kept]
                        gaps = sum((y - x) ** 2 for x, y in zip(ranges, ranges[1:]))
                        members = [k for k in kept if starts[k] == starts[sites[idx]]]
                        first = not any(k < sites[idx] for k in members)
                        if a == "AE":
                            loss = 2 if not members else int(first)
                        else:
                            loss = sum(
                                starts[t] == starts[sites[idx]]
                                and not any(k <= t for k in members)
                                for t in range(sites[idx], i + 1)
                            )
                        return loss, gaps, -idx

                    expected = set(sites) - {sites[min(range(COUNT), key=objective)]}
                s.push(i, bytes(YUV), bytes(96), current % 33, bytes(IMAGE))
                if i >= 128 and i % 4 == 3:
                    self.assertEqual(expected, {s.ordinal(j) for j in range(COUNT)})
                if i % 39 == 7:
                    s = AsOf.restore(s.encode())
            s.close()
            self.assertEqual(AsOf.restore(s.encode()).header, (a, 80))
