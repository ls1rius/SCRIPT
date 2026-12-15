import unittest, json
from script_core.twin_small import Small, YUV, MODEL, CAP, SIZE


def new(mode="P", step=4):
    return Small(
        "clip",
        mode,
        step,
        json.dumps(dict(prompts=list(map(str, range(33))))).encode(),
        bytes(MODEL),
    )


class SmallTest(unittest.TestCase):
    def test_winners(self):
        for step in [2, 4]:
            for mode in "PD":
                s = new(mode, step)
                peaks = {}
                key = 0
                for n, jump in enumerate(
                    [
                        0,
                        0,
                        1,
                        2,
                        4,
                        4,
                        5,
                        6,
                        6,
                        1,
                        2,
                        3,
                        7,
                        7,
                        8,
                        10,
                        11,
                        6,
                        1,
                        1,
                        1,
                        0,
                        0,
                    ]
                ):
                    key ^= (1 << jump) - 1
                    s.push(n, bytes([n]) * YUV, key.to_bytes(96, "big"), n // 3)
                    if n:
                        k = (n - 1) // step
                        peaks[k] = max(peaks.get(k, (-1, 0)), (jump, 1 - n))
                    s = Small.restore(s.data)
                    expected = sorted(
                        -v for x, v in sorted(peaks.values(), reverse=True)[:2]
                    )
                    self.assertEqual(sorted(s.info(i)[3] for i in s.slots()), expected)
                s.close()
                for (i, t, z, k), b in Small.restore(s.data).read():
                    self.assertEqual((i, t, b[0]), (k + (mode == "D"),) * 3)
                self.assertEqual(s.version(1)["invalidated_at"], 3)
                self.assertEqual(s.version()["start"], 21)

    def test_ring(self):
        s = new()
        image = bytes(YUV)
        for i in range(CAP + 10):
            s.push(i, image, bytes(96), 2)
        self.assertIsNone(s.version()["start"])
        with self.assertRaises(LookupError):
            s.version(9)
        s.close()
        self.assertEqual(len(s.data), SIZE)
        self.assertEqual([m[0] for m, _ in Small.restore(s.data).read()], [0, 4])
        with self.assertRaises(ValueError):
            s.push(3000, image, bytes(96), 2)
