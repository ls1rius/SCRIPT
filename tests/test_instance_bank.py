import unittest
import numpy as np
from script_core.instance_bank import (
    InstanceBank,
    unit,
    pack,
    unpack,
    links,
    spread,
    SIZE,
)
from script.report_instance_vq import retrieve, score


class TestBank(unittest.TestCase):
    def test_code(self):
        x = np.random.default_rng(4).normal(size=(5, 768))
        y = unpack(pack(x))
        self.assertTrue(((unit(x) * y).sum(axis=1) > 0.90).all())
        self.assertEqual(len(pack(x)), 960)
        self.assertEqual(links(y, y), (0, 1, 2, 3))
        self.assertEqual(links(y, -y), (255,) * 4)
        self.assertEqual(links(y, y[[0, 4, 3, 2, 1]]), (3, 2, 1, 0))

    def test_history(self):
        s = InstanceBank()
        rgb = np.zeros((196, 336, 3), np.uint8)
        x = np.random.default_rng(6).normal(size=(5, 768))
        for i in range(259):
            s.push(i * 1000, rgb, x)
            if i in (8, 128, 140, 241):
                s = InstanceBank(bytes(s.data))
        self.assertTrue(SIZE <= 2**20)
        self.assertEqual(len(s.data), SIZE)
        with self.assertRaises(IndexError):
            s.at(2)
        chain, stale = s.chain(258, 1)
        self.assertTrue(stale)
        self.assertEqual(len(chain), 256)
        self.assertIsNone(s.evidence(1))
        for i in spread(s.n, 128):
            self.assertEqual(s.evidence(i)[0], 1000 * i)
        with self.assertRaises(ValueError):
            s.push(0, rgb, x)

    def test_query(self):
        s = InstanceBank()
        rgb = np.zeros((196, 336, 3), np.uint8)
        x = np.random.default_rng(4).normal(size=(5, 768))
        for i in range(4):
            s.push(1000 * i, rgb, x if i == 1 else -x)
        routes, _ = retrieve(s, np.stack([x[3], x[3], -x[3]]))
        self.assertEqual(routes["H"]["time"], 1)
        self.assertEqual(routes["H"]["region"], 2)
        self.assertEqual(routes["C"]["time"], 3)
        q = dict(
            start=300,
            n=4,
            limit=118,
            track=[
                dict(
                    video_frame_number=333,
                    x=1,
                    y=60,
                    width=10,
                    height=10,
                    original_width=100,
                    original_height=100,
                )
            ],
        )
        self.assertEqual(score(q, routes)["H_center"], 1)
        q["track"][0]["video_frame_number"] += 1
        self.assertEqual(score(q, routes)["H"], 0)
