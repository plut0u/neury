import tempfile
import unittest
from pathlib import Path
import numpy as np
from dreamcade.data import collect
from dreamcade.game import Snake, terminal


class GameTest(unittest.TestCase):
    def test_render_and_replay(self):
        for n in (4, 8, 13):
            a, b = Snake(n, 7), Snake(n, 7)
            for action in [a.direction] * n:
                x, d = a.step(action)
                y, e = b.step(action)
                self.assertTrue(np.array_equal(x, y))
                self.assertEqual((x.shape, x.dtype, d), ((64, 64, 3), np.uint8, e))
                self.assertEqual(d, terminal(x))
                if d:
                    break
            self.assertTrue(d)

    def test_turn_growth_wall_tail(self):
        g = Snake()
        g.body, g.direction, g.food = [(3, 3), (3, 2), (3, 1)], 1, (3, 4)
        g.step(3)
        self.assertEqual((g.body[0], len(g.body), g.direction), ((3, 4), 4, 1))
        g.step(0)
        self.assertEqual(g.body[0], (2, 4))
        g.body, g.direction, g.food = [(1, 1), (1, 2), (2, 2), (2, 1)], 3, (6, 6)
        self.assertFalse(g.step(2)[1])  # departing tail is free
        g.body, g.direction = [(1, 1), (1, 2), (2, 2), (2, 1), (3, 1)], 3
        self.assertTrue(g.step(2)[1])

    def test_dataset_replay(self):
        with tempfile.TemporaryDirectory() as t:
            m = collect(t, 300, 8, 13, 128)
            g = Snake(8, 13)
            for shard in m["shards"]:
                with np.load(Path(t) / shard["name"]) as d:
                    frames, acts, dones = d["frames"], d["actions"], d["dones"]
                    for i, (s, e) in enumerate(
                        zip(d["offsets"][:-1], d["offsets"][1:])
                    ):
                        self.assertTrue(np.array_equal(g.reset(), frames[s]))
                        for j in range(s, e - 1):
                            img, done = g.step(acts[j - i])
                            self.assertEqual(done, dones[j - i])
                            self.assertTrue(np.array_equal(img, frames[j + 1]))
            with self.assertRaises(FileExistsError):
                collect(t, 30)
