import tempfile, unittest
from pathlib import Path
import numpy as np
import gymnasium as gym, ale_py
from dreamcade.games.breakout.codec import (
    BRICK_COLORS,
    BRICK_Y,
    PADDLE_Y,
    H,
    W,
    objects_from_rgb,
    ram_labels,
    rgb_decode,
    crop,
)
from dreamcade.games.breakout.collect import Game
from dreamcade.games.breakout.protocol import event_index, split_ids


class BreakoutDataTests(unittest.TestCase):
    def test_exact_frame_skip_matches_native_gym(self):
        gym.register_envs(ale_py)
        g = Game()
        native = gym.make(
            "ALE/Breakout-v5",
            frameskip=4,
            repeat_action_probability=0.0,
            full_action_space=False,
        )
        try:
            g.reset(77, 0)
            im, _ = native.reset(seed=77)
            self.assertTrue(np.array_equal(crop(im), g.ep["frames"][0]))
            for i in range(300):
                alive = g.advance(i % 4, 0.25)
                a = g.ep["actions"][-1]
                im, r, end, tr, _ = native.step(a)
                self.assertTrue(np.array_equal(crop(im), g.ep["frames"][-1]))
                self.assertTrue(
                    np.array_equal(native.unwrapped.ale.getRAM(), g.ep["ram"][-1])
                )
                self.assertEqual((r, end or tr), (g.ep["rewards"][-1], not alive))
                if not alive:
                    break
            self.assertTrue(any(g.ep["life_loss"]))
        finally:
            g.env.close()
            native.close()

    def test_ram_bitmap_and_pixel_decoder(self):
        im = np.zeros((H, W, 3), np.uint8)
        ram = np.zeros(128, np.uint8)
        ram[[72, 99, 101]] = [93, 100, 120]
        ram[35] = 64
        ram[0] = 16  # top-left and bottom-right brick
        xy, px, br = ram_labels(ram)
        self.assertEqual(np.argwhere(br).tolist(), [[0, 0], [5, 17]])
        for y, x in np.argwhere(br):
            im[BRICK_Y + 3 * y : BRICK_Y + 3 * y + 3, x * 8 : x * 8 + 8] = BRICK_COLORS[
                y
            ]
        x, y = xy
        im[y : y + 2, x : x + 2] = BRICK_COLORS[0]
        im[PADDLE_Y : PADDLE_Y + 2, px : px + 16] = BRICK_COLORS[0]
        ball, p, w, b, _ = rgb_decode(im)
        self.assertEqual(ball, (*xy, 2, 2))
        self.assertEqual((p, w), (px, 16))
        np.testing.assert_array_equal(b, br)
        im[42:44, 3:5] = BRICK_COLORS[0]
        im[PADDLE_Y : PADDLE_Y + 2, 4:20] = BRICK_COLORS[0]
        balls, paddles, _ = objects_from_rgb(im)
        self.assertEqual((len(balls), len(paddles)), (2, 2))
        ball, p, *_ = rgb_decode(im)
        self.assertIsNone(ball)
        self.assertEqual(p, -1)

    def test_gray_ball_above_bricks(self):
        img = np.zeros((H, W, 3), np.uint8)
        img[:2] = 142
        img[5:7, 20:22] = 142
        self.assertEqual(rgb_decode(img)[0], (20, 5, 2, 2))

    def test_bottom_brick_seam_tracks_red_ball_body(self):
        im = np.zeros((H, W, 3), np.uint8)
        im[31, 48:50] = BRICK_COLORS[-1]
        im[32:34, 48:50] = BRICK_COLORS[0]
        self.assertEqual(rgb_decode(im)[0], (48, 32, 2, 2))
        # A sprite genuinely straddling the boundary keeps its measured origin.
        im[33] = 0
        self.assertEqual(rgb_decode(im)[0], (48, 31, 2, 2))
        # Identical-color ball/paddle overlap has no separately visible ball.
        im[:] = 0
        im[PADDLE_Y : PADDLE_Y + 2, 30:46] = BRICK_COLORS[0]
        self.assertIsNone(rgb_decode(im)[0])

    def test_event_windows_do_not_cross_reset(self):
        with tempfile.TemporaryDirectory() as folder:
            d = Path(folder)
            flags = np.array([0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0], bool)
            done = np.zeros(12, bool)
            done[[5, 11]] = True
            np.savez(
                d / "s.npz",
                episode_ids=[3, 12],
                ball_xy=np.full((14, 2), 45),
                offsets=[0, 7, 14],
                life_loss=flags,
                launch=flags,
                relaunch=flags,
                dones=done,
            )
            v = event_index(
                d,
                dict(shards=[dict(name="s.npz", frames=14)]),
                {"train": [3], "val": [12], "test": []},
            )
            np.testing.assert_array_equal(v["start"], [0, 1, 2, 7, 8, 9])
            np.testing.assert_array_equal(v["life_loss_mask"], [8, 4, 2, 1, 0, 0])
            np.testing.assert_array_equal(v["terminal"], [0, 0, 1, 0, 0, 1])
        sp = split_ids([(i, 10) for i in range(200)])
        self.assertEqual([len(sp[x]) for x in ("train", "val", "test")], [180, 10, 10])
        self.assertEqual(len(set(sp["train"] + sp["val"] + sp["test"])), 200)
