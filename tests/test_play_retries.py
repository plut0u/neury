import io
import sys
import unittest
from contextlib import redirect_stderr
from unittest.mock import patch

import numpy as np
import torch

from neury.__main__ import main
from neury.evaluation import grid
from neury.game import BODY, FOOD, HEAD, PALETTE
from neury.play import Player, pickup_occupancy


def frame(size, head, body, foods):
    board = np.zeros((size, size), dtype=np.uint8)
    for pos in foods:
        board[pos] = FOOD
    for pos in body:
        board[pos] = BODY
    board[head] = HEAD
    idx = np.arange(64) * size // 64
    return PALETTE[board[idx[:, None], idx]]


def seed_frames(size):
    # Moving right, about to eat at (3, 4).
    return np.stack(
        [frame(size, (3, x), [(3, x - 1), (3, x - 2)], [(3, 4)]) for x in (2, 2, 2, 3)]
    )


def candidate(size, foods):
    rgb = frame(size, (3, 4), [(3, 3), (3, 2), (3, 1)], foods)
    return torch.from_numpy(rgb).permute(2, 0, 1)[None].float() / 127.5 - 1


def player(size=8, **kwargs):
    seed = (seed_frames(size), np.array([1, 1, 1]))
    return Player(
        torch.nn.Identity(), [seed], torch.device("cpu"), board_size=size, **kwargs
    )


class RespawnTests(unittest.TestCase):
    def test_default_redraws_same_move_and_feeds_back_only_last_frame(self):
        size = 13
        p = player(size)
        before = p.ctx.clone()
        valid = candidate(size, [(11, 10)])
        draws = [candidate(size, []), candidate(size, [(0, 0), (1, 0)]), valid]
        with patch("neury.play.generate", side_effect=draws) as sample:
            # Requested reversal is ignored by Snake, so this still triggers pickup.
            img, generated = p.advance(3)
        self.assertTrue(generated)
        self.assertEqual(sample.call_count, 3)
        for call in sample.call_args_list:
            _, ctx, acts, _ = call.args
            torch.testing.assert_close(ctx, before)
            self.assertEqual(acts.tolist(), [[1, 1, 1, 3]])
        self.assertIs(sample.call_args_list[0].args[-1], p.rng)
        self.assertIsNot(sample.call_args_list[1].args[-1], p.rng)
        self.assertEqual(p.hist.tolist(), [[1, 1, 3]])
        torch.testing.assert_close(p.ctx[:, :-1], before[:, 1:])
        torch.testing.assert_close(p.ctx[:, -1], valid)
        np.testing.assert_array_equal(p.current_grid, grid(img, size))

    def test_zero_and_exhausted_budgets_feed_back_raw_sample(self):
        for cap in (0, 1, 2):
            p = player(respawn_retries=cap)
            draws = [candidate(8, []) for _ in range(cap + 1)]
            # Distinguish the raw tensors even though all decode to missing food.
            draws[-1] = draws[-1] + 0.0001
            with patch("neury.play.generate", side_effect=draws) as sample:
                p.advance(1)
            self.assertEqual(sample.call_count, cap + 1)
            self.assertTrue(torch.equal(p.ctx[:, -1], draws[-1]))

    def test_stops_as_soon_as_food_is_legal(self):
        good = candidate(8, [(0, 0)])
        for draws in ([good], [candidate(8, []), good]):
            p = player()
            with patch("neury.play.generate", side_effect=draws) as sample:
                p.advance(1)
            self.assertEqual(sample.call_count, len(draws))

    def test_no_pickup_and_reseed(self):
        p = player()
        with patch("neury.play.generate", return_value=candidate(8, [])) as sample:
            p.advance(0)
        self.assertEqual(sample.call_count, 1)
        p.reseed()
        f = seed_frames(8)
        np.testing.assert_array_equal(p.previous_grid, grid(f[-2], 8))
        np.testing.assert_array_equal(p.current_grid, grid(f[-1], 8))

    def test_food_on_old_tail_is_rejected(self):
        p = player()
        # The generated image omits the old tail and puts food in its cell.
        bad = frame(8, (3, 4), [(3, 3), (3, 2)], [(3, 1)])
        bad = torch.from_numpy(bad).permute(2, 0, 1)[None].float() / 127.5 - 1
        with patch(
            "neury.play.generate", side_effect=[bad, candidate(8, [(1, 1)])]
        ) as sample:
            p.advance(1)
        self.assertEqual(sample.call_count, 2)

    def test_ambiguous_or_winning_pickup_never_requires_food(self):
        older, current = (grid(f, 8) for f in seed_frames(8)[-2:])
        self.assertIsNone(pickup_occupancy(current, current, 1))
        ambiguous = current.copy()
        ambiguous[0, 0] = FOOD
        self.assertIsNone(pickup_occupancy(older, ambiguous, 1))
        full = current.copy()
        full[full == 0] = BODY
        self.assertIsNone(pickup_occupancy(older, full, 1))

    def test_cli_default_choices_and_play_only_scope(self):
        for extra, expected in (([], 2), (["0"], 0), (["1"], 1), (["2"], 2)):
            argv = ["neury", "play", "--checkpoint", "example.pt"]
            if extra:
                argv += ["--respawn-retries", *extra]
            with patch.object(sys, "argv", argv), patch("neury.play.command") as run:
                main()
            self.assertEqual(run.call_args.args[0].respawn_retries, expected)
        for cmd, value in (("play", "3"), ("play", "-1"), ("evaluate", "1")):
            argv = [
                "neury",
                cmd,
                "--checkpoint",
                "example.pt",
                "--respawn-retries",
                value,
            ]
            with (
                patch.object(sys, "argv", argv),
                redirect_stderr(io.StringIO()),
                self.assertRaises(SystemExit) as err,
            ):
                main()
            self.assertEqual(err.exception.code, 2)
