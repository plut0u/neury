"""Small invariants behind the paired action and feature controls."""

import unittest

import numpy as np
import torch

from dreamcade.games.breakout.study_common import DEVICE, actions
from dreamcade.games.breakout.study_probes import key, patch_parts
from dreamcade.games.breakout.study_report import pair
from dreamcade.games.breakout.study_single import Editor


class ScopedStudyTests(unittest.TestCase):
    def test_correction_reaches_only_stored_install_action(self):
        a = np.arange(39) % 4
        alt = a.copy()
        alt[6] = 3
        d = {"actions": a, "paddle_actions": alt}
        for j in range(8, 40):
            x = actions([d], j).cpu().numpy()[0]
            y = actions([d], j, True).cpu().numpy()[0]
            np.testing.assert_array_equal(
                np.flatnonzero(x != y), [6 - (j - 4)] if j <= 10 else []
            )
            self.assertEqual(x[-1], y[-1])

    def test_same_realized_local_norm_and_support(self):
        ed = Editor.__new__(Editor)
        obj = "brick"
        xy = (0, 29)
        stride = 4
        b, t = "mid", 0
        _, _, shape = patch_parts(obj, xy, stride)
        ed.templates = {(b, t, *key(obj, "loss", xy, stride)): torch.ones(3, *shape)}
        z = torch.randn(1, 3, 22, 36, device=DEVICE)
        fake = {
            "targets": {"brick": [5, 0]},
            "brick_labels": (None, None, None),
            "start": 7,
        }
        o = {"wall": np.ones((6, 18), bool)}
        d, r = ed.direction(z, [fake], [o], obj, 7, b, t)
        c, s = ed.direction(z, [fake], [o], obj, 7, b, t, True)
        torch.testing.assert_close(d.norm(), c.norm())
        np.testing.assert_allclose(r, s)
        self.assertTrue(torch.equal(d.abs().sum(1) > 0, c.abs().sum(1) > 0))
        self.assertAlmostEqual(float(d.norm() / z.norm()), float(r[0]), places=5)

    def test_paired_difference_uses_matched_cases(self):
        x = [dict(start=i, episode=i // 2, hit=v) for i, v in enumerate([1, 0, 1, 1])]
        y = [dict(start=i, episode=i // 2, hit=v) for i, v in enumerate([0, 0, 1, 0])]
        self.assertEqual(pair(x, y)["delta_pp"], 50.0)
        with self.assertRaises(AssertionError):
            pair(x, y[::-1])
