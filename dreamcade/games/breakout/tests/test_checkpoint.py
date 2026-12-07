import unittest

import torch

from dreamcade.games.breakout.checkpoint_check import ema_model
from neury.model import UNet


class CheckpointTests(unittest.TestCase):
    def test_evaluator_uses_checkpoint_ema(self):
        cfg = {"widths": [8, 16, 24], "action_conditioning": "history"}
        source = UNet.from_config(cfg)
        with torch.no_grad():
            for p in source.parameters():
                p.fill_(0.125)
        result = ema_model({"config": cfg, "ema": source.state_dict()}, "cpu")
        for p in result.parameters():
            self.assertFalse(p.requires_grad)
            self.assertTrue(torch.all(p == 0.125).item())
        self.assertFalse(result.training)
