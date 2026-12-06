import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import numpy as np
import torch
from dreamcade.data import Replay, SeedBank, collect
from dreamcade.evaluation import connected, grid, locate
from dreamcade.game import HEAD, PALETTE, Snake
from dreamcade.model import generate, pixels
from dreamcade.pilot import choose, ram_check, scaled_lr, write_toml
from dreamcade.play import Player, keyboard
from dreamcade.train import Trainer, config, generator, validation


class PipelineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.folder = tempfile.TemporaryDirectory()
        cls.path = Path(cls.folder.name)
        collect(cls.path, 1024, seed=101, shard_frames=256)
        cls.r = Replay(cls.path)
        cls.bank = SeedBank(cls.path)
        cls.c = dict(config("configs/smoke.toml"), batch=2, widths=[8, 8, 8])

    @classmethod
    def tearDownClass(cls):
        cls.folder.cleanup()

    def test_shards_windows_and_heldout_seeds(self):
        r = self.r
        self.assertGreater(ram_check(r), 0)
        spans = [set(r.episodes[name]) for name in ("train", "val", "test")]
        self.assertFalse(
            spans[0] & spans[1] or spans[1] & spans[2] or spans[0] & spans[2]
        )
        for name, pool in r.splits.items():
            self.assertEqual(len(pool), sum(e - s - 4 for s, e in r.episodes[name]))
            self.assertTrue((r.actions[pool[:, None] + r.steps] >= 0).all())
        actual = [(f.tobytes(), tuple(a.tolist())) for f, a in self.bank.seeds]
        expected = [
            (
                r.frames[s : s + 4].permute(0, 2, 3, 1).numpy().tobytes(),
                tuple(r.actions[s : s + 3].tolist()),
            )
            for s, e in r.episodes["test"]
        ]
        self.assertCountEqual(actual, expected)

    def test_resume_exact_and_edm(self):
        r, c = self.r, self.c
        tr = Trainer(c, r)
        tr.update()
        pk = self.path / "test.pt"
        tr.save(pk)
        tr.update()
        resumed = Trainer(c, r, pk)
        resumed.update()
        self.assertEqual((tr.step, tr.seen), (resumed.step, resumed.seen))
        for a, b in zip(tr.model.parameters(), resumed.model.parameters()):
            self.assertTrue(torch.equal(a, b))
        for a, b in zip(tr.ema.parameters(), resumed.ema.parameters()):
            self.assertTrue(torch.equal(a, b))
        self.assertEqual(validation(tr), validation(resumed))
        with self.assertRaises(ValueError):
            Trainer(dict(c, lr=0.01), r, pk)
        ctx, acts, _ = r.window(r.splits["test"][:1])
        calls = []
        handle = tr.ema.register_forward_hook(lambda *args: calls.append(1))
        a = generate(tr.ema, ctx, acts, generator(r.device, 123))
        self.assertEqual(len(calls), 3)
        handle.remove()
        b = generate(tr.ema, ctx, acts, generator(r.device, 123))
        self.assertTrue(torch.equal(a, b))
        self.assertTrue(torch.isfinite(a).all())
        self.assertEqual(a.shape, (1, 3, 64, 64))
        self.assertFalse(a.requires_grad)

    def test_training_update_with_compiled_cpu_graph(self):
        eager = Trainer(self.c, self.r)
        compiled = Trainer(self.c, self.r)
        compiled.net = torch.compile(
            compiled.model, backend="aot_eager", fullgraph=True
        )
        torch.testing.assert_close(
            eager.update(), compiled.update(), rtol=2e-5, atol=2e-6
        )
        self.assertGreater(compiled.model.actions.weight.grad.abs().sum().item(), 0)
        for x, y in zip(eager.model.parameters(), compiled.model.parameters()):
            # Normalized convolutions can have near-zero bias gradients. AdamW
            # magnifies roundoff there, so compare the actual backward results.
            torch.testing.assert_close(x.grad, y.grad, rtol=1e-4, atol=1e-6)

    def test_player_autoregression_and_resets(self):
        import pygame as pg
        from types import SimpleNamespace

        r = self.r
        tr = Trainer(self.c, r)
        p = Player(tr.ema, self.bank.seeds, r.device)
        with patch.object(
            Snake, "step", side_effect=AssertionError("simulator leaked into play")
        ):
            sentinel = p.ctx.new_zeros((1, 3, 64, 64))
            with patch("dreamcade.play.generate", return_value=sentinel):
                self.assertTrue(
                    keyboard(pg, SimpleNamespace(type=pg.KEYDOWN, key=pg.K_DOWN), p)
                )
                im, generated = p.advance()
                self.assertTrue(generated)
                self.assertTrue(torch.equal(p.ctx[:, -1], sentinel))
                self.assertEqual(p.hist[0, -1], 2)
            sentinel[:, :, :4, :4] = torch.tensor(
                PALETTE[-1].astype(float) / 127.5 - 1
            )[:, None, None]
            with patch("dreamcade.play.generate", return_value=sentinel):
                p.advance()
                self.assertTrue(p.pending_reset)
                _, generated = p.advance()
                self.assertFalse(generated or p.pending_reset)
            f, a = self.bank.seeds[p.seed_id]
            self.assertTrue(np.array_equal(pixels(p.ctx[:, -1])[0], f[-1]))
            np.testing.assert_array_equal(p.hist.numpy()[0], a)
            p.hist = torch.full_like(p.hist, -1)
            keyboard(pg, SimpleNamespace(type=pg.KEYDOWN, key=pg.K_r), p)
            self.assertTrue((p.hist >= 0).all())
            self.assertFalse(keyboard(pg, SimpleNamespace(type=pg.QUIT), p))

    def test_board_decoder_and_selection(self):
        for size in (4, 8, 13, 32):
            g = Snake(size, 17)
            decoded = grid(g.render(), size)
            self.assertEqual(locate(decoded), g.body[0])
            self.assertTrue(connected(decoded))
            decoded[decoded == HEAD] = 0
            self.assertFalse(connected(decoded))
        rows = [
            dict(status="oom"),
            dict(status="ok", targets_per_sec=100, peak_reserved_gib=20, startup_sec=0),
            dict(status="ok", targets_per_sec=103, peak_reserved_gib=30, startup_sec=0),
        ]
        self.assertEqual(choose(rows)["peak_reserved_gib"], 20)
        self.assertEqual(scaled_lr(1024), 4e-4)
        with self.assertRaises(RuntimeError):
            choose([dict(status="failed")])
        p = self.path / "roundtrip.toml"
        write_toml(p, self.c)
        self.assertEqual(config(p), self.c)
