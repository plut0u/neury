"""Exercise pilot orchestration without allocating a GPU or compiling a model."""

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from dreamcade.data import write_json
from dreamcade.pilot import sweep
from dreamcade.train import config


class PilotTests(unittest.TestCase):
    def test_sweep_chooses_only_successful_measured_trials(self):
        class Worker:
            def __init__(self, args, **kwargs):
                self.batch = int(args[args.index("--batch") + 1])
                self.compiled = "--compiled" in args
                self.path = Path(args[args.index("--result") + 1])

            def wait(self, timeout):
                row = dict(
                    batch=self.batch,
                    compiled=self.compiled,
                    lr=1e-4 * (self.batch / 64) ** 0.5,
                )
                if self.batch == 1024:
                    row.update(status="oom")
                else:
                    row.update(
                        status="ok",
                        targets_per_sec=self.batch * (2 if self.compiled else 1),
                        peak_reserved_gib=self.batch / 32,
                        startup_sec=10,
                    )
                write_json(self.path, row)
                return 0

        with (
            tempfile.TemporaryDirectory() as out,
            patch("dreamcade.pilot.subprocess.Popen", Worker),
            patch("builtins.print"),
        ):
            c = config("configs/snake_h100.toml")
            sweep(SimpleNamespace(out=out, max_minutes=30), c)
            results = json.loads((Path(out) / "results.json").read_text())
            self.assertEqual(
                {(r["batch"], r["compiled"]) for r in results},
                {(b, jit) for b in (256, 512, 1024) for jit in (True, False)},
            )
            selected = config(Path(out) / "selected.toml")
            self.assertEqual((selected["batch"], selected["compile"]), (512, True))
            self.assertAlmostEqual(selected["lr"], 1e-4 * 8**0.5)
            with self.assertRaises(FileExistsError):
                sweep(SimpleNamespace(out=out, max_minutes=30), c)
