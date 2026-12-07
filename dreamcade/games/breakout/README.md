# Breakout adapter

Run from the neury repository root with its Python environment. Breakout lives in the requested `dreamcade/games/breakout/` directory; the world model, replay-window interface, optimizer, sampler and checkpoint/resume code come from `neury`. The game-specific requirements are for collection/inspection on the Mac. The training pod only needs the existing PyTorch stack.

```bash
uv pip install --python .venv/bin/python -r dreamcade/games/breakout/requirements.txt
.venv/bin/python -m dreamcade.games.breakout.collect --out runs/breakout-prep/pilot --frames 1800 --envs 3 --seed 431
.venv/bin/python -m dreamcade.games.breakout.check_crop
# Open runs/breakout-prep/crop-pilot.png and verify the ball before confirming.
.venv/bin/python -m dreamcade.games.breakout.check_crop --confirm-reviewed
.venv/bin/python -m dreamcade.games.breakout.collect --out data/breakout --frames 300000 --envs 8 --seed 7213
.venv/bin/python -m dreamcade.games.breakout.inspect_data --data data/breakout --out runs/breakout-inspection
.venv/bin/python -m unittest discover -s dreamcade/games/breakout/tests -v
```

Collection refuses a nonempty destination. It finishes all active games after reaching the frame target. Policy weights are verified by SHA-256 and loaded as a PyTorch state dictionary with `weights_only=True`. Every decision flips an independent 25% uniform-exploration coin over NOOP/FIRE/RIGHT/LEFT. The policy branch explicitly issues FIRE while awaiting a serve; all actions are recorded. There is no additional sticky action, hidden reset action or lost-life termination.

The Gymnasium ALE environment runs at internal skip 1 with an explicit four-tick action repeat, ending early only at true termination/truncation. This permits the [CleanRL policy's](https://huggingface.co/cleanrl/BreakoutNoFrameskip-v4-dqn_atari-seed1/tree/e3a4164c72cd7c944eae9d78bf7d3e4cd5351932) four stacked 84×84 gray frames with max pooling over the final two native frames. The model sees only the **final unpooled RGB**, aligned with RAM from exactly that tick. The native-equivalence test steps a separate Gymnasium environment with native `frameskip=4` and checks RAM, RGB, rewards and terminal flags.

## Shards and labels

Each episode stores T+1 NHWC uint8 frames and T requested actions, dones, rewards, native tick counts, random-branch and serve-helper indicators. Dones are true only for game termination or time truncation; both reasons are available separately. `offsets` indexes frames; the corresponding initial action index is `offsets[i]-i`. Full 128-byte RAM, lives, native frame numbers, ball top-left coordinates, paddle left edge and 108 brick bits are stored per observation. The packed brick mask is row-major, six rows of 18 columns, little-endian within each packed byte.

[AtariARI](https://github.com/mila-iqia/atari-representation-learning/blob/a06f52ca3bfafbd8a805254e10ea8f159251a0b4/atariari/benchmark/ram_annotations.py) identifies RAM bytes 99/101 for ball x/y and 72 for paddle x. For all 108 bricks the decoder uses the 36-byte wiring and sprite offsets from [OCAtari's Breakout extractor](https://github.com/k4ntz/OC_Atari/blob/99c874675df6b76a33a80b57776c123fbcd051af/ocatari/ram/breakout.py). Crop native columns `8:152` and rows `29:205:2`. Coordinates stored in `ball_xy` and `paddle_x` use the resulting 144×88 image. The absent ball sentinel is (-1,-1); a ball crossing a side wall can legitimately have a negative x and nonnegative y. RAM presence and optical visibility can differ.

The RGB decoder receives no RAM. It quantizes RGB to the game palette, reads each brick by majority occupation, detects horizontal paddle runs, and looks for small remaining components. The ceiling is masked by position because the ball turns gray above the bricks. The object API retains all ball and paddle candidates for future duplicate-object comparisons. All annotated RGB inspection GIFs use nearest-neighbor enlargement; the data itself contains no labels or HUD overlays.

The episode-disjoint split uses the original seeded 90/5/5 convention. In the inspection output `window-index.npz` stores every eligible start, full-game episode ID, and four-bit masks for life loss, launch and relaunch. Bit 3 is the action producing the target; bits 0–2 are context transitions. Clean defaults exclude all launches, losses and terminal targets. Test-set labels and scores do not enter the actor or denoiser.

## Local smoke and speed

```bash
.venv/bin/python -m dreamcade.games.breakout.train smoke --device mps --steps 12 --respawn-retries 0 --denoising-steps 3
.venv/bin/python -m dreamcade.games.breakout.train bench --device mps --moves 200 --respawn-retries 0 --denoising-steps 3
```

Smoke preloads two training episodes and one each from validation and test. It saves and reloads the shared trainer checkpoint halfway through. For a new smoke run use a fresh `--out`. The untrained production-width benchmark includes MPS synchronization, frame download, scaling and native pygame display. Smoke output is a plumbing check only. [Training runbook and cost ceiling](RUNPOD.md) · [Preregistered predictions and inspection results](../../../RESULTS_BREAKOUT.md).
