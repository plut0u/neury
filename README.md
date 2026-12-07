# neury

A playable Snake world model. A diffusion U-Net predicts the next 64×64 RGB frame from four previous frames and the player's action. After the initial seed, the pygame player feeds each prediction back into the model.

The model runs faster than the game's 8 Hz tick on an Apple M2. The small smoke checkpoint usually draws food and body segments, but it doesn't reliably steer or recognize collisions. [Benchmark and rollout measurements](docs/LOCAL_RESULTS.md)

## Run locally

From the repository root, create a Python 3.12 environment and install the player. Data and checkpoints are generated locally.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e '.[play]'
python -m neury smoke
python -m neury play --checkpoint runs/smoke/latest.pt
```

If you already have the smoke checkpoint and its matching dataset, skip the training command. Use the arrow keys to steer, **R** to reseed, and **Esc** to quit. A predicted magenta corner marks a terminal frame and triggers a new seed.

After a food pickup, the player expects one new food cell outside the grown snake. If a prediction fails that check, it samples the same move again, up to two extra times. It uses the last prediction if all attempts fail. Pass `--respawn-retries 1` to allow one retry or `--respawn-retries 0` to use the first prediction every time. Training and baseline evaluation always use the original sampler.

## Collect and evaluate

```bash
python -m neury collect --board-size 8 --frames 200000 --out data/snake
python -m neury inspect --data data/snake
python -m neury evaluate --checkpoint runs/smoke/latest.pt --clips 32
python -m neury bench --device mps --moves 200
python -m unittest discover -s tests -v
```

The collector writes complete episodes to compressed NumPy shards in an empty output directory. Board sizes from 4 to 32 render at the same 64×64 resolution. The inspector checks shard hashes and writes a real episode to `data/snake/replay.gif`. To train the smoke model on part of this collection, run the collector before `smoke` on a fresh checkout.

Each episode has one more frame than action. Action `t` takes frame `t` to frame `t+1`, including when Snake ignores a reversal. Train, validation, and test windows come from separate episodes. The evaluator tests three actions from the same starting frames and diffusion noise, then checks whether the predicted head moves to the correct cell.

## Training

The U-Net uses EDM preconditioning, action embeddings, and noise augmentation on the four context frames. Sampling takes three Euler steps per move. See [DIAMOND](https://github.com/eloialonso/diamond) and [GameNGen](https://gamengen.github.io/) for the model designs that informed this implementation.

Presets are in [configs/](configs/). Each run writes losses to `metrics.jsonl`, side-by-side rollout GIFs, and a resumable `latest.pt`. This command continues the smoke run to 5,000 total updates.

```bash
python -m neury smoke --resume runs/smoke/latest.pt --steps 5000
```

For GPU training, see the [single-H100 setup and benchmark commands](docs/RUNPOD.md).

## Breakout

[Data collection and training](dreamcade/games/breakout/README.md) · [Editing experiments and results](RESULTS_BREAKOUT.md#scoped-breakout-editing-results)
