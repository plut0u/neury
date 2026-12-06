# neury

neury predicts one 64×64 RGB Snake frame from the previous four frames and the player's next command. After a four-frame seed, the pygame window advances entirely through model predictions. The local smoke checkpoint demonstrates the loop. Steering quality needs separate evaluation.

## Try it on this Mac

The Python module is still named `dreamcade`. Run the commands from the repo root. The local environment, full Snake dataset and smoke checkpoint are already built. On a clean checkout, create the environment first.

```bash
uv venv --python 3.12
uv pip install -e '.[play]'
```

On the prepared checkout, start the player.

```bash
.venv/bin/python -m dreamcade play --device mps --checkpoint runs/smoke/latest.pt
```

Use the arrow keys to steer, **R** to draw a new held-out seed, and **Esc** to quit. The window advances at up to 8 generated moves per second and shows actual generated FPS. On a predicted terminal marker it displays the terminal frame, clears both histories, and reseeds. If a weak model misses a collision or loses the snake, press R. There is no simulator fallback or palette correction of generated frames.

## Reproduce the milestones

| Task | Command from the repo root |
|---|---|
| Run unit and integration tests | `.venv/bin/python -m unittest discover -s tests -v` |
| Collect Snake locally | `.venv/bin/python -m dreamcade collect --board-size 8 --frames 200000 --out data/snake` |
| Inspect counts and write a replay GIF | `.venv/bin/python -m dreamcade inspect --data data/snake` |
| Train the tiny model and test a midway reload | `.venv/bin/python -m dreamcade smoke --device auto` |
| Run a short CPU check in a separate directory | `.venv/bin/python -m dreamcade smoke --device cpu --steps 6 --out runs/cpu-check` |
| Continue an existing smoke checkpoint to a total update count | `.venv/bin/python -m dreamcade smoke --resume runs/smoke/latest.pt --steps 4200` |
| Check fixed-seed action branches and long rollouts | `.venv/bin/python -m dreamcade evaluate --checkpoint runs/smoke/latest.pt --clips 32` |
| Benchmark the production model at batch one | `.venv/bin/python -m dreamcade bench --device mps --moves 200` |

The collector requires an empty destination. Use `--out data/snake-12 --board-size 12` to try another board without overwriting this one. The renderer accepts sizes 4–32 and always outputs 64×64 RGB. Smoke training copies one complete production shard into its own dataset. If no production dataset exists, smoke generates a small standalone set. Training refuses to overwrite an existing checkpoint without `--resume`. Use `--out runs/another-smoke` for a fresh experiment. Validation loss, throughput and GIF names are in the run's `metrics.jsonl`. The `latest.pt` file loads on CPU, MPS and CUDA. Use checkpoints from trusted sources.

## Data and model

* **Game.** The mint head moves one cell per action. Green cells form the body and amber is food. A 4×4 magenta corner indicates a collision or a full-board win. An attempted reversal keeps the previous direction. Entering a departing tail cell is legal.
* **Data.** Each compressed shard holds complete episodes. `frames` is uint8 NHWC. `actions` records the requested action and `dones` marks terminal transitions. `offsets` indexes frames. For zero-based episode `i`, its transition arrays begin at `offsets[i] - i`. An episode with T actions has T+1 frames. A seeded 90/5/5 split assigns eligible episodes before creating training windows. The last action in each four-action window causes the target frame.
* **Denoiser.** The 683,299-parameter production U-Net uses widths 32/64/96, residual blocks, skip connections, action embeddings and adaptive GroupNorm. Four stacked RGB frames plus the noisy target give 15 input channels. Training uses EDM preconditioning, independent Gaussian context corruption with an embedded corruption level, weighted denoising loss, AdamW and EMA. Sampling uses three first-order Euler denoiser evaluations. The smoke preset has 47,419 parameters. The design draws on [DIAMOND](https://github.com/eloialonso/diamond) and [GameNGen](https://gamengen.github.io/).
* **Evaluation.** The evaluator branches left, straight and right from identical safe contexts with shared diffusion noise. It computes foreground IoU on non-respawn transitions and compares with copying the last frame. It rolls out without reseeds for 32 moves on held-out safe trajectories, checking head movement, food and connected body cells. Separate true-terminal and live samples measure missed and false reseeds. The counters in `diagnostics.json` show sample sizes. Clips may overlap within the same episode. Manual play decides playability.

## H100 check-in

Follow the [RunPod setup, pilot, training and recovery commands](docs/RUNPOD.md) only after approval. The upload is built locally with `.venv/bin/python scripts/bundle.py`. The pilot compares eager and compiled H100 training with batches 256, 512 and 1024, all reading unpacked device-resident replay. No H100 timing or quality claim has been measured locally.

The [implementation plan](PLAN.md) records milestones, risks, diagnostic targets and the budget. [Local verification results](docs/LOCAL_RESULTS.md) distinguish measured M2 performance from H100 estimates. Atari is deferred until manual Snake play is satisfactory.
