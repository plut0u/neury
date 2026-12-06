# Snake measurements

Apple M2, 16 GB unified memory, Python 3.12, PyTorch 2.8.0. The speed benchmark and gameplay evaluation use different model sizes.

## Player speed

The 683,299-parameter model (widths 32/64/96) generated **45.48 moves/sec** on MPS over 200 moves after warm-up. Median latency was 21.88 ms and p95 was 26.57 ms. Timing included three denoiser calls, transfer to CPU, and pygame display. The weights were untrained. Interactive play is capped at 8 Hz.

## Collection and training

The 8×8 collection contains 200,008 frames across 4,357 episodes in 49 compressed shards (about 9 MiB). Requested directions ranged from 48,745 to 49,133 samples each. The replay includes 16,377 food pickups and 7,086 ignored reversals.

The smoke model has 47,419 parameters. It trained on a 4,100-frame shard with batch size eight for 4,096 updates, resuming from a checkpoint at update 2,048. Fixed-noise validation loss fell from 0.1485 at step 512 to 0.0395 at step 4,096.

## Smoke checkpoint

These samples come from four held-out episodes. The 32-move clips can overlap.

| Measure | Result |
|---|---:|
| Correct next-head position with requested action | 6 of 96 |
| Correct next-head position with shuffled action | 6 of 96 |
| One-step pixel IoU, head / body / food | 0.024 / 0.787 / 1.000 |
| Mean foreground IoU, model / copy-last-frame baseline | 0.604 / 0.523 |
| Clips valid through 1 / 8 / 32 moves | 1 / 0 / 0 of 32 |
| Missed terminal markers | 4 of 4 |
| False terminal markers | 0 of 32 |

The checkpoint reconstructs food and some body segments, but changing the requested action did not improve head accuracy. In a separate experiment on a single repeated board position, the tiny model learned 11 of 12 turns by step 2,700 (0 of 12 under shuffled labels). Run `python scripts/check_action_learning.py --device mps` to reproduce that control.
