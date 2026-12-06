# Local verification

Measured on an Apple M2 with 16 GB unified memory, macOS 26.3.1, Python 3.12 and PyTorch 2.8.0. This report covers local runs only.

## Collection

The 8×8 game produced **200,008 RGB frames**, 195,651 requested actions and 4,357 complete episodes in 49 compressed shards. Direction counts were 48,745 up, 48,960 right, 49,133 down and 48,813 left. There were 16,377 growth events, 117,777 turns and 7,086 ignored reversals. Median episode length was 35 actions and the maximum was 338. The dataset occupies about 9 MiB compressed. The frame target was rounded up to finish the last episode.

Three collection policies produced 2,824 food-seeking episodes, 871 wandering episodes and 662 random episodes. The verification suite replays a seeded fixture action by action and compares every resulting frame to its stored target. The full dataset passed checksum and terminal-boundary inspection. A full CPU preload matched sampled training, validation and test windows to their original NPZ arrays. It contained 165,239 training windows, 8,325 validation windows and 9,258 test windows. The replay arrays used 2,461,030,664 bytes. Open `data/snake/replay.gif` for a real episode.

## Trainer and player

* The MPS smoke run used a complete 4,100-frame shard of the production collection, a 47,419-parameter model and batches of eight. It resumed at step 2,048 and finished at step 4,096, or 32,768 training targets. Fixed-noise validation loss fell from 0.1485 at step 512 to 0.0395 at step 4,096. The final checkpoint is `runs/smoke/latest.pt`. Inspect `runs/smoke/rollout-0004096.gif` for 32 real and generated frames side by side.
* The CPU smoke also trained, saved, reloaded, and generated a GIF. A CPU regression test obtained identical model and EMA weights after the next optimizer step with and without a save/reload.
* The 683,299-parameter production architecture achieved **42.48 generated moves/sec** over 200 warmed-up moves on MPS. Median latency was 21.48 ms and p95 was 30.37 ms. This benchmark used untrained weights, three Euler evaluations, actual Cocoa display, frame download, terminal detection and pygame rendering. The interactive player caps play at 8 Hz.
* The player loaded the trained checkpoint and processed all four arrow keys, manual reseed and Escape as scripted events through the native pygame event queue. An integration test injected a predicted terminal marker and verified automatic reseeding with fresh action and image history. Human play quality remains unassessed.

## Smoke-checkpoint quality

The smoke test split contains four eligible held-out episodes. Starts in the diagnostic sample may overlap. Values below are diagnostic measurements for this small checkpoint.

| Measurement | Result |
|---|---:|
| Correct next head across three safe action branches | 6.25%, 6 of 96 |
| Correct next head when action labels are cycled | 6.25%, 6 of 96 |
| One-step pixel IoU for head / body / food | 0.024 / 0.787 / 1.000 |
| Mean foreground IoU, model / copy-last-frame baseline | 0.604 / 0.523 |
| Valid clips through 1 / 8 / 32 moves | 1 / 0 / 0 out of 32 |
| Missed real terminal markers | 4 of 4 |
| False markers on nonterminal frames | 0 of 32 |

The model reproduces food and much of the body. Predicted heads and turns are unreliable, and the terminal detector only reseeds if the model renders the marker. The lower validation loss and high display throughput do not establish playability. Compare the raw predictions in the GIF and try the player. Manual evaluation should guide further spending.

## Action conditioning control

A separate MPS experiment trained the tiny U-Net on one real Snake state with three distinct safe outcomes. All four input frames were identical across branches, and each of four diffusion noise draws was reused across the three actions. At step 2,700, EMA weights placed the head correctly in 11 of 12 predictions. Cycling the action labels gave 0 of 12. This demonstrates that the conditioning path can learn a turn on a memorized state. Generalization in the smoke checkpoint remains poor. Reproduce with `.venv/bin/python scripts/check_action_learning.py --device mps`.

## H100 readiness

A CPU full-graph compile test using the PyTorch AOT eager backend compares a complete update with eager execution, including loss, gradient norm and parameter gradients. The six-way benchmark orchestration was exercised with simulated trial results on CPU, including OOM exclusion and writing the winning configuration. CUDA memory use, BF16 numerical behavior, compile latency, and H100 training frames/sec still require the approved pilot. The [RunPod runbook](RUNPOD.md) gives the budget, commands and recovery procedure. The first main-training segment is limited to 15 minutes so control quality can be checked early.

The public RunPod API confirmed the template ID, image, SSH port, and rates at check-in. The catalog query did not confirm a rentable Community host with a public IP. Verify a specific offer in the console before deployment. No pod has been created.
