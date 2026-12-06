# Dreamcade implementation plan

Build a playable, pixel-based Snake world model using the Apple M2 for all development, collection, smoke tests, and play. The first paid step requires a separate check-in and explicit approval. Never provision a GPU automatically.

## Milestones and layout

1. Build a seeded NumPy game with a configurable square board (default 8), a fixed 64×64 RGB render, distinct head/body/food, and a terminal marker. Collect about 200,000 observations using scripted and random policies. Store complete episodes, requested actions, terminal flags, and offsets in compressed NPZ shards. Split by episode before forming windows. Inspect action coverage and a replay before full collection.
2. Train a three-resolution EDM U-Net on four real context frames, four actions ending in the current command, and one next frame. Embed diffusion and context augmentation levels and actions into residual blocks. Train with context noise, AdamW, EMA, and weighted denoising loss. Use three Euler evaluations per generated frame. Build TOML presets, reproducible checkpoint/resume, JSONL logging, validation, and rollout GIFs. Run tiny CPU/MPS tests before paid training.
3. Play a held-out real seed with arrow keys on the M2. Feed raw generated frames back into the model and display generated FPS. Auto-reseed when a terminal marker appears and support R. Benchmark batch-one generation and display for 200 moves. Target 8 Hz, using widths 32/64/96 initially and 24/48/72 if needed.
4. Stop and report local results, RunPod template and network requirements, upload, training and recovery commands, runtime and cost. After approval only, benchmark and train Snake. Defer Breakout until manual Snake play is satisfactory. Its optional Gymnasium/ale-py collector should combine a pretrained policy and 25% random actions using the same dataset and player interfaces.

Game, data, model, training, evaluation, and play live in dreamcade/. Presets live in configs/ and tests in tests/. The README gives reproducible commands. Keep datasets, caches, GIFs and checkpoints out of Git.

## Training and spending

Preload all unpacked observations as uint8 on one H100 SXM 80 GB, plus actions, offsets, flags, and window indices. Compare batches 256/512/1024 in eager and torch.compile with AdamW learning rates scaled from 1e-4 at batch 64 by the square root of the batch ratio. Time synchronized full BF16 updates. Report targets/sec, memory, compile time and loss stability. Isolate failures. Pick the stable setting with highest projected throughput over the main-run allowance, preferring less memory within 5%. Save portable checkpoints every 1,000 updates or five minutes, and mirror them to the Mac. The full training allowance is an estimate, not a promise of quality.

| Activity | H100 hours | Community at $2.69/h | Secure at $4.39/h |
|---|---:|---:|---:|
| Pilot sweep | 0.5 | $1.35 | $2.20 |
| Main run | 3–5 | $8.07–13.45 | $13.17–21.95 |
| Optional targeted correction | 2 | $5.38 | $8.78 |
| Setup, transfers, and shutdown | 1 | $2.69 | $4.39 |
| Maximum Snake allocation | 8.5 | $22.87 | $37.32 |

Storage is additional. Prefer on-demand Community with public IP for SSH/SCP. Reverify official template runpod-torch-v280 at handoff. Use a 30 GB container and 30 GB /workspace volume. Download and verify artifacts before termination.

## Diagnostics

Compare same-context, same-noise action branches on safe turns, targeting 90% correct heads. Compare foreground overlap with a copy-last-frame baseline, targeting 0.85 mean head/body/food IoU. Inspect raw rollout GIFs for blur and disappearing objects. Measure legal head motion, single head and connected body through 32 steps on safe reference clips, targeting 80% valid clips. Compare at 1, 8, and 32 moves and report collision marker mistakes. Treat random food spawns separately from deterministic motion. Measure FPS and tail latency. Manual keyboard play decides quality.

## Local check-in

Local milestones 1–3 have been implemented. See [measured results](docs/LOCAL_RESULTS.md) and the [RunPod runbook](docs/RUNPOD.md). Paid work is pending explicit approval.
