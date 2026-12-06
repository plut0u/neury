# Single-H100 runbook

**Approval boundary.** Local work ends before renting a pod. The commands below are for an approved run. No script provisions, stops, or terminates a pod. A finished or failed Python process leaves a running pod billable.

## Before renting

1. From the repo root on the Mac, run the checks below. The bundle script selects widths from the measured M2 benchmark and checks every shard against its manifest. The archive excludes the virtual environment, smoke runs, Git metadata, credentials, and unpacked arrays.

   ```bash
   .venv/bin/python scripts/verify_template.py
   .venv/bin/python scripts/bundle.py
   (cd runs/handoff && shasum -a 256 -c dreamcade.tgz.sha256)
   ```

2. Add your SSH **public** key in RunPod account settings. Open Pods → Deploy. Select one on-demand NVIDIA H100 SXM 80 GB. Prefer Community with a public IP. Verify the offer has public-IP support before renting. If unavailable, check the Secure price and obtain approval for the changed offer. Basic proxied SSH cannot upload with SCP. See [SSH instructions](https://docs.runpod.io/pods/configuration/use-ssh).
3. Select the official **Runpod Pytorch 2.8.0**, ID `runpod-torch-v280`, image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`. Set a **30 GB container disk** and **30 GB volume disk** at `/workspace`. Enable SSH on TCP 22. Jupyter and a network volume are unnecessary. Check the price and start time when deploying.
4. In **Connect → SSH over exposed TCP**, copy the IP and mapped external port. Set these on the Mac. If a non-default key is required, load it into your SSH agent first. Confirm the SSH host fingerprint on initial connection.

   ```bash
   export HOST='<direct-pod-IP>' PORT='<mapped-SSH-port>'
   ssh -p "$PORT" "root@$HOST" hostname
   scp -P "$PORT" runs/handoff/dreamcade.tgz runs/handoff/dreamcade.tgz.sha256 "root@$HOST:/workspace/"
   ssh -p "$PORT" "root@$HOST"
   ```

## Prepare and benchmark on the pod

Run from a fresh volume. Check both the console GPU variant and the actual device. Reuse the template's CUDA-enabled PyTorch. Dreamcade runs directly from the unpacked repo.

```bash
set -e
cd /workspace
sha256sum -c dreamcade.tgz.sha256
mkdir -p dreamcade
tar -xzf dreamcade.tgz -C dreamcade
cd dreamcade
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
uv venv --system-site-packages --python "$(command -v python3)" .venv
uv pip install --python .venv/bin/python 'numpy>=1.26,<3' 'Pillow>=10,<13'
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.__version__.split("+")[0]=="2.8.0" and torch.cuda.is_available()'
.venv/bin/python -m dreamcade preflight --config configs/h100_selected_width.toml
.venv/bin/python -m dreamcade pilot --config configs/h100_selected_width.toml --max-minutes 30
cat runs/pilot/results.json
cat runs/pilot/selected.toml
```

Preflight loads all unpacked uint8 frames, actions, done flags, episode offsets and window indices onto CUDA, verifies windows against disk, and runs a BF16 backward and optimizer step. Training and benchmark workers each preload once per process. They sample and normalize batches on GPU. A 200,008-frame RGB array uses about 2.29 GiB before metadata.

The pilot runs six isolated processes with the same initial weights. Batches 256, 512 and 1024 use learning rates 0.0002, approximately 0.000283 and 0.0004. Each eager or compiled trial gets four warm-up updates and twenty measured updates. The first four include compilation. The report records startup time, targets/sec including optimizer and EMA updates, memory, and loss range. A frame means one next-frame training target. Each variant receives a share of the remaining wall clock. OOMs, timeouts and failures are reported. A failed variant has no credible throughput number.

Trials with nonfinite loss or gradients are excluded, as are trials whose median loss in the final five updates exceeds twice the median in the first five. The selected config maximizes projected targets over three hours after warm-up. Within 5% of the best, the lower-memory variant wins. An all-failed sweep produces no selected config. Stop and diagnose that outcome. The pilot is a throughput comparison. Main training starts clean with the winner.

## Main training and mirrored checkpoints

In another Mac terminal, set the same HOST and PORT, then run the following before training. Keep this terminal running. The mirror verifies each changed checkpoint by SHA-256 before replacing the local copy.

```bash
mkdir -p runs/downloads
scp -r -P "$PORT" "root@$HOST:/workspace/dreamcade/runs/pilot" runs/downloads/
bash scripts/mirror.sh runs/downloads/snake
```

On the pod, start with 15 minutes of main training inside the 3–5 hour allowance. Inspect the first mirrored checkpoint on the Mac with the play command below. If the learned turns or terminal behavior remain poor, inspect the diagnostics and GIFs before investing the remaining hours. Do not leave a billable pod idle waiting for feedback.

```bash
cd /workspace/dreamcade
.venv/bin/python -m dreamcade train --device cuda --config runs/pilot/selected.toml --max-minutes 15
```

Continue from the latest checkpoint. For three hours total use another 165 minutes. For five hours total use 285. After an interruption use the actual remaining allowance.

```bash
.venv/bin/python -m dreamcade train --device cuda --config runs/pilot/selected.toml \
  --resume runs/snake/latest.pt --max-minutes 165
```

Checkpoints contain unwrapped model weights, EMA, AdamW state, step, sample count, device RNG, config, dataset identity, board size and actions. They are atomically replaced at 1,000 steps, five minutes or a clean time-limit exit. A hard interruption can lose the interval since the last completed checkpoint. A device change reseeds the sampling stream. The volume survives a pod stop but is deleted at termination. A lost Community host may also make its volume unavailable. On a replacement host, upload the same bundle, repeat setup, restore the mirrored checkpoint to `runs/snake/latest.pt` and upload `runs/downloads/pilot/selected.toml` to `runs/pilot/selected.toml` before resuming.

## Download, verify, and shut down

On the Mac after training exits, stop the mirror with Ctrl-C, then run these commands.

```bash
mkdir -p runs/downloads/final
scp -r -P "$PORT" "root@$HOST:/workspace/dreamcade/runs/snake" runs/downloads/final/
ssh -p "$PORT" "root@$HOST" 'cd /workspace/dreamcade/runs/snake && sha256sum latest.pt' > runs/downloads/final/snake/latest.sha256
(cd runs/downloads/final/snake && shasum -a 256 -c latest.sha256)
.venv/bin/python -c 'from dreamcade.train import load; print(load("runs/downloads/final/snake/latest.pt")["step"])'
```

Verify the files first, then **terminate the pod in RunPod** and confirm billing has stopped. Run diagnostics and keyboard play locally. The Mac already has the matching dataset.

```bash
.venv/bin/python -m dreamcade evaluate --device mps --checkpoint runs/downloads/final/snake/latest.pt --clips 64
.venv/bin/python -m dreamcade play --device mps --checkpoint runs/downloads/final/snake/latest.pt
```

For an intermediate mirrored checkpoint, replace the path with `runs/downloads/snake/latest.pt`.

## Cost envelope

| Activity | Hours | Community GPU | Secure GPU |
|---|---:|---:|---:|
| Pilot | 0.5 | $1.35 | $2.20 |
| Main training | 3–5 | $8.07–13.45 | $13.17–21.95 |
| Optional correction | Up to 2 | $5.38 | $8.78 |
| Setup, transfer, evaluation and shutdown | Up to 1 | $2.69 | $4.39 |
| Maximum Snake allocation | 8.5 | $22.87 | $37.32 |

These are estimates at the published [Community $2.69/hr and Secure $4.39/hr rates](https://www.runpod.io/gpu-models/h100-sxm). GPU supply and direct IP availability depend on the offer. Verify at deployment. Disk charges are additional. RunPod lists running container and volume disks at $0.10/GB/month each, roughly $0.07 combined for 60 GB over 8.5 hours. Stopped-volume rates differ. [Storage pricing and lifecycle](https://docs.runpod.io/pods/storage/types)

Count from deployment through termination. Per-process time limits do not cap the account bill. Do not exceed the 8.5-hour Snake allowance or $50 total credit. Atari requires a separate estimate and approval.
