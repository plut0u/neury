# Breakout training on one H100 SXM

**Approved for one on-demand H100 SXM with a public IP.** No pod is needed for collection, label inspection, the local smoke test or evaluation. The earlier Snake rental is unrelated.

| Allowance | GPU time | Community at $2.69/hr | Secure at $4.39/hr |
|---|---:|---:|---:|
| Pilot, starting from scratch | 15 min | $0.67 | $1.10 |
| Main, resuming the pilot | Up to 180 min | $8.07 | $13.17 |
| Setup, transfer, validation and shutdown | 30 min | $1.35 | $2.20 |
| Planned total | 3 hr 45 min | $10.09 | $16.46 |
| Hard rental ceiling | 4 hr | $10.76 | $17.56 |

Storage is extra. At $0.10/GB/month, 30 GB container plus 30 GB volume for four hours is about $0.03–0.04. Confirm the [GPU offer](https://www.runpod.io/gpu-models/h100-sxm) and [disk rate](https://docs.runpod.io/pods/storage/types) at deployment. This proposal leaves at least $7 of the $25 credit available at the quoted Secure rate. A time-limited Python job does not stop GPU billing.

The December 6 rental used the console-recommended 50 GB container and a 30 GB volume at `/workspace`. RunPod displayed $4.40/hour including storage. The image selected in checkout was `runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404`. SSH confirmed PyTorch 2.8.0+cu128 and one NVIDIA H100 80GB HBM3.

## On the Mac, before any rental

```bash
.venv/bin/python scripts/verify_template.py
.venv/bin/python -m dreamcade.games.breakout.bundle
(cd runs/breakout-bundle && shasum -a 256 -c breakout.tgz.sha256)
```

## Deployment

Prefer one on-demand Community H100 SXM 80 GB with a public IP. If Community has no matching offer, use Secure up to $4.39/hr when four hours including storage costs under $18. Use the official `runpod-torch-v280` PyTorch 2.8.0 template, one GPU, 30 GB container and 30 GB persistent volume at `/workspace`. Register the Mac's SSH public key and enable SSH on TCP 22. Start the four-hour clock at deployment. Record the time and timezone. Reserve the final 15 minutes for download, verification and stopping GPU billing; keep a manual alarm as a fallback. If the console shows an all-in rate of $4.50/hr or higher, pause before deployment.

On the Mac:

```bash
export HOST='<direct-IP>' PORT='<external-SSH-port>'
scp -P "$PORT" runs/breakout-bundle/breakout.tgz{,.sha256} "root@$HOST:/workspace/"
ssh -p "$PORT" "root@$HOST"
```

On the pod:

```bash
set -e
cd /workspace
sha256sum -c breakout.tgz.sha256
mkdir neury-breakout && cd neury-breakout
tar --no-same-owner -xzf ../breakout.tgz
uv venv --system-site-packages --python "$(command -v python3)" .venv
uv pip install --python .venv/bin/python 'numpy>=1.26,<3' 'Pillow>=10,<13'
.venv/bin/python -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.__version__.split("+")[0]=="2.8.0" and torch.cuda.is_available()'
.venv/bin/python -m dreamcade.games.breakout.train preflight --respawn-retries 0 --denoising-steps 3
.venv/bin/python -m dreamcade.games.breakout.train train --max-minutes 15 --respawn-retries 0 --denoising-steps 3
```

The preflight checks the hardware and on-device replay against the original NPZ windows. The pilot trains the actual model with BF16, compilation, batch 256, AdamW at 0.0002 and EMA at 0.999. The H100 preloads the unpacked frames as uint8 (about 10.8 GiB) and indexes episode-safe minibatches on device. This is a larger crop than Snake; Breakout throughput is unmeasured. Inspect the pilot's measured training targets/sec, finite losses, sampled motion and checkpoint before spending the main allowance. If the ball vanishes from predictions or the data loader/preflight fails, diagnose locally. Do not spend the allowance blindly.

If proceeding within the approved budget:

```bash
.venv/bin/python -m dreamcade.games.breakout.train train --max-minutes 180 \
  --resume runs/breakout-main/latest.pt --respawn-retries 0 --denoising-steps 3
```

Use a second Mac terminal for the mirror. Keep the checkpoint and metadata on `/workspace`.

```bash
bash scripts/mirror.sh runs/downloads/breakout-mirror /workspace/neury-breakout/runs/breakout-main/latest.pt
```

After training exits, stop the mirror, copy the final files into a fresh local directory, and verify them:

```bash
set -e
REMOTE=/workspace/neury-breakout/runs/breakout-main
LOCAL=runs/downloads/breakout-main
mkdir -p runs/downloads && test ! -e "$LOCAL"
scp -r -P "$PORT" "root@$HOST:$REMOTE" "$LOCAL"
ssh -p "$PORT" "root@$HOST" "cd '$REMOTE' && sha256sum latest.pt" > "$LOCAL/latest.sha256"
(cd "$LOCAL" && shasum -a 256 -c latest.sha256)
.venv/bin/python -c 'from neury.train import load; p=load("runs/downloads/breakout-main/latest.pt"); assert p["config"]["game"]=="breakout"; print(p["step"],p["dataset"])'
```

Terminate the pod and confirm billing stopped. If backup is incomplete near the ceiling, stop to preserve the volume and ask before any extension. Run the simulator-vs-model baseline on the Mac before fitting any probe or editor. The smoke checkpoint and the data-decoder test do not satisfy that baseline.

## Local checkpoint monitoring

Start the SSH mirror as soon as the pod is reachable, before the pilot. Record the first pilot training timestamp in UTC. On the Mac, use the same frozen validation cases for all checks:

```bash
caffeinate -i .venv/bin/python -u -m dreamcade.games.breakout.monitor \
  --training-start "$PILOT_START_UTC" --respawn-retries 0 --denoising-steps 3
```

The monitor takes hash-verified snapshot copies from the mirror around pilot minutes 15, 60 and 90, with elapsed time measured continuously across pilot and main training. Read each `runs/breakout-monitor/checks/minute-*/quick.json` and its `trend.json` when available. Report the actual snapshot time and update number. Review plateau recommendations while the pod is running. The deployment clock governs the four-hour ceiling.
