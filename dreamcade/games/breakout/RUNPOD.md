# Breakout training on one H100 SXM

The training run used PyTorch 2.8.0+cu128, an H100 SXM 80 GB, a 50 GB container disk and a 30 GB volume mounted at `/workspace`.

## Build the training archive

```bash
.venv/bin/python scripts/verify_template.py
.venv/bin/python -m dreamcade.games.breakout.bundle
(cd runs/breakout-bundle && shasum -a 256 -c breakout.tgz.sha256)
```

## Deployment

Use the `runpod-torch-v280` template with one H100 SXM, a public IP, and an SSH port mapped to TCP 22. The recorded run used `runpod/pytorch:2.2.0-cu1281-torch280-ubuntu2404`.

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

The preflight compares GPU-resident replay windows against the NPZ shards. Training uses BF16, batch 256, AdamW at 0.0002, compilation, and EMA decay 0.999. Resume from the pilot checkpoint with the same dataset and configuration.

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

After verifying the local backup, terminate the pod to release the GPU and volume.

## Local checkpoint monitoring

Start the SSH mirror as soon as the pod is reachable, before the pilot. Record the first pilot training timestamp in UTC. On the Mac, use the same frozen validation cases for all checks:

```bash
caffeinate -i .venv/bin/python -u -m dreamcade.games.breakout.monitor \
  --training-start "$PILOT_START_UTC" --respawn-retries 0 --denoising-steps 3
```

The monitor evaluates verified checkpoints at 15, 60 and 90 minutes from pilot start. Scores, snapshot times and paired changes are written under `runs/breakout-monitor/checks/`.
