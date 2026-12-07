#!/usr/bin/env bash
# Run on the Mac while training. A local copy survives loss of the Community host.
set -eu
: "${HOST:?Set HOST to the direct pod IP}" "${PORT:?Set PORT to the external SSH port}"
dst="${1:-runs/downloads/snake}"
mkdir -p "$dst"
remote="${2:-/workspace/neury/runs/snake/latest.pt}"
[[ "$remote" =~ ^/workspace/[a-zA-Z0-9_./-]+$ ]] || { echo "Invalid remote checkpoint path" >&2; exit 2; }
while :; do
    digest=$(ssh -o BatchMode=yes -o ConnectTimeout=8 -p "$PORT" "root@$HOST" \
        "test -f '$remote' && sha256sum '$remote'" 2>/dev/null | awk '{print $1}')
    previous=$(cat "$dst/mirrored.sha256" 2>/dev/null || true)
    if [[ -n "$digest" && "$digest" != "$previous" ]]; then
        if scp -o BatchMode=yes -o ConnectTimeout=8 -P "$PORT" "root@$HOST:$remote" "$dst/latest.pt.partial" &&
           [[ "$(shasum -a 256 "$dst/latest.pt.partial" | awk '{print $1}')" == "$digest" ]]; then
            mv "$dst/latest.pt.partial" "$dst/latest.pt"
            printf '%s\n' "$digest" > "$dst/mirrored.sha256"
            printf 'Verified latest.pt at %s\n' "$(date)"
        fi
    fi
    sleep 30
done
