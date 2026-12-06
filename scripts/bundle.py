"""Build a small allowlisted upload, including only verified Snake data."""

from pathlib import Path
import json
import tarfile
from dreamcade.data import sha
from dreamcade.pilot import write_toml
from dreamcade.train import config

root = Path(__file__).resolve().parents[1]
out = root / "runs" / "handoff"
out.mkdir(parents=True, exist_ok=True)
preset = config(root / "configs/snake_h100.toml")
bench = json.loads((root / "runs/bench/benchmark.json").read_text())
preset["widths"] = bench["selected_widths"]
write_toml(out / "h100.toml", preset)
path = root / "data/snake"
manifest = json.loads((path / "manifest.json").read_text())
files = [path / "manifest.json"]
for shard in manifest["shards"]:
    p = path / shard["name"]
    if p.parent != path or sha(p) != shard["sha256"]:
        raise SystemExit(f"bad shard {p}")
    files.append(p)
for name in ["dreamcade", "configs", "docs", "scripts", "tests"]:
    files.extend(
        p
        for p in (root / name).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
files.extend(root / n for n in ["README.md", "PLAN.md", "pyproject.toml"])
bundle = out / "dreamcade.tgz"
with tarfile.open(bundle.with_suffix(".tmp"), "w:gz") as tf:
    for p in files:
        tf.add(p, arcname=str(p.relative_to(root)), recursive=False)
    tf.add(out / "h100.toml", arcname="configs/h100_selected_width.toml")
bundle.with_suffix(".tmp").replace(bundle)
digest = sha(bundle)
(out / "dreamcade.tgz.sha256").write_text(digest + "  dreamcade.tgz\n")
print(f"{bundle}  {bundle.stat().st_size:,} bytes  SHA-256 {digest}")
