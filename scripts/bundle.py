"""Package the source and checksum-verified Snake shards for a training pod."""

from pathlib import Path
import json
import tarfile
from neury.data import sha
from neury.pilot import write_toml
from neury.train import config

root = Path(__file__).resolve().parents[1]
out = root / "runs" / "bundle"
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
for name in ["neury", "configs", "docs", "scripts", "tests"]:
    files.extend(
        p
        for p in (root / name).rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    )
files.extend(root / n for n in ["README.md", "pyproject.toml"])
bundle = out / "neury.tgz"
with tarfile.open(bundle.with_suffix(".tmp"), "w:gz") as tf:
    for p in files:
        tf.add(p, arcname=str(p.relative_to(root)), recursive=False)
    tf.add(out / "h100.toml", arcname="configs/h100_selected_width.toml")
bundle.with_suffix(".tmp").replace(bundle)
digest = sha(bundle)
(out / "neury.tgz.sha256").write_text(digest + "  neury.tgz\n")
print(f"{bundle}  {bundle.stat().st_size:,} bytes  SHA-256 {digest}")
