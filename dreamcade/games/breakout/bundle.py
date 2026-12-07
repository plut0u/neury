"""Prepare a local, checksum-verified training archive. No cloud APIs are called."""

import argparse, json, tarfile
from pathlib import Path
from neury.data import sha
from .protocol import FRAME_SHAPE


def bundle(root, out):
    m = json.loads((root / "manifest.json").read_text())
    expected = sha(root / "manifest.json")
    bench = json.loads(Path("runs/breakout-bench/benchmark.json").read_text())
    check = json.loads(Path("runs/breakout-inspection/inspection.json").read_text())
    assert (
        check["data_sha256"] == expected
        and tuple(bench["shape"]) == FRAME_SHAPE
        and bench["fps"] >= 8
    )
    sources = [p for p in Path("neury").glob("*.py")]
    game = Path("dreamcade/games/breakout")
    sources += [
        game / f
        for f in (
            "__init__.py",
            "protocol.py",
            "train.py",
            "h100.toml",
            "smoke.toml",
            "RUNPOD.md",
        )
    ]
    sources += [Path("pyproject.toml"), Path("RESULTS_BREAKOUT.md")]
    out.mkdir(parents=True, exist_ok=True)
    dest = out / "breakout.tgz"
    with tarfile.open(out / "breakout.partial.tgz", "w:gz") as tar:
        for p in sources:
            tar.add(p, arcname=str(p), recursive=False)
        tar.add(root / "manifest.json", arcname="data/breakout/manifest.json")
        for s in m["shards"]:
            p = root / s["name"]
            if p.parent != root or sha(p) != s["sha256"]:
                raise ValueError(f"bad shard {p}")
            tar.add(p, arcname="data/breakout/" + p.name)
    (out / "breakout.partial.tgz").replace(dest)
    (out / "breakout.tgz.sha256").write_text(sha(dest) + "  breakout.tgz\n")
    print(dest, dest.stat().st_size, "bytes", sha(dest))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=Path("data/breakout"))
    p.add_argument("--out", type=Path, default=Path("runs/breakout-bundle"))
    a = p.parse_args()
    bundle(a.data, a.out)
