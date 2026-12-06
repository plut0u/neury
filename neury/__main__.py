import argparse
import json


def main():
    p = argparse.ArgumentParser(prog="python -m neury")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--game", choices=["snake"], default="snake")
    c.add_argument("--board-size", type=int, default=8)
    c.add_argument("--frames", type=int, default=200000)
    c.add_argument("--seed", type=int, default=7)
    c.add_argument("--out", default="data/snake")
    i = sub.add_parser("inspect")
    i.add_argument("--data", default="data/snake")
    for name in [
        "smoke",
        "train",
        "preflight",
        "pilot",
        "trial",
        "play",
        "bench",
        "evaluate",
    ]:
        t = sub.add_parser(name)
        if name in ("smoke", "train", "bench", "preflight", "pilot", "trial"):
            t.add_argument(
                "--config",
                default="configs/smoke.toml"
                if name == "smoke"
                else "configs/snake_h100.toml",
            )
        if name in ("smoke", "train", "bench", "play", "evaluate"):
            t.add_argument(
                "--device", default="auto", choices=["auto", "cpu", "mps", "cuda"]
            )
        t.add_argument("--data")
        if name in ("smoke", "train", "bench", "pilot", "evaluate"):
            t.add_argument("--out")
        if name in ("play", "evaluate"):
            t.add_argument("--checkpoint", required=True)
        if name == "play":
            t.add_argument(
                "--respawn-retries",
                type=int,
                choices=(0, 1, 2),
                default=2,
                help="extra draws for invalid food after a pickup (default: 2; 0 disables retries)",
            )
        if name in ("smoke", "train"):
            t.add_argument("--steps", type=int)
            t.add_argument("--resume")
        if name in ("pilot", "train"):
            t.add_argument(
                "--max-minutes", type=float, default=30 if name == "pilot" else 300
            )
        if name == "trial":
            t.add_argument("--batch", type=int, required=True)
            t.add_argument("--compiled", action="store_true")
            t.add_argument("--result", required=True)
        if name == "bench":
            t.add_argument("--moves", type=int, default=200)
        if name == "evaluate":
            t.add_argument("--clips", type=int, default=32)
    a = p.parse_args()
    if a.cmd == "collect":
        from .data import collect

        r = collect(a.out, a.frames, a.board_size, a.seed)
        print(json.dumps({k: v for k, v in r.items() if k != "shards"}, indent=2))
    elif a.cmd == "inspect":
        from .data import inspect

        print(json.dumps(inspect(a.data), indent=2))
    elif a.cmd in ("play", "bench"):
        from .play import command

        command(a)
    elif a.cmd in ("pilot", "trial", "preflight"):
        from .pilot import command

        command(a)
    else:
        from .train import command

        command(a)


if __name__ == "__main__":
    main()
