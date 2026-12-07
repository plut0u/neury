"""Fit validation-calibrated activation editors and run paired, single-step experiments."""

import argparse, csv, json
from pathlib import Path
import numpy as np
import torch
from neury.data import sha, write_json
from neury.editing import (
    SITES,
    seed,
    boards,
    prefixes,
    capture,
    learn_difference,
    repaint,
    sites_to_change,
    changes,
    intervene,
    measure,
)
from neury.probing import frozen, BLOCKS
from neury.game import FOOD, BODY, HEAD
from neury.model import generate, pixels
from neury.train import generator


def read(p):
    return json.loads(Path(p).read_text())


def decode(c, key):
    return np.asarray([[int(x) for x in row[key]] for row in c], dtype=np.uint8)


def chunks(xs, n):
    for i in range(0, len(xs), n):
        yield xs[i : i + n]


class Study:
    def __init__(self, a):
        self.a = a
        self.out = a.out
        self.B = read(a.baseline / "baseline.json")
        self.ck = Path(a.checkpoint)
        assert sha(self.ck) == self.B["checkpoint_sha256"]
        self.r, self.m, self.step = frozen(self.ck, a.data, torch.device("mps"))
        self.d = self.r.device
        self.cases = read(self.out / "cases.json")
        pr = read(a.probes / "probe-results.json")
        assert self.B["dataset_sha256"] == self.r.identity == pr["manifest"]
        with np.load(a.probes / "window-index.npz") as z:
            for row in self.cases:
                k = row["start"]
                s = row["split"]
                i = np.searchsorted(z[s + "_start"], k)
                assert (
                    z[s + "_start"][i] == k
                    and z[s + "_pickup_mask"][i] == row["pickup_mask"]
                    and not z[s + "_terminal"][i]
                )
        self.noises = {}
        self.recorded = {}
        p = a.baseline / "food-windows.csv"
        assert sha(p) == self.B["artifacts"]["food-windows.csv"]
        with p.open() as f:
            old = list(csv.DictReader(f))
        ks = {c["start"] for c in self.cases if c["split"] == "test"}
        rg = generator(self.d, self.B["food_seed"])
        for chunk in chunks(old, self.B["food_batch_size"]):
            nz = torch.randn((len(chunk), 3, 64, 64), device=self.d, generator=rg)
            for i, row in enumerate(chunk):
                k = int(row["window_start"])
                if k in ks:
                    self.noises[k] = nz[i].clone()
                    self.recorded[k] = row
        assert ks == set(self.noises)

    def inputs(self, items, which):
        ids = [r["start"] for r in items]
        c, a, t = self.r.window(torch.tensor(ids, device=self.d))

        def get(k):
            if which == "raw" and items[0]["split"] == "test":
                return self.noises[k]
            return torch.randn(
                (3, 64, 64),
                device=self.d,
                generator=generator(self.d, seed("draw", which, k)),
            )

        return ids, c, a, torch.stack([get(k) for k in ids])

    def pair(self, task, items, c, a, nz, train):
        if task == "respawn":
            _, _, _, nz = self.inputs(items, "fresh")
            return c, a, nz
        if task == "head":
            aa = a.clone()
            aa[:, -1] = torch.tensor([v["alt_action"] for v in items], device=self.d)
            return c, aa, nz
        return (
            repaint(
                c,
                [v["old_food"] for v in items],
                [v["target"] for v in items],
                history=train,
            ),
            a,
            nz,
        )

    def fit(self, task, train):
        acc = {}
        used = 0
        for items in chunks(train, 16):
            _, c, a, nz = self.inputs(items, "raw")
            with capture(self.m) as z0:
                raw = generate(self.m, c, a, initial=nz)
            cc, aa, nn = self.pair(task, items, c, a, nz, True)
            with capture(self.m) as z1:
                donor = generate(self.m, cc, aa, initial=nn)
            if task == "respawn":
                g0 = boards(raw)[0]
                g1 = boards(donor)[0]
                ref = decode(items, "factual")
                legal = ~((ref == HEAD) | (ref == BODY))
                ii = np.flatnonzero(
                    ((g0 == FOOD).sum(1) == 1)
                    & ((g1 == FOOD).sum(1) == 1)
                    & ~((g0 == FOOD) & ~legal).any(1)
                    & ~((g1 == FOOD) & ~legal).any(1)
                    & ((g0 == FOOD) != (g1 == FOOD)).any(1)
                )
                src = (g0[ii] == FOOD).argmax(1)
                dst = (g1[ii] == FOOD).argmax(1)
            else:
                ii = np.arange(len(items))
                dst = np.array([v["target"] for v in items])
                src = (
                    (decode(items, "factual") == HEAD).argmax(1)
                    if task == "head"
                    else np.array([v["old_food"] for v in items])
                )
            if len(ii):
                for b, t in SITES:
                    summ = learn_difference(z0[b][t], z1[b][t], ii, src, dst)
                    acc[b, t] = summ if (b, t) not in acc else acc[b, t] + summ
                used += len(ii)
        assert used > 0
        self.fit_pairs = used
        return {k: v / used for k, v in acc.items()}

    def batch(self, task, items, check=False):
        ids, c, a, nz = self.inputs(items, "raw")
        xs = prefixes(self.m, c, a, nz)
        if check:
            torch.testing.assert_close(
                xs[-1], generate(self.m, c, a, initial=nz), rtol=0, atol=0
            )
        g, term, _ = boards(xs[-1])
        if items[0]["split"] == "test":
            for k, gg in zip(ids, g):
                row = self.recorded[k]
                f = np.flatnonzero(gg == FOOD)
                assert len(f) == int(row["prediction_count"]) and (
                    len(f) != 1
                    or int(f[0])
                    == 8 * int(row["predicted_row"]) + int(row["predicted_col"])
                ), k
        target = np.array([v["target"] for v in items])
        return dict(
            ids=ids,
            c=c,
            a=a,
            nz=nz,
            xs=xs,
            raw=g,
            rawterm=term,
            ref=decode(items, "ref"),
            target=target,
            task=task,
            loc=sites_to_change(g, target, HEAD if task == "head" else FOOD),
        )

    def edited(self, batch, b, t, mod, strength):
        return intervene(
            self.m, batch["c"], batch["a"], batch["xs"], b, t, mod, strength
        )

    def validation(self, task, items, T):
        gains = (0.5, 1.0, 2.0, 4.0)
        tab = {k: np.zeros((len(gains), 3)) for k in SITES}
        for part in chunks(items, 16):
            dat = self.batch(task, part, True)
            for b, t in SITES:
                mod = changes(T[b, t], dat["loc"], dat["ids"], task, b, t, False)
                for ix, g in enumerate(gains):
                    ys = measure(self.edited(dat, b, t, mod, g), dat)
                    tab[b, t][ix] += [
                        ys[k].sum() for k in ("strict", "hit", "protected_ok")
                    ]
        # Break ties with smaller norm; no test outcomes select strengths or confirmation sites.
        choice = {
            k: max(range(len(gains)), key=lambda i: (*tab[k][i], -gains[i]))
            for k in SITES
        }

        def rank(k):
            return (*tab[k][choice[k]], -k[1], -BLOCKS.index(k[0]))

        primary = (
            ("u0", 0)
            if task == "respawn"
            else ("b1", 0)
            if task == "head"
            else max(SITES, key=rank)
        )
        earlier = max([k for k in SITES if k[1] == 0 and k[0] != "u0"], key=rank)
        return (
            {k: gains[v] for k, v in choice.items()},
            primary,
            earlier,
            {f"{b}.{t + 1}": v.tolist() for (b, t), v in tab.items()},
        )

    def test(self, task, items, T, gains, sites, panel, file, primary):
        for ib, part in enumerate(chunks(items, 16)):
            dat = self.batch(task, part, ib == 0)
            cc, aa, nn = self.pair(task, part, dat["c"], dat["a"], dat["nz"], False)
            control = generate(self.m, cc, aa, initial=nn)
            name = {
                "respawn": "new_noise",
                "head": "alternate_action",
                "static": "pixel_latest",
            }[task]
            pixel = boards(control) if task == "static" else None

            def emit(y, arm, b="-", t=-1, gain=0):
                metrics = measure(y, dat, pixel)
                for j, v in enumerate(part):
                    row = dict(
                        start=v["start"],
                        episode=v["episode"],
                        group=v["group"],
                        pickup_mask=v["pickup_mask"],
                        respawn_mask=v["respawn_mask"],
                        panel=panel,
                        arm=arm,
                        layer=b,
                        step=t + 1,
                        gain=gain,
                        target=v["target"],
                    )
                    row.update({k: float(x[j]) for k, x in metrics.items()})
                    file.write(json.dumps(row, separators=(",", ":")) + "\n")

            emit(dat["xs"][-1], "raw")
            emit(control, name)
            for b, t in sites:
                for rand in (False, True):
                    mod = changes(T[b, t], dat["loc"], dat["ids"], task, b, t, rand)
                    if mod is not None and rand:
                        exp = T[b, t].norm().item()
                        norm = mod[1].flatten(1).norm(dim=1).cpu().numpy()
                        assert np.allclose(norm, exp, atol=1e-5, rtol=2e-5)
                    y = self.edited(dat, b, t, mod, gains[b, t])
                    emit(y, "random" if rand else "edit", b, t, gains[b, t])
                    if panel == "map" and ib == 0 and (b, t) == primary:
                        out = self.out / f"example-{task}"
                        out.mkdir(exist_ok=True)
                        from PIL import Image

                        images = {("random" if rand else "edited"): pixels(y)[0]}
                        if not rand:
                            images.update(
                                context=pixels(dat["c"][:, -1])[0],
                                raw=pixels(dat["xs"][-1])[0],
                                control=pixels(control)[0],
                            )
                        for label, im in images.items():
                            Image.fromarray(im).save(out / f"{label}.png")
                        write_json(out / "case.json", part[0])

    @torch.inference_mode()
    def run(self, tasks=("respawn", "head", "static")):
        for task in tasks:
            allitems = [v for v in self.cases if v["task"] == task]
            train, val, test = (
                [v for v in allitems if v["split"] == s]
                for s in ("train", "val", "test")
            )
            print("Fitting", task, flush=True)
            T = self.fit(task, train)
            np.savez_compressed(
                self.out / f"{task}-templates.npz",
                **{f"{b}.{t + 1}": v.cpu().numpy() for (b, t), v in T.items()},
            )
            print("Validation", task, self.fit_pairs, "training pairs", flush=True)
            gains, primary, early, tab = self.validation(task, val, T)
            write_json(
                self.out / f"{task}-settings.json",
                dict(
                    accepted_train_pairs=self.fit_pairs,
                    train_windows=len(train),
                    val_windows=len(val),
                    primary=primary,
                    earlier_first=early,
                    gains={f"{b}.{t + 1}": v for (b, t), v in gains.items()},
                    val_counts=tab,
                    strength_grid=[0.5, 1, 2, 4],
                ),
            )
            print("Testing", task, "primary", primary, "earlier", early, flush=True)
            with (self.out / f"{task}-cases.jsonl").open("w") as f:
                self.test(
                    task,
                    [v for v in test if v["map"]],
                    T,
                    gains,
                    SITES,
                    "map",
                    f,
                    primary,
                )
                if task == "respawn":
                    self.test(
                        task, test, T, gains, [primary, early], "confirm", f, primary
                    )
            print("Finished", task, flush=True)
        assert sha(self.ck) == self.B["checkpoint_sha256"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--probes", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--data", default="data/snake")
    p.add_argument("--respawn-retries", type=int, choices=[0], required=True)
    p.add_argument("--denoising-steps", type=int, choices=[3], required=True)
    args = p.parse_args()
    if (args.out / "respawn-templates.npz").exists():
        raise FileExistsError("choose a fresh prepared directory")
    Study(args).run()
