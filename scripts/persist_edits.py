"""Paired, free-running continuations of single-frame edits on the M2."""

import csv, gzip
import numpy as np
import torch
from PIL import Image, ImageDraw
from check_edit_levels import args
from edit_snake import Study, read, chunks
from neury.editing import boards, sites_to_change, changes, prefixes, intervene, seed
from neury.model import generate, append_frame
from neury.game import FOOD, HEAD, BG, PALETTE
from neury.train import generator
from neury.data import write_json, sha
from plot_probes import label

H = 32


def position(g, cl):
    m = g == cl
    return np.where(m.sum(-1) == 1, m.argmax(-1), -1)


def mirrored_heads(board, previous, expected):
    """A distinct target and its exact reflection across the previous unique head."""
    result = np.zeros(len(board), dtype=bool)
    for i, (prev, goal) in enumerate(zip(previous, expected)):
        if prev < 0 or goal < 0 or prev == goal:
            continue
        y, x = divmod(int(prev), 8)
        gy, gx = divmod(int(goal), 8)
        yy, xx = 2 * y - gy, 2 * x - gx
        if 0 <= yy < 8 and 0 <= xx < 8:
            result[i] = set(np.flatnonzero(board[i] == HEAD)) == {
                int(goal),
                8 * yy + xx,
            }
    return result


def pixel_input(c, g, target):
    """Temporary latest-frame-only repaint. Never paint over a predicted occupied cell."""
    x = c.clone()
    eff = np.zeros(len(g), bool)
    pal = torch.as_tensor(PALETTE, device=c.device, dtype=c.dtype) / 127.5 - 1
    for i, (board, dst) in enumerate(zip(g, target)):
        if dst < 0 or board[dst] not in (FOOD, BG):
            continue
        old = np.flatnonzero(board == FOOD)
        if len(old) == 1 and old[0] == dst:
            continue
        for src in old:
            y, z = divmod(int(src), 8)
            x[i, -1, :, y * 8 : y * 8 + 8, z * 8 : z * 8 + 8] = pal[BG, :, None, None]
        y, z = divmod(int(dst), 8)
        x[i, -1, :, y * 8 : y * 8 + 8, z * 8 : z * 8 + 8] = pal[FOOD, :, None, None]
        eff[i] = True
    return x, eff


def movie(p, items, i, raw, edit, cf, ct, task):
    case = items[i]
    frs = []
    for t in range(33):
        im = Image.new("RGB", (624, 252), "#162330")
        d = ImageDraw.Draw(im)
        label(
            d,
            (12, 5),
            f"{task}   /   window {case['start']}   /   {'initial edit' if t == 0 else f'{t} free moves'}",
            15,
            "white",
            True,
        )
        g = cf[i, t].reshape(8, 8)
        ref = PALETTE[g].repeat(8, 0).repeat(8, 1)
        if ct[i, t]:
            ref[:4, :4] = PALETTE[4]
        for j, (arr, name) in enumerate(
            zip(
                (raw[t], edit[t], ref),
                ("Unedited model", "Edited model · k=1", "Edited-state simulator"),
            )
        ):
            x = 9 + 206 * j
            im.paste(
                Image.fromarray(arr).resize((192, 192), Image.Resampling.NEAREST),
                (x, 32),
            )
            label(d, (x, 229), name, 14, "white")
        frs.append(im)
    frs[0].save(
        p,
        save_all=True,
        append_images=frs[1:],
        duration=[580] + [125] * 31 + [500],
        disposal=2,
        loop=0,
    )


class Batch:
    def __init__(self, s, items, ref, task, T, gain, site, keep):
        (
            self.s,
            self.items,
            self.ref,
            self.task,
            self.temp,
            self.gain,
            self.site,
            self.keep,
        ) = s, items, ref, task, T, gain, site, keep
        ids, self.c, act, nz = s.inputs(items, "raw")
        self.ids = ids
        self.noise = [nz]
        for t in range(2, 37):
            self.noise.append(
                torch.stack(
                    [
                        torch.randn(
                            (3, 64, 64),
                            device=s.d,
                            generator=generator(s.d, seed("persist-v1", k, t)),
                        )
                        for k in ids
                    ]
                )
            )
        tape = torch.as_tensor(ref["actions"], device=s.d)
        assert torch.equal(tape[:, 0], act[:, -1])
        self.acts = torch.cat((act[:, :3], tape), dim=1)
        self.cl = HEAD if task == "head" else FOOD

    def step(self, c, done, t, force):
        s = self.s
        a = self.acts[:, t - 1 : t + 3]
        nz = self.noise[t - 1]
        target = self.ref["chead" if self.cl == HEAD else "cfood"][:, t - 1]
        eff = np.zeros(len(c), bool)
        if done.all():
            pred = c[:, -1]
        elif not force:
            pred = generate(s.m, c, a, initial=nz, steps=3)
        elif self.task == "static":
            g = boards(c[:, -1])[0]
            cc, eff = pixel_input(c, g, target)
            pred = generate(s.m, cc, a, initial=nz, steps=3)
        else:
            xs = prefixes(s.m, c, a, nz)
            g = boards(xs[-1])[0]
            loc = [
                (i, k, v)
                for i, k, v in sites_to_change(g, target, self.cl)
                if not done[i]
            ]
            b, j = self.site
            mod = changes(self.temp, loc, self.ids, self.task, b, j, False)
            pred = (
                intervene(s.m, c, a, xs, b, j, mod, self.gain)
                if mod is not None
                else xs[-1]
            )
            for i, _, _ in loc:
                eff[i] = True
        if done.any():
            pred = torch.where(
                torch.as_tensor(done.copy(), device=s.d)[:, None, None, None],
                c[:, -1],
                pred,
            )
        g, term, im = boards(pred)
        term = term | done
        return (
            append_frame(c, pred),
            term,
            dict(
                g=g,
                done=term.copy(),
                im={i: im[i].copy() for i in self.keep},
                eff=eff & ~done,
            ),
        )

    def path(self, c, done, start, end, force=False):
        out = []
        for t in range(start, end + 1):
            c, done, record = self.step(c, done, t, force)
            out.append(record)
        return out, c, done

    def metrics(self, seq, raw, release, end, mode, k, selected, ctx_count):
        ref = self.ref
        cl = self.cl
        n = len(self.items)
        f = ref["fhead" if cl == HEAD else "ffood"]
        cf = ref["chead" if cl == HEAD else "cfood"]
        cd = ref["cterm"].astype(bool)
        fd = ref["fterm"].astype(bool)
        separate = ~cd & ~fd & (f != cf)
        live_target = ~cd.copy()
        cf_pick = np.zeros_like(cd)
        cf_pick[:, 1:] = ref["cfood"][:, 1:] != ref["cfood"][:, :-1]
        any_pick = np.logical_or.accumulate(cf_pick, axis=1)
        if cl == FOOD:
            live_target &= ~any_pick
            separate &= ~any_pick & (f == f[:, :1])
        sep = np.logical_and.accumulate(separate, axis=1)
        old_matches = position(raw[0]["g"], cl) == f[:, 0]
        anchor = ref["eligible_anchor"].astype(bool) & old_matches
        idx = release - 1
        installed = (position(seq[idx]["g"], cl) == cf[:, idx]) & ~seq[idx]["done"]
        risk0 = anchor & sep[:, idx] & installed
        snapped = np.zeros(n, bool)
        exposed = np.zeros(n, bool)
        nrisk = np.zeros(n, int)
        exact_prefix = np.ones(n, bool)
        raw_prefix = exact_prefix.copy()
        duplicated = np.zeros(n, bool)
        for h in range(end + 1):
            t = idx + h
            g = seq[t]["g"]
            done = seq[t]["done"]
            rg = raw[t]["g"]
            rd = raw[t]["done"]
            target = (position(g, cl) == cf[:, t]) & ~done
            rtarget = (position(rg, cl) == cf[:, t]) & ~rd
            board = (g == ref["cboard"][:, t]).all(-1) & (done == cd[:, t])
            rawboard = (rg == ref["cboard"][:, t]).all(-1) & (rd == cd[:, t])
            exact_prefix &= board
            raw_prefix &= rawboard
            risk = risk0 & sep[:, t]
            orig = (position(g, cl) == f[:, t]) & ~done
            head_count = (g == HEAD).sum(1)
            mirror = np.zeros(n, bool)
            if h and self.task == "head":
                duplicated |= head_count >= 2
                if h == 1:
                    prior = position(seq[t - 1]["g"], HEAD)
                    mirror = mirrored_heads(g, prior, cf[:, t])
            if h:
                snapped |= risk & orig
                exposed |= risk
                nrisk += risk.astype(int)
            if h not in (0, 1, 4, 8, 16, 32):
                continue
            for i, x in enumerate(self.items):
                if not selected[i]:
                    continue
                yield dict(
                    task=self.task,
                    group=x["group"],
                    start=x["start"],
                    episode=x["episode"],
                    pickup_mask=x["pickup_mask"],
                    mode=mode,
                    k=k,
                    h=h,
                    absolute_move=t + 1,
                    context_target_frames=int(ctx_count[i]),
                    installed=int(installed[i]),
                    cf_live=int(not cd[i, t]),
                    factual_live=int(not fd[i, t]),
                    future_pickup=int(any_pick[i, t]),
                    target_observable=int(live_target[i, t]),
                    target=int(target[i]),
                    head_count=int(head_count[i]),
                    ever_multiple_heads=int(duplicated[i]),
                    mirrored_first_free=int(mirror[i]),
                    raw_target=int(rtarget[i]),
                    exact=int(board[i]),
                    raw_exact=int(rawboard[i]),
                    through_exact=int(exact_prefix[i]),
                    raw_through_exact=int(raw_prefix[i]),
                    terminal=int(done[i]),
                    raw_terminal=int(rd[i]),
                    raw_own_exact=int(
                        (rg[i] == ref["fboard"][i, t]).all() and rd[i] == fd[i, t]
                    ),
                    risk0=int(risk0[i]),
                    still_distinct=int(risk[i]),
                    exposed=int(exposed[i]),
                    risk_moves=int(nrisk[i]),
                    original_at_h=int(orig[i]),
                    ever_snap=int(snapped[i]),
                )

    def run(self, writer, movies, root):
        n = len(self.c)
        zero = np.zeros(n, bool)
        raw, _, _ = self.path(self.c, zero, 1, 36)
        forced = []
        rests = {}
        contexts = {}
        contexts[0] = self.c
        done = zero
        for k in range(1, 5):
            c, done, rec = self.step(contexts[k - 1], done, k, True)
            contexts[k] = c
            forced.append(rec)
        ref = self.ref
        cf = ref["chead" if self.cl == HEAD else "cfood"]
        f = ref["fhead" if self.cl == HEAD else "ffood"]
        p_hit = np.stack(
            [
                (position(x["g"], self.cl) == cf[:, t]) & ~x["done"]
                for t, x in enumerate(forced)
            ],
            axis=1,
        )
        r_old = np.stack(
            [
                (position(x["g"], self.cl) == f[:, t]) & ~x["done"]
                for t, x in enumerate(raw[:4])
            ],
            axis=1,
        )
        different = cf[:, :4] != f[:, :4]
        fixed_mask = (
            p_hit.all(1)
            & r_old.all(1)
            & different.all(1)
            & ref["eligible_anchor"].astype(bool)
            & ~ref["cterm"][:, :4].any(1)
            & ~ref["fterm"][:, :4].any(1)
        )

        def store(rows):
            for row in rows:
                if not writer.fieldnames:
                    writer.fieldnames = list(row)
                    writer.writeheader()
                writer.writerow(row)

        for k in range(1, 5):
            cont, _, _ = self.path(contexts[k], forced[k - 1]["done"], k + 1, k + H)
            seq = forced[:k] + cont
            rests[k] = seq
            count = (p_hit[:, :k] & different[:, :k]).sum(1)
            store(
                self.metrics(seq, raw, k, H, "consecutive", k, np.ones(n, bool), count)
            )
            if k == 1:
                for i in self.keep:
                    v = self.items[i]
                    name = f"rollout-{self.task}-{v['start']}.gif"
                    movie(
                        root / name,
                        self.items,
                        i,
                        [x["im"][i] for x in raw[:33]],
                        [x["im"][i] for x in seq],
                        ref["cboard"],
                        ref["cterm"],
                        self.task,
                    )
                    movies.append(
                        dict(
                            task=self.task,
                            file=name,
                            start=v["start"],
                            group=v["group"],
                        )
                    )
        # Fixed release time: only retain prefixes with 4 distinct, verifiably factual
        # raw states and 4 tracked counterfactual generated states. No simulator pixels.
        # Recover exact floating-point raw context at move four, never from decoded grids.
        if fixed_mask.any():
            _, raw_ctx, _ = self.path(self.c, zero, 1, 4)
            for k in range(5):
                if k == 4:
                    seq = rests[4]
                elif k == 0:
                    seq = raw
                else:
                    mixed = torch.cat(
                        (raw_ctx[:, : 4 - k], contexts[4][:, 4 - k :]), dim=1
                    )
                    prefix = raw[: 4 - k] + forced[4 - k : 4]
                    cont, _, _ = self.path(mixed, forced[3]["done"], 5, 36)
                    seq = prefix + cont
                store(
                    self.metrics(
                        seq, raw, 4, H, "fixed_context", k, fixed_mask, np.full(n, k)
                    )
                )
        return dict(
            n=n,
            confirmed_fixed_prefixes=int(fixed_mask.sum()),
            active_edits=[int(x["eff"].sum()) for x in forced],
            installed=[int(p_hit[:, t].sum()) for t in range(4)],
        )


@torch.inference_mode()
def main(a):
    o = a.results
    refs = np.load(o / "references.npz")
    cohort = read(o / "cohorts.json")["cases"]
    if (o / "persistence-complete.json").exists():
        raise FileExistsError("persistence output already exists")
    s = Study(a)
    movies = []
    audits = []
    with gzip.open(o / "paired.csv.gz", "wt", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=None)
        for task in ("respawn", "head", "static"):
            ii = [i for i, c in enumerate(cohort) if c["task"] == task]
            if not ii:
                continue
            cfg = read(a.out / f"{task}-settings.json")
            b, t = cfg["primary"]
            assert task == "static" or t == 0
            key = f"{b}.{t + 1}"
            gain = cfg["gains"][key]
            with np.load(a.out / f"{task}-templates.npz") as z:
                templ = torch.tensor(z[key], device=s.d)
            prim = "target" if task == "respawn" else "clean"
            display = {i for i in ii if cohort[i]["group"] == prim}
            display = set(sorted(display)[:5]) if task != "static" else set()
            for j, ch in enumerate(chunks(ii, 8)):
                items = [cohort[i] for i in ch]
                keep = [i for i, ix in enumerate(ch) if ix in display]
                ref = {k: refs[k][ch] for k in refs.files}
                experiment = Batch(s, items, ref, task, templ, gain, (b, t), keep)
                result = experiment.run(writer, movies, o)
                audits.append(
                    dict(task=task, starts=[x["start"] for x in items], **result)
                )
                print(
                    task,
                    j + 1,
                    "/",
                    (len(ii) + 7) // 8,
                    "fixed composition cases",
                    result["confirmed_fixed_prefixes"],
                    flush=True,
                )
                f.flush()
    assert sha(s.ck) == s.B["checkpoint_sha256"]
    write_json(
        o / "persistence-complete.json",
        dict(
            checkpoint=s.B["checkpoint_sha256"],
            audits=audits,
            movies=movies,
            three_steps=True,
            respawn_retries=0,
        ),
    )


if __name__ == "__main__":
    main(args())
