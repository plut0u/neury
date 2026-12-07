"""Certify the smallest *tested* local activation ratio reaching 90% hits on paired cases."""

import json, math
from unittest.mock import patch
import numpy as np
import torch
import edit_snake
import neury.editing as ed
from edit_snake import Study, chunks
from test_head_history import parser
from neury.data import write_json, sha

BLOCKS = ("enc", "b0", "d1", "b1", "d2", "mid", "u1", "u0")
SITES = tuple((b, t) for t in range(3) for b in BLOCKS)
COARSE = (0.025, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0)


def normalized(mod, support):
    if mod is None:
        return None
    inds, v = mod
    owners = inds[0].cpu().numpy()
    # Preserve the source/destination signs and relative tile sizes. Apply a single
    # scale per case; relative strength 1 means ||delta|| on support equals ||A|| there.
    ss = v.flatten(1).square().sum(1).cpu().numpy().astype(np.float64)
    dn = np.sqrt(np.bincount(owners, weights=ss, minlength=len(support)))
    factors = np.divide(support, dn, out=np.zeros_like(support), where=dn > 0)
    scaled = (
        v
        * torch.as_tensor(factors[owners], device=v.device, dtype=v.dtype)[
            :, None, None, None
        ]
    )
    check = (
        np.bincount(
            owners,
            weights=scaled.flatten(1).square().sum(1).cpu().numpy(),
            minlength=len(support),
        )
        ** 0.5
    )
    assert np.allclose(check[dn > 0], support[dn > 0], rtol=2e-5, atol=1e-5)
    return inds, scaled


def prepare(s, task, items):
    batches = []
    for part in chunks(items, 16):
        with patch.object(ed, "BLOCKS", BLOCKS), ed.capture(s.m) as z:
            d = s.batch(task, part)
        loc = d["loc"]
        d["records"] = part
        d["norms"] = {}
        for b, t in SITES:
            act = z[b][t]
            whole = act.flatten(1).norm(dim=1).cpu().numpy()
            local = (
                ed.tiles(act)
                .square()
                .sum((3, 4, 5))
                .cpu()
                .numpy()
                .reshape(len(part), 64)
            )
            support = np.zeros(len(part))
            for j, cell, _ in loc:
                support[j] += local[j, cell]
            support = np.sqrt(support)
            d["norms"][b, t] = (whole, support)
        batches.append(d)
    return batches


def measures(s, task, b, t, T, batches, strength, rand, full):
    n = sum(len(d["ids"]) for d in batches)
    rows = []
    for d in batches:
        whole, support = d["norms"][b, t]
        if strength and T.norm().item() > 0 and d["loc"]:
            mod = normalized(
                ed.changes(T, d["loc"], d["ids"], task, b, t, rand), support
            )
            y = s.edited(d, b, t, mod, strength)
        else:
            y = d["xs"][-1]
        scores = ed.measure(y, d)
        for j, v in enumerate(d["records"]):
            local = float(strength) if support[j] > 0 and T.norm().item() > 0 else 0.0
            rows.append(
                dict(
                    start=v["start"],
                    group=v["group"],
                    pickup=int(v["pickup_mask"]),
                    hit=int(scores["hit"][j]),
                    exact=int(scores["strict"][j]),
                    legal=int(scores["legal_food"][j]),
                    changed=int(scores["protected_changed"][j]),
                    whole=local * float(support[j] / whole[j]),
                    local=local,
                )
            )
        if not full and sum(not x["hit"] for x in rows) > n - math.ceil(0.9 * n):
            break
    return rows


def threshold(s, task, b, t, T, batches):
    n = sum(len(d["ids"]) for d in batches)
    logs = {}
    samples = {}

    def check(rho, full=False):
        rho = round(float(rho), 8)
        if rho not in samples or (full and len(samples[rho]) != n):
            r = measures(s, task, b, t, T, batches, rho, False, full)
            hits = sum(x["hit"] for x in r)
            logs[rho] = dict(
                scale=rho,
                n=n,
                scored=len(r),
                hits_observed=hits,
                upper_hits=hits + n - len(r),
            )
            samples[rho] = r
        return len(samples[rho]) == n and logs[rho]["hits_observed"] >= math.ceil(
            0.9 * n
        )

    check(0, True)
    first = None
    last = 0.0
    if T.norm().item() > 0:
        for c in COARSE:
            if check(c):
                for f in np.linspace(last, c, 5)[1:]:
                    if check(f):
                        first = round(float(f), 8)
                        break
                break
            last = c
    if first is None:
        check(COARSE[-1], True)
    # No nonzero ratio is deliverable for an exactly zero template.
    return dict(
        first=first,
        zero_direction=T.norm().item() == 0,
        grid=[logs[v] for v in sorted(logs)],
    ), samples


def aggregate(rows):
    return dict(
        n=len(rows),
        hits=sum(r["hit"] for r in rows),
        exact=sum(r["exact"] for r in rows),
        legal=sum(r["legal"] for r in rows),
        changed=sum(r["changed"] for r in rows),
        map_ratio=float(np.median([r["whole"] for r in rows])),
        support_ratio=float(np.median([r["local"] for r in rows])),
    )


@torch.inference_mode()
def main(a):
    a.results.mkdir(parents=True, exist_ok=True)
    dst = a.results / "scales"
    dst.mkdir(exist_ok=True)
    s = Study(a)
    result = {}
    for task in ("respawn", "head"):
        allrows = [v for v in s.cases if v["task"] == task]
        clean = "clean" if task == "head" else "target"
        with np.load(a.out / f"{task}-templates.npz") as z:
            templates = {
                (b, t): torch.as_tensor(z[f"{b}.{t + 1}"], device=s.d)
                for b, t in SITES
                if b not in ("d1", "d2")
            }
        with (
            patch.object(
                edit_snake, "SITES", [(b, t) for b in ("d1", "d2") for t in range(3)]
            ),
            patch.object(ed, "BLOCKS", ("d1", "d2")),
        ):
            templates.update(s.fit(task, [v for v in allrows if v["split"] == "train"]))
        val = prepare(s, task, [v for v in allrows if v["split"] == "val"])
        test = prepare(
            s,
            task,
            [
                v
                for v in allrows
                if v["split"] == "test" and v["group"] == clean and v["map"]
            ],
        )
        tags = (
            prepare(
                s,
                task,
                [
                    v
                    for v in allrows
                    if v["split"] == "test" and v["group"] != clean and v["map"]
                ],
            )
            if task == "head"
            else []
        )
        for b, t in SITES:
            key = f"{task}-{b}.{t + 1}"
            file = dst / (key + ".json")
            if file.exists():
                result[key] = json.loads(file.read_text())
                continue
            T = templates[b, t]
            vt, _ = threshold(s, task, b, t, T, val)
            tt, cache = threshold(s, task, b, t, T, test)
            first = tt["first"]
            measured = first if first is not None else COARSE[-1]
            target = cache[measured]
            randomrows = (
                measures(s, task, b, t, T, test, measured, True, True)
                if T.norm().item() > 0
                else cache[0]
            )
            transfer = (
                aggregate(measures(s, task, b, t, T, test, vt["first"], False, True))
                if vt["first"] is not None
                else None
            )
            # Tagged head transfer uses the clean threshold (the cap for non-crossers).
            extra = (
                measures(s, task, b, t, T, tags, measured, False, True) if tags else []
            )
            tag = {}
            if task == "respawn":
                for label, rs in [
                    ("target_only", [r for r in target if not r["pickup"] & 7]),
                    ("target_and_history", [r for r in target if r["pickup"] & 7]),
                ]:
                    tag[label] = aggregate(rs)
            else:
                for label in ("history", "target"):
                    tag[label] = aggregate([r for r in extra if r["group"] == label])
            row = dict(
                task=task,
                site=b,
                step=t + 1,
                validation=vt,
                test=tt,
                at=measured,
                baseline=aggregate(cache[0]),
                edited=aggregate(target),
                random=aggregate(randomrows),
                val_strength_on_test=transfer,
                tagged=tag,
                delta_pp=100
                * (
                    np.mean([r["hit"] for r in target])
                    - np.mean([r["hit"] for r in cache[0]])
                ),
                unit_template_norm=float(T.norm().item()),
                per_case=target,
            )
            write_json(file, row)
            result[key] = row
            print(
                key,
                "threshold",
                first,
                "hits",
                row["edited"]["hits"],
                "/",
                row["edited"]["n"],
                flush=True,
            )
    assert sha(s.ck) == s.B["checkpoint_sha256"]
    write_json(
        a.results / "strength.json",
        dict(
            checkpoint_sha256=s.B["checkpoint_sha256"],
            baseline=s.B["baseline_id"],
            scales=COARSE,
            refinement="quarter intervals below first coarse pass",
            respawn_retries=0,
            denoising_steps=3,
            sites={
                k: {kk: vv for kk, vv in v.items() if kk != "per_case"}
                for k, v in result.items()
            },
        ),
    )


if __name__ == "__main__":
    main(parser().parse_args())
