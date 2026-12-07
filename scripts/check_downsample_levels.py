"""Extend the level audit to the two learned stride-two convolutions before the residual blocks."""

import csv
from unittest.mock import patch
import numpy as np
import torch
import edit_snake
import neury.editing as ed
from neury.game import FOOD, HEAD
from neury.data import sha, write_json
from check_edit_levels import args
from edit_snake import Study, chunks
from neury.model import generate


@torch.inference_mode()
def main(a):
    s = Study(a)
    out = a.results
    records = []
    agg = []
    gains = {}
    blocks = ("d1", "d2")
    sites = [(b, t) for t in range(3) for b in blocks]
    with (
        patch.object(ed, "BLOCKS", blocks),
        patch.object(edit_snake, "SITES", sites),
        patch.object(edit_snake, "BLOCKS", blocks),
    ):
        for task, cl in [("respawn", FOOD), ("head", HEAD)]:
            train = [v for v in s.cases if v["task"] == task and v["split"] == "train"]
            val = [v for v in s.cases if v["task"] == task and v["split"] == "val"]
            cases = [
                v
                for v in s.cases
                if v["task"] == task and v["split"] == "test" and v["map"]
            ]
            T = s.fit(task, train)
            gain, _, _, _ = s.validation(task, val, T)
            gains[task] = {f"{b}.{t + 1}": v for (b, t), v in gain.items()}
            for part in chunks(cases, 16):
                dat = s.batch(task, part, True)
                with ed.capture(s.m) as zz:
                    raw = generate(s.m, dat["c"], dat["a"], initial=dat["nz"])
                assert torch.equal(raw, dat["xs"][-1])
                cnt = np.bincount(
                    [i for i, pos, sign in dat["loc"]], minlength=len(part)
                )
                for b, t in sites:
                    key = f"{b}.{t + 1}"
                    temp = T[b, t]
                    z = zz[b][t]
                    whole = z.flatten(1).norm(dim=1).cpu().numpy()
                    e = (
                        ed.tiles(z)
                        .square()
                        .sum((3, 4, 5))
                        .cpu()
                        .numpy()
                        .reshape(len(part), 64)
                    )
                    support = np.zeros(len(part))
                    for i, pos, sign in dat["loc"]:
                        support[i] += e[i, pos]
                    support = np.sqrt(support)
                    d = np.sqrt(cnt) * temp.norm().item() * gain[b, t]
                    outcols = {}
                    for role, rand in [("edit", False), ("random", True)]:
                        delta = ed.changes(
                            temp, dat["loc"], dat["ids"], task, b, t, rand
                        )
                        y = s.edited(dat, b, t, delta, gain[b, t])
                        outcols[role] = ed.measure(y, dat)
                    for i, c in enumerate(part):
                        records.append(
                            dict(
                                start=c["start"],
                                task=task,
                                group=c["group"],
                                site=key,
                                gain=gain[b, t],
                                hit=int(outcols["edit"]["hit"][i]),
                                random_hit=int(outcols["random"]["hit"][i]),
                                strict=int(outcols["edit"]["strict"][i]),
                                raw_hit=int(
                                    (dat["raw"][i] == cl).sum() == 1
                                    and dat["raw"][i, c["target"]] == cl
                                ),
                                activation=float(whole[i]),
                                edit_norm=float(d[i]),
                                support=float(support[i]),
                                n_tiles=int(cnt[i]),
                                rel=float(d[i] / whole[i]),
                                rel_support=float(d[i] / support[i])
                                if support[i]
                                else None,
                            )
                        )
            for group in {v["group"] for v in cases}:
                for b, t in sites:
                    key = f"{b}.{t + 1}"
                    rr = [
                        x
                        for x in records
                        if (x["task"], x["group"], x["site"]) == (task, group, key)
                    ]

                    def med(k):
                        return (
                            float(np.median([x[k] for x in rr if x[k] is not None]))
                            if any(x[k] is not None for x in rr)
                            else 0.0
                        )

                    agg.append(
                        dict(
                            task=task,
                            group=group,
                            site=key,
                            n=len(rr),
                            hit=np.mean([x["hit"] for x in rr]),
                            random_hit=np.mean([x["random_hit"] for x in rr]),
                            raw_hit=np.mean([x["raw_hit"] for x in rr]),
                            activation_norm_median=med("activation"),
                            edit_norm_median=med("edit_norm"),
                            median_relative=med("rel"),
                            median_local_relative=med("rel_support"),
                        )
                    )
            print(
                task, "stride-two convolutions measured at all three steps", flush=True
            )
    with (out / "downsample-cases.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=records[0])
        w.writeheader()
        w.writerows(records)
    write_json(out / "downsample.json", dict(sites=agg, gains=gains))
    assert sha(s.ck) == s.B["checkpoint_sha256"]


if __name__ == "__main__":
    main(args())
