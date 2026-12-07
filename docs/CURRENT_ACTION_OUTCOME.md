# Current-action-only Snake replication

One new training run, evaluated against the [locked preregistration](../RESULTS.md#preregistration-current-action-only-replication). Same data, case IDs, simulator references, seeds, four context frames, and parameter shapes. The replica could access only the current requested action. Research inference used three Euler evaluations and zero retries. No test cases were replaced.

Training used the 75-minute time limit. Final EMA at 145,029 updates and 74,254,848 targets, versus 146,041 updates and 74,772,992 targets for the original. Main process timestamps were 2026-12-06T07:08:01Z to 2026-12-06T08:23:12Z; final checkpointing and GIF output are included. The Mac verified 151 downloaded training files. Checkpoint SHA-256 `57af698e0ba1ca279a67b96811238a9b0a844d28fda0c13df2709a59b2659c63`.

## Preregistered head endpoint

| Measure on 32 clean safe episodes | Original | Current action only |
|---|---:|---:|
| Unique live target head after one edit and 32 free moves | 21/32 | 30/32 |
| Clips with multiple heads at installation or through +32 | 7/32 | 0/32 |
| Exact mirror on first free move | 7/32 | 0/32 |
| Correct head with two consecutive edits, +32 | 30/32 | 30/32 |

Joint criterion (at least 30 correct and zero multi-head clips): **met**. Relative to the original k=1 arm, 9 cases gained the target and 0 lost it. The replica’s paired unedited prediction matched the edited reference in 0/32. There were 0 installation failures, 2 premature terminals at +32, and 29/32 exact counterfactual boards at +32. All 32 cases are included.

### Pairing and survival audit

A fresh local replay reproduced every saved per-episode success/failure at +32 (21 original, 30 replica). Both models used the same edit target, factual and alternative commands, four seed images, complete 36-action tape and edited-state simulator trajectory for each window. Each used its own fitted b1/step-1 editor. Reconstructing the sampling inputs separately through each run’s saved baseline and rollout code gave byte-identical FP32 noise for the edited move and all 32 free moves (1,056 assigned tensors).

The safe cohort was chosen once using the simulator. Of 96 clean candidate windows, 94 admitted a safe tape; the first 32 distinct episodes were taken in seeded order. Both simulator branches stayed live and distinct. The replica reused that cohort. Neither model’s survival or edit success was used to remove cases from this endpoint. Predicted terminals were absorbing and counted as misses; the original had 11 model-terminal clips at +32 and the replica had 2. Both denominators stayed at 32.

Zero-based dataset episode IDs in evaluation order:

| Cases | Original | Current action only |
|---|---|---|
| 1–8 | 2672, 3004, 212, 493, 598, 2806, 1191, 2852 | 2672, 3004, 212, 493, 598, 2806, 1191, 2852 |
| 9–16 | 4054, 3310, 4329, 1931, 2470, 4301, 3217, 1729 | 4054, 3310, 4329, 1931, 2470, 4301, 3217, 1729 |
| 17–24 | 1856, 2855, 447, 2213, 4335, 2570, 1390, 2110 | 1856, 2855, 447, 2213, 4335, 2570, 1390, 2110 |
| 25–32 | 731, 2792, 4091, 4034, 1015, 1144, 3542, 597 | 731, 2792, 4091, 4034, 1015, 1144, 3542, 597 |

[Per-episode targets, tensor hashes and paired outcomes](results/current-action-head-pairing.csv) · [Reproduce the audit](../scripts/audit_head_pairing.py).

The primary result supports a role for explicit action history in the original conflict. This is a single matched retraining, not evidence that the mechanism generalizes.

| Starting group · k=1 | Cases | Installation | +1 head | +32 head | Any multiple heads |
|---|---:|---:|---:|---:|---:|
| clean | 32 | 32/32 | 32/32 | 30/32 | 0/32 |
| history | 8 | 8/8 | 8/8 | 8/8 | 0/8 |
| target | 8 | 8/8 | 8/8 | 8/8 | 0/8 |

## Specificity controls

A tolerance of ±5 percentage points was set before training. The strength difference is in percentage points of local activation norm. These are descriptive checks, not formal equivalence tests.

| Control | Original | Replica | Change | Within band |
|---|---:|---:|---:|---|
| Respawn target hits, u0 step 1 (794 cases) | 100% | 100% | +0.00 pp | yes |
| Minimum tested local dose reaching 90% respawn hits | 20% | 20% | +0.00 pp | yes |
| Static-food target at +32 (21 observable) | 100% | 100% | +0.00 pp | yes |

All three food controls were within their locked bands.

## Unedited quality

| Metric | Original | Replica | Difference |
|---|---:|---:|---:|
| Safe-branch head | 192/192 (100.0%) | 192/192 (100.0%) | +0.00 pp |
| Shuffled current action | 0/192 (0.0%) | 0/192 (0.0%) | +0.00 pp |
| Missed terminal | 0/64 (0.0%) | 0/64 (0.0%) | +0.00 pp |
| False terminal | 0/64 (0.0%) | 0/64 (0.0%) | +0.00 pp |
| Valid through move 1 | 61/64 (95.3%) | 60/64 (93.8%) | -1.56 pp |
| Valid through move 8 | 49/64 (76.6%) | 38/64 (59.4%) | -17.19 pp |
| Valid through move 32 | 45/64 (70.3%) | 27/64 (42.2%) | -28.12 pp |
| Exact food, all test windows | 8479/9258 (91.6%) | 8475/9258 (91.5%) | -0.04 pp |
| Legal respawn | 615/794 (77.5%) | 403/794 (50.8%) | -26.70 pp |
| Exact random respawn coordinate | 15/794 (1.9%) | 11/794 (1.4%) | -0.50 pp |

Clean one-step foreground IoUs (head, body, food) were (1.0, 1.0, 1.0) originally and (1.0, 1.0, 1.0) for the replica. On 794 pickups, the replica missed food on 391 and produced duplicates on 0.

## Secondary interventions

| Respawn steering arm (794 cases) | Original hit rate | Replica hit rate | Difference |
|---|---:|---:|---:|
| Unedited | 10/794 (1.3%) | 5/794 (0.6%) | -0.63 pp |
| Fresh noise | 11/794 (1.4%) | 9/794 (1.1%) | -0.25 pp |
| Equal-norm random direction | 10/794 (1.3%) | 5/794 (0.6%) | -0.63 pp |
| Learned direction | 794/794 (100.0%) | 794/794 (100.0%) | +0.00 pp |
| Edit gain over own raw · hit | +98.74 pp | +99.37 pp | +0.63 pp |
| Edit gain over own raw · legal_food | +22.54 pp | +49.12 pp | +26.57 pp |
| Edit gain over own raw · strict | +97.98 pp | +98.61 pp | +0.63 pp |
| Edit gain over own raw · protected_ok | +13.10 pp | +6.55 pp | -6.55 pp |

| Static pixel edit · clean windows | Raw replica | Edited replica | Edited original | Difference vs original edit |
|---|---:|---:|---:|---:|
| +1 | 0/33 (0.0%) | 33/33 (100.0%) | 33/33 (100.0%) | +0.00 pp |
| +4 | 0/33 (0.0%) | 33/33 (100.0%) | 33/33 (100.0%) | +0.00 pp |
| +8 | 0/29 (0.0%) | 29/29 (100.0%) | 29/29 (100.0%) | +0.00 pp |
| +16 | 0/23 (0.0%) | 23/23 (100.0%) | 23/23 (100.0%) | +0.00 pp |
| +32 | 0/21 (0.0%) | 21/21 (100.0%) | 21/21 (100.0%) | +0.00 pp |

The persistence denominator contains only live, uneaten simulator targets. The safe-head cohort stays alive throughout. Initial pickups and history-only starts are retained in separate score files.

| Step-1 local dose for ≥90% hits | Original respawn | Replica respawn | Original head | Replica head |
|---|---:|---:|---:|---:|
| enc | 27.5% | 31.25% | no crossing | no crossing |
| b0 | 20% | 20% | no crossing | no crossing |
| d1 | 35% | 38.75% | no crossing | no crossing |
| b1 | 62.5% | 87.5% | 87.5% | 87.5% |
| d2 | 93.75% | 125% | 81.25% | 81.25% |
| mid | 75% | 175% | 81.25% | 81.25% |
| u1 | 68.75% | 75% | 87.5% | 87.5% |
| u0 | 62.5% | 68.75% | 75% | 68.75% |

Dose thresholds are empirical crossings on the same finite test grid. No-crossing entries are retained. Changes in baseline raw rollout or respawn quality qualify any narrow attribution to the head mechanism. The step and time budgets matched closely but not exactly; one training instance per condition cannot separate all training variance.

[Preregistration and original results](../RESULTS.md) · [Runbook](CURRENT_ACTION_RUNBOOK.md) · [Machine-readable comparisons](../runs/replications/current-action-v1/comparison.json) · [All dose results and tagged transfer](../runs/replications/current-action-v1/strength/strength.json).

## Rental closeout

At the user-reported $4.40/hour including storage, 80.52 minutes from deployment to full local verification corresponds to about $5.90. This is an estimate, not an invoice. The GPU stop was requested after verification and the user confirmed termination. The remainder of the analysis ran on the Mac.

Operational note: extraction on the mounted pod volume required `tar --no-same-owner -xzf ../current-action-v1.tgz`. The archive checksum, locked configuration and data were verified; file ownership was the only extraction adjustment.
