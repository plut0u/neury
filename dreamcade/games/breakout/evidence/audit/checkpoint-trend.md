# Archived Breakout checkpoints

Every row uses the same 1,024 ordinary one-step cases and 96 ordinary 32-move tapes from 18 test episodes. The final EMA checkpoint stays fixed. Earlier checkpoints are retrospective comparisons. Three Euler steps, zero retries, initial seed frames, requested actions and per-case noise are shared. The regenerated final RGB arrays matched the archived frames byte for byte.

![One-step and 32-move outcomes](checkpoint-trend.png)

| Update | Ball hits / 1,024 | Ball accuracy | Valid clips / 96 | 32-move validity |
|---:|---:|---:|---:|---:|
| 1,000 | 0 | 0.00% | 0 | 0.00% |
| 19,000 | 215 | 21.00% | 0 | 0.00% |
| 39,000 | 944 | 92.19% | 7 | 7.29% |
| 59,000 | 977 | 95.41% | 19 | 19.79% |
| 78,000 | 989 | 96.58% | 21 | 21.88% |
| 98,000 | 984 | 96.09% | 28 | 29.17% |
| 117,000 | 991 | 96.78% | 31 | 32.29% |
| 137,000 | 990 | 96.68% | 35 | 36.46% |
| 157,000 | 989 | 96.58% | 37 | 38.54% |
| 177,000 | 995 | 97.17% | 37 | 38.54% |
| 197,000 | 998 | 97.46% | 40 | 41.67% |
| 217,000 | 997 | 97.36% | 41 | 42.71% |
| 236,000 | 1003 | 97.95% | 42 | 43.75% |
| 237,000 | 1006 | 98.24% | 44 | 45.83% |
| 238,000 | 1003 | 97.95% | 38 | 39.58% |
| 239,000 | 997 | 97.36% | 41 | 42.71% |
| 240,000 | 995 | 97.17% | 40 | 41.67% |
| 241,000 | 1000 | 97.66% | 41 | 42.71% |
| 242,000 | 1000 | 97.66% | 45 | 46.88% |
| 243,000 | 997 | 97.36% | 44 | 45.83% |
| 244,000 | 995 | 97.17% | 42 | 43.75% |
| 244,768 | 997 | 97.36% | 45 | 46.88% |

## Paired late-training comparisons

The table gives percentage-point differences and two-sided 95% episode-bootstrap intervals. The final ten cover updates 236,000–244,768, about 6 min 55 s of the rental. The broader comparison begins about 53 min before the final save. Intervals reflect variation across the sampled episodes at fixed noise. One training run provides no between-run uncertainty estimate.

| Comparison | Next-ball accuracy | 32-move validity |
|---|---:|---:|
| Update 177,000 to final-ten mean | +0.42 [+0.03, +0.84] | +5.42 [-2.80, +15.19] |
| First-five mean to last-five mean within final ten | -0.29 [-0.58, +0.00] | +2.50 [-2.00, +7.27] |
| First to last checkpoint within final ten | -0.59 [-1.28, +0.00] | +3.12 [-6.02, +10.68] |
| Local linear slope over final ten, points per 10k updates | -0.89 [-1.52, -0.30] | +3.54 [-4.77, +12.39] |

[CSV and checkpoint hashes](checkpoint-trend.csv) · [Case IDs and paired binary scores](trend-pairing.npz) · [Bootstrap contrasts](trend-contrasts.json).

## Reproduction

From the repo root, run the replay and scorer in order, followed by the optional chart/report step. The replay verifies each checkpoint and the stored case, action and noise identities.

```bash
.venv/bin/python -m dreamcade.games.breakout.checkpoint_trend --respawn-retries 0 --denoising-steps 3
.venv/bin/python -m dreamcade.games.breakout.audit_scores trend --respawn-retries 0 --denoising-steps 3
uv run --no-project --with matplotlib python -m dreamcade.games.breakout.trend_report
```
