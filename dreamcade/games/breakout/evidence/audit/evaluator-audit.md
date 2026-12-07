# Breakout evaluator audit

The table covers all 20 original simulator failures. Each start is the global observation ID. Episode frame counts from reset. Move 0 is the newest seed frame. The four columns show the previous native screen, the audited native screen, the actual stored input at that decision, and the next native screen. Stored scanlines are doubled vertically for display. Slate gray in the stored panel marks locations outside the input. Cyan marks the RAM sprite box and yellow dots mark the left edge of the stored crop.

[Native frames, cases 1–10](native-failures-01-10.png) · [Native frames, cases 11–20](native-failures-11-20.png) · [Frame numbers, seeds, RAM coordinates and event counts](simulator-failures.json).

| Episode | Start | Episode frame | Move | RAM x, y in crop | Mechanism | Pixel or timing evidence | Corrected score |
|---:|---:|---:|---:|---|---|---|---|
| 23 | 20154 | 212 | +13 | 41, 80 | Paddle tip lost in crop | The isolated two-pixel tip lies on discarded native line 188 | Fail at +13 |
| 23 | 20422 | 471 | +4 | 56, 80 | Paddle tip lost in crop | The isolated two-pixel tip lies on discarded native line 188 | Fail at +4 |
| 24 | 22487 | 109 | +9 | -2, 74 | Outside side crop | Both columns fall outside the stored crop at RAM x=-2 | Fail at +9 |
| 24 | 22495 | 109 | +1 | -2, 74 | Outside side crop | Both columns fall outside the stored crop at RAM x=-2 | Fail at +1 |
| 24 | 23379 | 1007 | +15 | 55, 80 | Fully inside paddle | Uniform red paddle x=54..69 | Fail at +15 |
| 55 | 47607 | 367 | +20 | 1, 80 | Fully inside paddle | Uniform red paddle x=0..15 | Fail at +20 |
| 56 | 49983 | 505 | +15 | -2, 36 | Outside side crop | Both columns fall outside the stored crop at RAM x=-2 | Fail at +15 |
| 56 | 50001 | 529 | +21 | 98, 80 | Joined to paddle edge | A discarded tip on line 188 leaves one 17-column red run | Fail at +21 |
| 56 | 50106 | 631 | +18 | -2, 63 | Outside side crop | Both columns fall outside the stored crop at RAM x=-2 | Fail at +18 |
| 69 | 63295 | 240 | +20 | 50, 80 | Paddle tip lost in crop | The isolated two-pixel tip lies on discarded native line 188 | Fail at +20 |
| 69 | 63298 | 240 | +17 | 50, 80 | Paddle tip lost in crop | The isolated two-pixel tip lies on discarded native line 188 | Fail at +17 |
| 69 | 63399 | 335 | +11 | 62, 80 | Paddle tip lost in crop | The isolated two-pixel tip lies on discarded native line 188 | Fail at +11 |
| 69 | 64107 | 1054 | +22 | -2, 54 | Outside side crop | Both columns fall outside the stored crop at RAM x=-2 | Fail at +22 |
| 127 | 104975 | 603 | +19 | 65, 32 | Brick seam anchor | Blue row 31 touches the red body on rows 32–33 | Pass |
| 127 | 105155 | 787 | +23 | 99, 32 | Brick seam anchor | Blue row 31 touches the red body on rows 32–33 | Pass |
| 170 | 133619 | 124 | +13 | 116, 80 | Joined to paddle edge | A discarded tip on line 188 leaves one 18-column red run | Fail at +13 |
| 203 | 162375 | 43 | +11 | 1, 80 | Fully inside paddle | Uniform red paddle x=0..15 | Fail at +11 |
| 203 | 162376 | 43 | +10 | 1, 80 | Fully inside paddle | Uniform red paddle x=0..15 | Fail at +10 |
| 203 | 162386 | 43 | +0 | 1, 80 | Fully inside paddle | Uniform red paddle x=0..15 | Fail at +1 |
| 337 | 276075 | 342 | +32 | 35, 84 | Pre-loss blank | The native ball box is black four decisions before the life loss | Fail at +32 |

## What the pixels establish

These 20 clips include 16 distinct first-failure observations across nine episodes because the frozen windows overlap. The original model and simulator validity outcomes were reproduced case-for-case from the archived evaluator and pixels. Replaying the original action tapes from the original seeds reproduced the stored crop, all 128 RAM bytes and ALE frame counter at every audited observation and its neighbors. All 20 windows have zero tagged life loss, launch, relaunch and terminal transitions. In start 276075 the ball is already blank at +32. The life loss is at +36.

Twelve clips lose the separately identifiable ball at the paddle. Five show a two-pixel tip on native line 188, which the vertical crop omits. Five show full same-color overlap. Two show an overwide red paddle run after the tip is omitted, so a single stored frame leaves the side of contact ambiguous. In five other clips both ball columns are outside the stored crop at RAM x = −2. The native side wall is uniformly gray there. Strict scoring requires a unique detection from each stored frame. Guessing a hidden position from its neighbors would change that rule. RAM supplies diagnosis and reference positions.

The two recoverable misses are starts 104975 and 105155. A blue scanline at stored y=31 abuts a 2×2 red ball body at y=32–33. The old decoder put the top at 31, violating the ordinary-play boundary. The corrected RGB rule uses the two red rows as the position anchor only for this color-and-shape pattern. On all 15,657 frames of the independent validation split, 68 unique coordinates changed. All 68 corrected y coordinates matched RAM, and 67 matched both x and y. The paddle, brick board and candidate counts agreed with the previous decoder throughout. [Verification](decoder-verification.json).

## Paired final checkpoint

The 32-move denominator remains all 96 starts across 18 test episodes. The corrected simulator scores **78/96 (81.25%)**, up from 76/96. The corrected model scores **45/96 (46.88%)**, equal to its original score on every clip. As a sensitivity check, the model passes **44/78 (56.41%)** on the exact clips where the corrected simulator passes. Simulator RAM passes the same movement and board predicates on **96/96**, which distinguishes valid simulator motion from RGB observability. As a deliberately generous sensitivity check, waive every model violation on any transition that the reference also fails. Only **53/96** model clips then pass. The other **43/96** have at least one violation on a reference-passing transition. All-object tracking throughout the 32 moves scores **30/96** for the model.

| Ordinary one-step metric | Model | Simulator RGB |
|---|---:|---:|
| Ball within tolerance | 997/1,024 | 1,019/1,024 |
| Paddle within tolerance | 1,022/1,024 | 1,024/1,024 |
| Exact brick board | 1,020/1,024 | 1,024/1,024 |
| Removal F1 on 180 actual removals | 0.868 | 1.000 |

[Corrected counts, controls and per-case horizon scores](corrected-baseline.json). The original baseline artifacts retain the original decoder results.

Life-loss, relaunch, terminal and above-wall one-step strata were also rescored. Their metrics agreed with the original scores. There are zero held-out above-wall windows, and the separate 32-case calibration panel has 8/32 accurate model ball positions. These diagnostics are excluded from the ordinary-play decision.

## Reproduction

Run from the repo root with the original local data, archived evaluator and predictions. All rescoring uses three denoising steps and zero retries.

```bash
.venv/bin/python -m dreamcade.games.breakout.audit_cases
.venv/bin/python -m dreamcade.games.breakout.audit_scores final --respawn-retries 0 --denoising-steps 3
.venv/bin/python -m dreamcade.games.breakout.audit_scores verify --respawn-retries 0 --denoising-steps 3
```
