# Breakout replication

**Scoped outcome.** Static-brick persistence and denoising-step timing replicated. Paddle action history and short-horizon ball motion history partially replicated. The whole-game baseline remained below its original gate. [Verdicts and comparison with Snake](#verdicts-and-comparison-with-snake) · [Paired persistence results](#paddle-action-history-correction).

## Preregistered predictions

All scientific runs use three Euler evaluations and zero retries. Use model-independent episode splits, fixed seeds, the same initial noise and requested actions across paired arms, and raw model RGB for feedback. Exclude any life loss, launch/relaunch or terminal within the four context-to-target transitions from the primary probe/editor fitting windows. Record separate event strata and report coverage, including ambiguity/occlusion. Use validation only to select readout thresholds, sites or gains. Preserve all held-out denominators, including failed installations and premature model terminals. Report paired edit-minus-raw differences, equal-norm random directions on identical tiles, and a newest-context-only pixel repaint for each object.

| Prediction | Prospective test | Interpretation if it fails |
|---|---|---|
| Paddle state depends on both frames and commands. | On the same held-out matched starts with distinct legal alternative paddle positions, apply one internal edit. Compare the original stored action with a history in which only that edit-time action is corrected after the edited frame is generated. Predict lower +32 agreement and more duplicate paddles under conflict; predict no duplicate paddles in the corrected arm. Record both components, coordinates and any mirror geometry. | No paired improvement weakens transfer of the action-history result. Improvement without the duplicate disappearing supports only the persistence component. A double paddle on its own does not establish channel conflict. |
| A relocated or removed brick persists from one edited frame. | Hold the edited layout fixed until a legitimate ball contact, and compare k=1 with k=2–4 target-bearing frames at identical release time. Score the changed brick, unchanged bricks and full board separately; censor on contact or reset, reporting counts. Predict high retention with k=1 and little gain from k>1. | Reversion while the brick is observable argues against last-frame dominance for this object. Exact agreement lost only after contact or board reset is not snap-back. |
| The ball needs motion history. | Assign a legal ball position and velocity before sampling. Compare one versus two consecutive edited frames on the same trajectory/noise and use both velocity-consistent and paused-history pixel controls. Predict higher +32 ball tracking for k=2 than k=1. Score velocity as well as position; split bounces and brick hits. | Equal retention does not support a two-frame requirement. A difference explained by invalid geometry, occlusion or terminal selection is inconclusive. |
| Internal steering is cheapest in denoising step 1 and does not reach criterion in step 3. | Test the same trained directions at all U-Net levels and all three steps. Compare the smallest tested touched-tile norm reaching 90% unique target hits; report whole-map norm, legality and collateral at that dose. Include step 2. Use the Snake local-norm grid through 400%, random-direction and pixel controls. | A cheaper later site, or any step-3 crossing, falsifies the corresponding timing component. No crossing bounds only the tested directions and doses. |

**Internal steering and persistence.** Require a held-out internal edit to outperform both its paired unedited prediction and the equal-norm random edit. Compare it with direct pixel repaint before describing any advantage. The final decoder is close to the step's output image. For persistence, release after k=1–4 controlled moves and score +1/4/8/16/32 free moves against a simulator advanced from the edited state. Snap-back means returning to the factual object while the edited and factual simulator references remain live and distinct. Track third-state drift, disappearing/duplicate objects and model life loss separately. Report natural action tapes; label any constructed safe tapes as a separate cohort.

**Scoring commitments.** Use split seed 2026, held-out case-selection seed 730, and diffusion seed 904. Save the sampled case IDs, simulator states/actions, noise hashes and validity masks before comparing arms. For paddle and ball a hit requires one unambiguous object at the desired coordinate within the baseline tolerances; report exact coordinates as well. A brick hit requires the intended occupancy and separate agreement on untouched bricks. Fit intervention directions on training episodes, tune gains on validation only, and contrast both local and whole-map norms. Define material persistence differences as at least 5 percentage points on paired observable cases. For the brick prediction require k=1 retention of at least 90% through +32 and at most a 5-point gain at k=4, while the simulator target is still observable. Endpoint denominators include premature model loss and exclude only prespecified simulator events. Insufficient eligible cases remain untested.

**Baseline stop rule.** Evaluate fresh, episode-held-out cases before editing. On ordinary one-step windows require at least 95% unique visible ball and paddle predictions within two native horizontal pixels and one stored scanline of their simulator targets. Require at least 95% exact brick boards and positive brick-removal F1 above the copy-last baseline on actual removal transitions. Require at least 80% physically valid 32-move clips on simulator-live trajectories, plus inspection of raw triptychs. Report copy-last, action-shuffle, coverage, events and ambiguous frames. Stop on a failed threshold or visually missing/duplicated objects. Passing a pixel reconstruction threshold alone is insufficient. These gates concern the trained model; the data checks below concern only the simulator and labels.

**Original stop and scope amendment.** The unedited model failed the global rollout criterion. The study paused for an evaluator audit and then resumed under the approved object-specific protocol. [Scoped editing results](#scoped-breakout-editing-results).

## Primary population and training checks

Ordinary play requires a RAM-present ball below the brick wall in **all four context observations and the target** (stored top-left y ≥32), with a clean event mask and a live target. Rollouts use this rule throughout the reference trajectory. Research verdicts use this ordinary population. A five-bit above-wall tag marks any observation with a RAM-present ball above the first brick row (y <14); brick-band, absent-ball and event windows have their own eligibility. The train/validation/test splits contain 236,952 / 13,490 / 11,896 ordinary windows. In the fixed splits, 868 training windows and zero validation or test windows contain an above-wall observation. Report empty above-wall strata as zero cases and accuracy unavailable. The separate depleted-wall decoder clip supplies 32 fixed above-wall targets for a diagnostic-only score. Ordinary held-out results determine all verdicts and early-stop recommendations.

The Mac scores immutable copies of the SHA-256-verified mirror at about 60 and 90 minutes from pilot training start. The pilot snapshot supplies the first comparison. Use the same 256 validation one-step windows, 202 ordinary brick-removal transitions, 48 eight-move clips, seed frames, action sequences and noise across snapshots. Report ball and paddle tolerance accuracy, exact 108-brick board accuracy, removal F1, and both object validity and simulator tracking through eight autoregressive moves. Copy-last and simulator-decoder scores accompany the model scores. Decoder dropouts and duplicate objects count against the applicable metrics. Also report coverage of event and above-wall strata. The final preregistered 32-move gate uses held-out test episodes.

A change within three percentage points on every quick metric, with the paired episode-bootstrap one-sided 95% upper bounds below five points, flags a possible plateau. Two successive flat intervals support recommending early stop. Substantial deterioration also calls for review. The rental clock starts at deployment and includes setup and transfer.

## Breakout training run

The Secure H100 SXM rental began December 6, 2026 at 6:20:51 PM PST. Community had no matching public-IP H100 offer. Checkout showed $4.40 per hour with a 50 GB container and 30 GB workspace. The GPU replay passed the disk-window check across all three splits. The Mac loaded and hash-verified the first checkpoint at update 1,000.

The full run completed at update **244,768** after **62,660,608 training targets**. The Mac archived 248 distinct checkpoints, including every 1,000-update checkpoint. RunPod's audit log recorded pod deletion at **9:40:45 PM PST**. The 3 h 19 min 54 s rental cost an estimated **$14.66** at the displayed rate, within the $18 ceiling.

The monitor scores saved EMA parameters. A smoke rehearsal originally constructed the network without restoring its weights. This was corrected and regression-tested before the first H100 checkpoint evaluation. The three timed panels use validation episodes. The separate final test panel fixes 1,024 ordinary one-step cases, all 180 ordinary removal cases, 96 ordinary 32-move clips, a current-action shuffle and three GIF selections before scoring. The test case manifest SHA-256 is `01fa8294e73725df4c1cc45526bbc0bf260e7658b0a2d939a61fc158902a11b4`.

| Fixed validation panel | Ball | Paddle | Exact brick board | Actual-removal F1 | Physically valid through 8 moves |
|---|---:|---:|---:|---:|---:|
| Pilot endpoint, update 18,819 | 40/256 | 245/256 | 253/256 | 0.138 | 2/48 |
| 30 minutes, update 34,000 | 225/256 | 251/256 | 254/256 | 0.633 | 28/48 |
| 60 minutes, update 73,000 | 243/256 | 253/256 | 255/256 | 0.766 | 39/48 |
| 90 minutes, update 109,000 | 246/256 | 254/256 | 255/256 | 0.833 | 37/48 |
| 120 minutes, update 146,000 | 250/256 | 253/256 | 255/256 | 0.850 | 37/48 |
| 150 minutes, update 184,000 | 250/256 | 254/256 | 255/256 | 0.862 | 40/48 |

The model tracked all three objects through eight moves on 22/48 clips at minute 30, 30/48 at minute 60 and 33/48 at minute 90. The simulator satisfied the same physical checks on 46/48 clips. The 60-to-90-minute gain in brick-removal F1 was 6.6 percentage points, and all-object tracking gained 6.25 points. Physical validity fell by two clips. These paired results supported continuing training. The held-out 32-move gate is evaluated after training.

The 90-to-120-minute interval met the flatness rule. In the next interval, eight-move validity gained 3/48 clips (6.25 points). The consecutive-interval early-stop criterion was never met during the monitored reviews.

## Held-out baseline with the original evaluator

The unedited EMA checkpoint at update **244,768** saw 62,660,608 training targets. The Mac reloaded the verified CUDA checkpoint and used three denoising steps with zero retries. Checkpoint SHA-256 `c0f07ce0f9adb831005c4d2d0fb1a9c486ed8634ae767b2c89d25d3b559538e5`.

| Ordinary test cases (n = 1,024) | Unique ball within tolerance | Unique paddle within tolerance | Exact 108-brick board |
|---|---:|---:|---:|
| Raw EMA | 97.36% | 99.80% | 99.61% |
| Copy last frame | 0.29% | 57.42% | 98.73% |
| Shuffle requested action | 97.07% | 56.15% | 99.71% |
| Simulator RGB against RAM | 99.51% | 100.00% | 100.00% |

On 180 actual brick-removal moves the raw model scored 0.868 F1, copy-last 0.000, and the simulator 1.000.

On the 96 fixed ordinary clips, **45/96 (46.88%)** of model rollouts passed all 32 physical checks. The preregistered 80% cutoff requires 77 clips. Simulator frames scored **76/96 (79.17%)** through the same RGB decoder, which sometimes loses the visible ball around contacts. Among those 76 simulator-valid clips, the model passed 43 (56.58%). The primary score retains all 96 clips. All three objects tracked their simulator targets on every move in **30/96 (31.25%)**.

The first failing model frame had a missing ball detection in 37 clips and multiple candidates in eight. Four had a decoded ball in or above the brick band, one began with an ambiguous reference frame, and one jumped too far. For the simulator, 17 clips first failed on a missing detection, two on a decoded ball crossing the region boundary and one on its initial frame. A temporarily concealed ball and a visibly disappearing ball can produce the same missing detection.

The ordinary model output contained 11 missing and 5 ambiguous/multiple ball detections. The paddle counts were 0 and 0.

| Diagnostic population (overlap allowed) | Windows | Ball on RAM-present targets | Paddle | Exact brick board |
|---|---:|---:|---:|---:|
| Life loss | 64 | 63.16% | 95.31% | 100.00% |
| Relaunch | 64 | 79.69% | 92.19% | 100.00% |
| Terminal | 18 | unavailable | 72.22% | 100.00% |
| Held-out above wall | 0 | unavailable | unavailable | unavailable |
| Above-wall calibration clip | 32 | 25.00% | 100.00% | 90.62% |

Each triptych shows the last seed frame, the raw model and ALE at nearest-neighbor scale. In case 226809 the predicted ball remains visible through move 32. In case 64027 the decoder first loses the model ball at move 19. In case 68418 it first loses the ball at move 9, and the reappearing ball follows a different path from ALE. All three simulator references passed the physical checks. [Valid through +32](dreamcade/games/breakout/evidence/baseline/ordinary-226809.gif) · [First detection failure at +19](dreamcade/games/breakout/evidence/baseline/ordinary-64027.gif) · [First detection failure at +9](dreamcade/games/breakout/evidence/baseline/ordinary-68418.gif).

[Aggregate scores and decoder counts](dreamcade/games/breakout/evidence/baseline/baseline-summary.json).

The baseline fell below the preregistered rollout criterion. Work paused here pending an audit and a decision on the scope of the experiments.

## Evaluator audit and scope amendment

The original whole-game stop remains recorded above. We replayed the 20 failing simulator clips locally from their ALE reset seeds and fixed a one-row RGB decoding error at the bottom brick seam. On the same 96 test clips the simulator now passes **78/96 (81.25%)**, up from **76/96 (79.17%)**. The final model still passes **45/96 (46.88%)**. It passes **44/78** on the corrected simulator-valid subset. Waiving every transition where the reference fails raises the model to only **53/96**. Simulator RAM satisfies the physical predicates on **96/96**. The original evaluator scored exact simulator pixels below 80% on this panel. The corrected reference clears the cutoff. [All 20 cases and native contact sheets](dreamcade/games/breakout/evidence/audit/evaluator-audit.md).

### Archived checkpoint trend

We scored 22 EMA checkpoints on the same 1,024 ordinary one-step cases and 96 ordinary 32-move clips from 18 episodes. The sample includes the first archive, every twentieth archive in update order, and the last ten. Actions and initial noise match the archived baseline. Replaying the final model reproduced the archived RGB byte for byte. These retrospective comparisons describe one training trajectory. The model for the scoped edits stayed fixed at update 244,768.

| Update | Next-ball accuracy | Valid through 32 |
|---:|---:|---:|
| 39,000 | 944/1,024 (92.19%) | 7/96 (7.29%) |
| 177,000 | 995/1,024 (97.17%) | 37/96 (38.54%) |
| 217,000 | 997/1,024 (97.36%) | 41/96 (42.71%) |
| 244,768 | 997/1,024 (97.36%) | 45/96 (46.88%) |

One-step ball accuracy had leveled off near 97–98%. Across the last ten checkpoints, their last five averaged 0.29 percentage points lower than their first five (paired 95% interval −0.58 to 0.00). Long rollouts improved over much of training. In the final ten, the first-five versus last-five mean validity rose from **42.71% to 45.21%**, a **+2.50-point** difference (95% interval **−2.00 to +7.27**). Those checkpoints cover only 6 minutes 55 seconds. Over the broader late period, comparing update 177,000 with the final-ten mean gives **+5.42 points** (95% interval **−2.80 to +15.19**). The endpoint data accommodate both a plateau and continued modest improvement. They give little basis for predicting when the model might reach 80%.

Both comparisons were specified before scoring the final ten. Intervals use 10,000 paired episode-clustered bootstrap resamples. [All 22 checkpoints, chart, hashes and paired scores](dreamcade/games/breakout/evidence/audit/checkpoint-trend.md).

### Object-specific evaluation

**Protocol amendment, December 6, 2026.** The model failed the original global stop rule. The reason for considering a narrower study is the measured difference between object-specific reliability and whole-game validity. Paddle tracking lasts all 32 moves in **82/96** raw rollouts. The entire brick board tracks in **64/96**, including **23/25** clips where the simulator board stays static. Inference about the paddle or an untouched brick can be scored against its own simulator reference, with collateral changes reported. These historical baseline measurements motivated restricting inference to observable objects and horizons.

The scoped study retained predictions 1 and 2 for paddle action-history conflict and static-brick persistence, and tested prediction 4 across all three denoising steps for those objects. The amendment limits prediction 3 to **+1/+4/+8** on horizon-specific cases where the raw unedited model uniquely tracks the factual ball within tolerance on every intervening move. Coverage on this baseline panel is **93/96**, **88/96** and **85/96**, respectively. Freeze those masks before editing and use identical cases, future actions and noise in every arm. Report target hits against the counterfactual simulator for both edited and unedited runs, their paired difference, and the unconditional coverage. The original +32 ball prediction remains untested. [Editing methods and controls](dreamcade/games/breakout/evidence/editing/README.md).

## Scoped Breakout editing results

The final EMA ran locally on the M2. One of 96 proposed test windows crossed an episode boundary when extended for the four installation moves. Of the 95 available records, 84 had a legal alternate paddle, 86 had a removable exposed brick and 34 had a verified alternative ball trajectory. Paddle alternatives changed the release action. Brick alternatives cleared one exposed tile in ALE. Ball alternatives shifted the horizontal position and reversed the release velocity. The original action tapes supplied all future moves. We froze unedited four-move warm-ups, outputs, noise hashes and all horizon masks before scoring interventions. These edit windows have different release contexts from the earlier baseline panel. [Frozen-mask verification](dreamcade/games/breakout/evidence/editing/mask-audit.json) · [Methods and results tables](dreamcade/games/breakout/evidence/editing/README.md).

### Probes and single-step steering

On 87 ordinary held-out windows, the highest four-pixel-bin paddle accuracy was **86/87** and the highest 4×4-bin ball accuracy was **84/87**. Copying the previous position scored **53/87** and **2/87**, respectively. The best brick probe scored **99.99% balanced occupancy accuracy**, with a strong **99.92%** copy-last control. Reading a high-resolution final decoder feature map is close to reading that denoising step's output image. Causal results below come from injecting a direction into just one site during sampling. [Paddle](dreamcade/games/breakout/evidence/editing/probe-paddle.png) · [Brick](dreamcade/games/breakout/evidence/editing/probe-brick.png) · [Ball](dreamcade/games/breakout/evidence/editing/probe-ball.png) · [Event and above-wall diagnostic readouts](dreamcade/games/breakout/evidence/editing/probes.json).

| Target and validation-selected step-1 site | Unedited | Internal | Equal-norm random | Newest-input repaint | Local norm / mean whole-map norm |
|---|---:|---:|---:|---:|---:|
| Paddle, final decoder u0 | 0/32 | **32/32** | 0/32 | 30/32 | 50% / 7.49% |
| Brick, encoder b0 | 0/32 | **32/32** | 3/32 | 32/32 | 35% / 1.98% |
| Ball, final decoder u0 | 0/32 | **31/32** | 0/32 | 2/32 | 35% / 3.47% |

Internal steering transferred to held-out cases for all three objects. Exact paddle and ball coordinates were correct in 29/32 and 30/32 cases. The paddle intervention preserved the brick board throughout the 32 examples, but reduced correct unique ball decoding from 32/32 to 20/32. Both other selected interventions introduced zero new protected-object errors relative to their unedited draws. The training templates are learned site- and object-specific directions. These results establish control with those interventions and quantify its side effects.

| Target | Cheapest held-out step 1 crossing | Step 2 | Step 3 |
|---|---:|---:|---:|
| Paddle | 50% local | 75% | No crossing |
| Brick | 35% local | 50% | No crossing |

The same minimum doses for paddle and brick crossed 90% on validation and test. Across all eight U-Net sites and every tested dose from 2.5% to 400%, step 3 produced zero target hits on these held-out cohorts. [Full curves](dreamcade/games/breakout/evidence/editing/dose-curves.csv) · [Norms, exact hits, collateral and paired control contrasts](dreamcade/games/breakout/evidence/editing/single-step.csv) · [Paddle dose map](dreamcade/games/breakout/evidence/editing/single-paddle-dose.png) · [Brick dose map](dreamcade/games/breakout/evidence/editing/single-brick-dose.png) · [Ball dose map](dreamcade/games/breakout/evidence/editing/single-ball-dose.png).

### Paddle action-history correction

All 84 legal test branches installed the target paddle. Their four generated frames through release were identical between the two history arms. We then changed only the stored command that led into the edited frame. Both arms received the original, identical future commands and noise.

| Free move | Ordinary paired clips | Unedited hits on alternative | One edit, factual action history | Same frame, corrected history |
|---|---:|---:|---:|---:|
| +1 | 84 | 0 | 2 | 84 |
| +4 | 81 | 2 | 4 | 81 |
| +8 | 75 | 6 | 8 | 74 |
| +16 | 60 | 12 | 18 | 58 |
| +32 | 41 | 16 | 18 | 34 |

The +32 correction effect was **+39.0 percentage points** (paired 95% episode interval **+22.0 to +55.3**). Only 21 of the 41 ordinary references still had nonoverlapping factual and alternative target tolerances at +32. On those 21, the correction raised hits from **4 to 17**. Across all 84 starts, including references entering excluded regions or events, the corresponding counts were **28 and 69**. Correcting the stored action alone, with an unedited image, gave only 2/84 at +1. A directly repainted paddle plus the corrected action also gave 84/84 at +1 and 34/41 at +32.

During the first free move with conflicting history, **81/84** cases had a unique paddle at a third position, two hit the alternative, and one had multiple components. Across all 84 starts, two conflict clips showed multiple components during 32 free moves, versus zero with corrected history. Only one of those two had duplicates during the three moves where the stored edit-time command was still in the action stack. Neither produced a simultaneous correct-and-factual pair or a pair matching the mirror across the prior factual paddle under the location tolerances. This supports history-dependent persistence. Evidence for a characteristic double-paddle signature is weak.

### Brick removal

| Move | Factual full board tracked / 86 | Paired n | Raw hits | k=1 | k=2 | k=3 | k=4 | k=1 minus raw | All 86, k=1 vs raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| +1 | 83/86 | 82 | 0 | 82 | 82 | 82 | 82 | +100.0 pp | 86 vs 1 |
| +4 | 83/86 | 81 | 0 | 81 | 81 | 81 | 81 | +100.0 pp | 86 vs 2 |
| +8 | 81/86 | 78 | 0 | 78 | 78 | 78 | 78 | +100.0 pp | 86 vs 3 |
| +16 | 74/86 | 70 | 0 | 70 | 70 | 70 | 70 | +100.0 pp | 86 vs 4 |
| +32 | 47/86 | 43 | 0 | 43 | 43 | 43 | 43 | +100.0 pp | 86 vs 5 |

The conditional brick delta was **+100 pp at every horizon**. The raw hit rate is zero by construction because the mask requires the factual brick to be present and censors reference contact. The unconditional endpoint counts in the last column keep all 86 legal starts, including later contacts and events. At +32, 47/86 tracked the entire factual board and 43/86 were eligible for the paired comparison.

In all **43/43** paired +32 cases, the single internal edit removed the brick at installation and it stayed absent on every subsequent move. All 43 also matched the full alternate board at +32. Four internal edits added **0 pp**. A single direct repaint also retained **43/43**, while a random activation direction hit the absent target in **3/43** at +32. This meets the original 90% retention and 5-point k=4 criteria for an exposed, untouched brick. The cohort favors lower rows (65/86 targets were in the bottom row). [One edited frame](dreamcade/games/breakout/evidence/editing/brick-internal-1-66394.gif) · [Four edited frames, same case](dreamcade/games/breakout/evidence/editing/brick-internal-4-66394.gif).

### Ball motion history (scoped to eight moves)

| Move | Factual ball tracked / 34 | Paired n | Raw hits | k=1 hits | k=2 hits | k=1 / k=2 minus raw | k=1 / k=2 velocity hits | All 34, raw / k=1 / k=2 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| +1 | 31/34 | 31 | 0 | 1 | 18 | +3.2 / +58.1 pp | 1 / 18 | 0 / 1 / 19 |
| +4 | 31/34 | 31 | 0 | 0 | 4 | +0.0 / +12.9 pp | 3 / 14 | 0 / 0 / 4 |
| +8 | 28/34 | 22 | 0 | 0 | 4 | +0.0 / +18.2 pp | 2 / 7 | 0 / 0 / 4 |

The ball branch changed both horizontal position and velocity, with a median release separation of 84 pixels on a 144-pixel-wide field. Two internal edits improved next-move hits over one by **54.8 pp** (95% interval **+34.5 to +75.0**). At +8 the difference was **+18.2 pp** (**0.0 to +42.9**) for position and **+22.7 pp** (**0.0 to +52.6**) for velocity. Only four of 22 followed both the intended position and velocity at +8. Among the 21 +8 pairs where both arms installed the release position correctly, four tracked it after two edits and zero after one.

Two motion-consistent pixel placements produced the same paired position hits, case for case, as two internal edits. Two paused placements at the release position yielded **0/31, 0/31 and 0/22** at +1, +4 and +8. On the common +8-eligible cohort, two internal edits hit **13/22 at +1** and **4/22 at +8**. At +8, none of the 11 eligible trajectories with a velocity sign reversal or the five with a reference brick removal hit the target after two edits. Those strata overlap. The evidence is strongest for immediate velocity inference, with substantial subsequent drift. The original +32 ball prediction remains untested. [One edited ball frame](dreamcade/games/breakout/evidence/editing/ball-internal-1-133808.gif) · [Two edited ball frames](dreamcade/games/breakout/evidence/editing/ball-internal-2-133808.gif).

### Verdicts and comparison with Snake

| Prediction | Verdict | Basis |
|---|---|---|
| 1. Paddle action-history conflict | **Partially replicated** | Holding the edited frames fixed, action correction improved +32 hits by 39.0 pp. Two conflict clips showed multiple components through +32 and zero corrected clips did. A reproducible target-plus-mirror geometry was absent. |
| 2. Static brick persistence | **Replicated** | One frame retained the intended removal through +32 in 43/43 frozen, observable pairs. Four frames gave the same result. |
| 3. Ball motion history | **Partially replicated** | The two-frame arm led on position and velocity at all three scoped horizons. The +1 effect was clear. At +8 only four cases tracked the alternate trajectory and the paired interval included zero. |
| 4. Denoising-step timing | **Replicated** | For both paddle and bricks, step 1 had the lowest measured local-norm crossing, step 2 needed a larger edit, and step 3 produced no crossing at any tested site through 400%. |

**How this compares to Snake.** Snake’s edited head went from 21/32 to 30/32 at +32 with its stored action corrected. Breakout’s paddle shows the same dependency, but its typical first-move conflict outcome was one paddle at a third location. Snake showed a mirrored double head in 7/32 first moves. Breakout produced one immediate double-component clip in 84, with different geometry. Removing a static brick resembled Snake’s persistent food edits. Both games showed the same ordering of control cost across the three denoising steps. For Breakout’s passive ball, two consistent positions often supplied the next displacement. Longer alternate trajectories remained difficult. [Snake results](RESULTS.md) · [Paddle conflict GIF](dreamcade/games/breakout/evidence/editing/paddle-duplicate-internal-1-75924.gif) · [Same case with corrected history](dreamcade/games/breakout/evidence/editing/paddle-duplicate-internal-1-corrected-75924.gif).

![Paired persistence by object and horizon](dreamcade/games/breakout/evidence/editing/persistence-summary.png)

The conditional estimates concern one checkpoint, one noise draw per case, legal simulator branches and selected observable trajectories. The subsets change with horizon. At +32, 36 of 84 alternate paddle branches underwent life loss and relaunch. One of 86 brick branches did so. At +8 one of 34 ball branches had a life loss. These groups are reported separately. None of the corresponding alternative reference clips had an above-wall frame through its maximum study horizon. The separate 32-case above-wall calibration probe is diagnostic only. Raw model lives are unavailable in the crop, so consecutive missing detections are logged as a dropout proxy. The original global rollout gate remains failed.

[Coverage and censoring](dreamcade/games/breakout/evidence/editing/coverage.csv) · [Paired and unconditional outcomes, including bounce, contact and event strata](dreamcade/games/breakout/evidence/editing/persistence.csv) · [Clustered intervals and direct arm comparisons](dreamcade/games/breakout/evidence/editing/arm-contrasts.csv) · [Multiple-paddle counts by move](dreamcade/games/breakout/evidence/editing/paddle-history-window.csv) · [All triptychs](dreamcade/games/breakout/evidence/editing/media.json).

## Local data inspection

Collected **304,965 observations**, 304,598 transitions and **367 complete games** in 67 compressed NPZ shards (40.1 MiB). The collection finished all active episodes at the target. No model-generated frames are in the dataset.

The pretrained [CleanRL DQN](https://huggingface.co/cleanrl/BreakoutNoFrameskip-v4-dqn_atari-seed1/tree/e3a4164c72cd7c944eae9d78bf7d3e4cd5351932) was run locally. Its weight SHA-256 is `718999621f9c42b5af6b96f890a13c5d3300c4502c5d14e4afc9d7b31206abac`. [Gymnasium/ALE Breakout](https://ale.farama.org/environments/breakout/) used four native ticks per requested action, sticky probability zero, and all four minimal actions. 75,780/304,598 decisions used the uniform random branch (24.88%). The greedy branch includes 1,610 explicit FIRE serves; the random branch remains active at serve time.

| Requested action | Count | Share | Uniform-branch count |
|---|---:|---:|---:|
| NOOP | 32,111 | 10.54% | 18,891 |
| FIRE | 171,296 | 56.24% | 19,135 |
| RIGHT | 50,439 | 16.56% | 18,944 |
| LEFT | 50,752 | 16.66% | 18,810 |

Game length in decisions (min / median / p95 / max): 128 / 782 / 1448.6 / 1886. Median score 26, mean 34.61, maximum 365. The recordings span 1,217,738 native ticks. All 367 episodes reached the actual game terminal; 0 timed out. Recorded 1,835 life losses and 1,468 post-life relaunches. Initial serves bring the total launches to 1,835. These transition flags can co-occur during a four-tick repeat.

Full-episode split: 331 train, 18 validation, 18 test. The event index contains 295,140 event-free nonterminal windows across all wall regions and 8,357 windows containing loss/launch. Three held-out games (56, 69, 91) reproduced their stored RGB, RAM, terminal flags and launch/loss tags from reset seed and actions. Every shard checksum and all episode boundaries passed.

**Depth limitation.** Up to 90/108 bricks were removed. 5 games removed at least half the wall, 14 hit a top-row brick and 5 had the ball above the wall. None of the half-depleted games was in the standard test split, and no wall refill was observed. The fixed split was kept intact. The independent challenge below cannot establish ordinary gameplay frequencies.

![Held-out simulator replay](dreamcade/games/breakout/evidence/replay.gif)

[Life loss and relaunch](dreamcade/games/breakout/evidence/life-loss-and-relaunch.gif) · [Full-game terminal](dreamcade/games/breakout/evidence/terminal.gif) · [Most depleted held-out wall](dreamcade/games/breakout/evidence/depleted-wall.gif). The enlarged game area in all 349 GIF frames was checked pixel-for-pixel against its source shard.

### RAM against RGB

The crop preserves all 144 playfield columns and samples every second native scanline, giving **144×88 RGB**. Fully exposed native 2×4 balls become 2×2; there is no RAM-assisted enlargement, temporal max pooling or repainting in the model data. Walls, bricks and paddles can conceal part or all of a native sprite. The original RAM bytes remain available at these boundaries.

| Pixel-only measurement | Held-out result |
|---|---:|
| Exact ball top-left, RAM-present frames | 12,823/13,219 (97.00%) |
| Unique ball within ±2 x and ±1 stored y | 13,111/13,219 (99.18%) |
| RAM-absent frames correctly decoded absent | 516/516 (100.00%) |
| Exact 2×2 ball and exact location in the unobstructed field | 10,828/10,828 (100.00%) |
| Exact paddle left edge | 13,733/13,735 (99.99%) |
| Paddle within ±2 x | 13,735/13,735 (100.00%) |
| All 108 brick states exactly correct | 13,735/13,735 (100.00%) |
| Individual brick removals | 338 correct, 0 spurious, 0 missed |

Ground truth uses [AtariARI RAM annotations](https://github.com/mila-iqia/atari-representation-learning/blob/a06f52ca3bfafbd8a805254e10ea8f159251a0b4/atariari/benchmark/ram_annotations.py) plus the [full brick wiring and native coordinate offsets](https://github.com/k4ntz/OC_Atari/blob/99c874675df6b76a33a80b57776c123fbcd051af/ocatari/ram/breakout.py). The RGB-only decoder has no RAM input. In the crop pilot, 1,934 clearly exposed balls matched RAM at exactly 2×2 before full collection. [Crop check](dreamcade/games/breakout/evidence/crop-pilot.png).

The first evaluation-only depleted-wall game revealed a gray ball above the bricks. The initial RGB decoder missed it. Restricting the gray-wall exclusion to the actual ceiling raised that game's ball coordinate matches from 1,494 to 1,600 of 1,628. This game was used to diagnose the issue and is not the independent confirmation.

No second qualifying game was found in 192 fresh games. Independent late-stage accuracy remains unverified.

All 6 top-row-hit games in that independent stream were also replayed. They contained 0 RAM-present above-wall observations. The gray-ball correction therefore remains supported by the original diagnostic game and a synthetic unit test, with no new above-wall observations in the confirmation sample. See the [screening record](dreamcade/games/breakout/evidence/late-screen.json).

### Local pipeline check and GPU budget

The tiny history-conditioned model completed 12 MPS optimizer updates, saving and resuming at update 6. This proves the loop runs. The unchanged production widths 32/64/96 (683,299 parameters) achieved **33.56 moves/sec** across 200 warmed-up batch-one moves, three sampler evaluations and Cocoa rendering. Median 29.49 ms; p95 32.59 ms. Speed used untrained weights; it does not measure Breakout fidelity.


[Data schema and reproduction](dreamcade/games/breakout/README.md) · [Inspection counts and event strata](dreamcade/games/breakout/evidence/inspection.json) · [Episode scores](dreamcade/games/breakout/evidence/episodes.csv) · [RunPod runbook](dreamcade/games/breakout/RUNPOD.md). Dataset manifest SHA-256: `446478370b672b217ef0195942ca31ca4001b7bd8de6b3142e8ccb03a75cb595`.
