# Breakout editing experiments

The final EMA at update 244,768 was sampled on an M2 with three Euler steps, zero retries and paired noise. [Frozen-mask audit](mask-audit.json) · [Coverage at each horizon](coverage.csv).

## Cases and comparisons

The 607 records come from distinct training, validation and test episode splits, with a separate set of 32 event-diagnostic windows drawn from test episodes. The held-out rollout panel started with the historical 96 windows. One could not accommodate the earlier four-frame warm-up without crossing an episode boundary. Of the 95 remaining records, 84 have legal paddle targets, 86 have a verified alternate brick and 34 have a verified alternative moving ball. Counts refer to windows. Windows from the same episode can overlap. Paired percentile intervals resample whole episodes 2,000 times.

ALE was replayed from each episode seed. The factual replay had to reproduce the stored RGB and all RAM bytes. For paddle evaluation, change only the command into observation 7. For bricks, remove one exposed brick by clearing its two bitmap bits before stepping the emulator. For the ball, translate the live ball horizontally and reflect its horizontal speed. Require a visible, separated target and an opposite release velocity with matching protected objects during installation. These are constructed simulator branches. The brick set consists predominantly of exposed lower-row bricks.

Each persistence arm starts with the same four real observations, generates observations 4–7, and releases after 7. A k-step intervention acts only in the last k of those four generated moves. The unedited prefix is identical across matched arms. Autoregressive feedback uses the model's float RGB output. Saved viewable frames are uint8.

At each horizon, brick eligibility requires exact factual agreement on all 108 bits at *every* free move, and ball eligibility requires a unique factual ball within ±2 x and ±1 stored y at every move. Both apply to the raw model before any edit. Ordinary paired cases also require live below-wall references. Brick contacts, disappearance of the factual target and reference resets are censored as specified. All comparisons use the same mask within each object/horizon. For paddle, every planned case is retained in the all-started table. Its ordinary comparison uses simulator eligibility. The counterfactual can converge with the factual paddle at a wall, so a separate table retains only distinct reference positions.

## Readouts, interventions and measures

Ridge readouts share weights across spatial positions. Ball and paddle accuracy use 4×4 spatial bins and four-pixel horizontal bins, respectively. Balanced brick accuracy averages occupied- and empty-cell recall. Brick thresholds are calibrated on validation. The copy-last control uses the newest real context. Readouts at the last decoder are close to reading the denoising step’s image.

Each edit template is the mean *paired* change in a local feature patch between factual and alternate training branches under shared noise. Moving sprites use separate source-loss and destination-gain patches. Brick templates are grouped by row, and templates use within-stride phase when available. Training paddle branches include translated paddle histories as well as action-only pairs. At evaluation, positions to erase are decoded from the paired model draw. The requested destination comes from the frozen alternative. Existing exact target installations can require a zero edit.

The 12 positive doses span 2.5%–400% of the native activation norm on the union of the touched regions. Norms are computed after summing overlapping patches, including at clipped screen edges. The random control has the same support and realized norm for each case/site/step. The single-step pixel control changes only the newest input frame and samples with shared noise. In the persistence pixel controls, the output sprite or brick is repainted at the assigned installation moves, then fed back into the model. For the paused ball pair both frames carry the release position.

Single-step validation uses 24 cases per target and held-out evaluation uses 32, sampled by a fixed hash from that task's eligible pool. Each site’s smallest validation dose reaching 90% is transferred to test. If validation never crosses, report the best measured validation hit rate, then break ties by protected-object accuracy and smaller norm. The empirical held-out minimum is descriptive. First-step persistence sites were chosen using validation alone. Protected accuracy requires the untouched objects to match the alternative simulator. The RGB legality screen checks for one decoded ball and paddle within the field. Simulator-side legality is verified separately.

Every hit difference compares arms on the *same* alternative simulator target. A raw-target hit on the conditional brick panel is normally zero by construction, since the raw board matches the factual board and reference target contact is censored. The all-started estimates expose the effect of conditioning. Endpoint hits and uninterrupted hits from installation are separate fields. Snap-back requires a factual match after release with distinct targets. Ball velocity is the decoded displacement from the previous frame, scored within ±2 x and ±1 y of the alternative simulator displacement. Multiple paddle components are runs at least five columns wide. Geometry and component widths distinguish split sprites from two full paddles. A sustained missing-ball flag is a model dropout proxy. Life counters and terminal flags are available for simulator trajectories.

## Artifacts

- [Probe scores](probes.json) and [copy-last controls](probe-copy-controls.json).
- [Validation choices](validation-selection.json), [single-step controls and collateral](single-step.csv) and [all tested doses](dose-curves.csv).
- [Eligibility and censoring](coverage.csv), [rollouts by arm/horizon/stratum](persistence.csv), and [direct paired arm contrasts](arm-contrasts.csv). Counts for continuous retention, velocity and collateral use the row's n.
- [Paddle history by move](paddle-history-window.csv) and [sample rollouts](media.json).

## Reproduction

Run from the repository root with the [Breakout dependencies](../../README.md). The recorded experiment reads the dataset shards from `data/breakout/`, the EMA checkpoint from `runs/downloads/breakout-main/latest.pt`, and the original test case manifest and region index from `runs/breakout-final-plan/`. The above-wall diagnostic also reads the calibration replay named in that manifest. The case builder verifies the dataset and checkpoint digests. Prepared cases, templates and raw rollouts are written under `runs/breakout-edits/`.

```bash
for stage in cases common probes single persistence report; do
  .venv/bin/python -m dreamcade.games.breakout.study_"$stage" --denoising-steps 3 --respawn-retries 0 || break
done
```
