# Breakout editing study

**Approved December 6, 2026.** The final checkpoint remains fixed at update 244,768. The original 32-move gate failed. This proposal limits the claims to objects and time horizons for which factual baseline performance can be quantified. The corrected simulator clears the 80% gate. The model still scores 45/96. Long-rollout validity improved over training, with an inconclusive +2.50-point change between the two halves of the final ten checkpoints. I recommend the local object-specific study using the final model. The original whole-game stop stays in the record. [Evaluator audit](evidence/audit/evaluator-audit.md) · [Checkpoint trend](evidence/audit/checkpoint-trend.md).

## 1. Freeze cases and counterfactual references

Use the existing episode split, sampler, RAM labels and corrected RGB decoder. For each case, save the episode ID, start, release time, simulator states, requested actions, edit target and noise hashes. Select legal alternatives before sampling. Verify that restoring the factual state reproduces the archived pixels and that the alternate state renders the intended object, velocity or brick change. Inspect the next simulator move for unintended changes.

Keep the ordinary below-wall population primary. Tag life loss, relaunch, terminal, above-wall and visually ambiguous frames separately. Fit probes and directions on training episodes, select doses on validation, and keep the final checkpoint locked. The checkpoint trend is a retrospective description on the fixed test panel.

**Deliverable:** a case manifest, reference replay checks and counts of eligible cases per object and horizon. Freeze each factual baseline before inspecting edited outputs.

## 2. Probe and test single-step control

Reuse the U-Net hooks and editing routines in `neury/probing.py` and `neury/editing.py`. For paddle and bricks, fit probes at every U-Net level and each of the three denoising steps. Publish held-out readout heatmaps before interpreting edits. Treat the final decoder as close to reading the step’s output image.

For each legal target, compare an internal edit with unedited sampling, an equal-norm random direction and a newest-context pixel repaint. Use shared initial noise, three denoising steps and zero retries in every arm. For **prediction 4**, measure the minimum validation-selected dose meeting the 90% unique-hit criterion at each layer and step. Report held-out hits, legality, duplicate objects, whole-map and touched-region norms, and collateral changes. Keep step 2 in the comparison and state the maximum tested dose for a failed step-3 crossing.

**Deliverable:** paired results and triptychs for paddle and brick control. Report eligibility and failed installations. A probe alone provides no causal verdict.

## 3. Paddle and brick persistence

For **prediction 1**, branch ALE with the action that produces the alternative paddle position. Install the same edited model frame under the same noise in both history arms, then vary only the stored edit-time action. Use identical future commands. Compare position, duplicates and their geometry against the alternate simulator, and count factual snap-back, third positions and collateral ball/brick changes at +1/4/8/16/32. Retain all planned paddle cases, including baseline or edited failures.

For **prediction 2**, choose a legal altered brick board. Compare k=1–4 consecutive target-bearing frames at a common release time. Score the changed brick, untouched bricks and exact board. Censor legitimate subsequent reference contact or reset under the original rule and report its denominator. A missed contact and a spontaneous return of the factual brick are different events.

For bricks, freeze a separate eligibility mask at +1/+4/+8/+16/+32 before any edit. Include a case only when the unedited model tracks the full factual board exactly at every move through that horizon. Apply the identical mask to both arms and all k, report edited minus unedited on the same counterfactual targets, and publish eligible/total plus all-started results alongside contact/reset censoring.

For both objects, publish the factual baseline track rate and evaluate the unedited and edited arms against the same counterfactual target. Report paired differences and episode-clustered uncertainty. The global ball-validity gate remains failed.

## 4. Short-horizon ball experiment

The proposed **prediction 3** tests whether k=2 motion-consistent frames improve position and velocity over k=1 at **+1, +4 and +8**. The original +32 prediction remains untested. Construct simulator-verified legal alternative trajectories. Match release time, context, future actions and noise across k. Include the paused-history and motion-consistent pixel controls.

For each horizon H, freeze eligibility using the unedited factual rollout alone. Require exactly one decoded ball within ±2 stored x and ±1 stored y of factual RAM on **every** move 1 through H. Record contact/occlusion and intended counterfactual observability separately. Apply that same mask to all arms. On the existing 96-clip baseline panel, the factual ball qualifies in 93, 88 and 85 clips at +1, +4 and +8. The edit cohort will have its own counts after legal-target checks.

Score all paired arms against the edited simulator trajectory. Report edited minus unedited target accuracy, k=2 minus k=1, ball velocity, and denominators including failed installations and premature model loss. Also report unconditional factual coverage and an all-started sensitivity table. When comparing horizon curves, repeat the comparison on the common +8-eligible cohort. Selection on factual success limits the claim to those trackable cases.

**Deliverable:** separately labeled short-horizon results and triptychs, including failures. Report each prediction as supported, partially supported, failed or untested according to the measured component. All proposed experiments use the existing Mac and checkpoint.
