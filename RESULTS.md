# Steering a Snake world model

**Draft results.** We studied one frozen action-conditioned diffusion model of 8×8 Snake. A single local activation intervention could redirect a respawn or a head. Food persisted until consumption. Head state was carried through two observed input channels: the frames and the stored actions. Reliable persistence of the one-edit head trajectory depended on their consistency in our clean safe cohort. Respawn was steerable with about 4% of a feature map; successful head edits required a much larger fraction of the local activation. These experiments do not establish an editing rule that generalizes to another model or game.

## Model and unedited baseline

A 683,299-parameter U-Net predicts one 64×64 RGB frame from four frames and four requested actions. The simulator supplied 200,008 frames in 4,357 episodes. We evaluated the final EMA checkpoint (update 146,041) on the Apple M2 using FP32, three Euler evaluations, fixed paired noise and **zero retries**. Training, validation and test used disjoint episodes. Clean windows contained no pickup in any of the four transitions. Context-only pickups and target pickups were tagged and scored separately.

| Unedited measure | Held-out result |
|---|---:|
| Correct next head on three safe action branches | 192/192; shuffled action 0/192 |
| Foreground IoU for head, body and food | 1.000 for each on 64 deterministic one-step windows |
| Exactly one legal food on respawn | 615/794 (77.46%); 153 missing and 26 duplicates |
| Exact simulator food cell on all one-step windows | 8,479/9,258 (91.59%) |
| Valid through 32 moves | 45/64 (70.31%); simulator 64/64 |

Food spawns uniformly on a free cell. On respawns the unedited model matched 15 simulator draws; an independent uniform sampler would be expected to match about 14. Exact-cell agreement and producing a legal singleton measure different things. Ten denoising steps raised legality to 83.12% but tripled median latency. Allowing two retries raised it to 99.12% in a separate play-only test. Neither change was used for the editing research.

## What the probes read

We fit shared, cell-wise linear readouts on 2,048 clean windows, calibrated on 512 validation windows and tested on 768 clean windows. At step 1, next-head accuracy rose from 18.4% at the input convolution to 100% at the 32×32 encoder block (22.0% with shuffled training labels). Persistent food was readable at the input, where copying the last frame also scored 100%.

On 623 target-pickup probe draws with one legal food, the final decoder at step 1 predicted the model’s eventual food cell in 98.7% of cases and the independent simulator draw in 2.2%. The final decoder abuts the output normalization and RGB convolution. Reading it is close to reading that denoising step’s image. Neither high probe accuracy nor agreement with an already visible partial sample proves causal control.

## Single-step interventions

At one layer and one sampler evaluation we added a train-derived activation difference to the requested destination tile and subtracted it at other decoded source tiles. The destination was chosen before sampling. The editor used an unedited sample to find the source; it did not discover an edit from a text instruction. Random-direction controls used the same locations and per-tile norm. The original editor gain was selected on validation episodes.

| Task | Unedited target hits | Internal edit | Paired control |
|---|---:|---:|---|
| Respawn food, first-step final decoder | 10/794 | 794/794 (+98.74 pp) | Equal-norm random 10/794; fresh noise 11/794 |
| Alternate legal head, first-step 32×32 encoder | 0/96 | 96/96 (+100 pp) | Equal-norm random 0/96; alternative action input 96/96 |
| Persistent food, first-step input convolution | 0/96 | 96/96 (+100 pp) | Repaint newest context frame 96/96 |

The respawn edit matched the complete requested board in 788/794 cases and introduced no new errors on previously correct protected masks. The input convolution alone achieved 784/794 target hits. The head editor kept the original command as input and was scored against a simulator copy actually stepped with the alternative command. It matched the complete alternative board on all 96 clean, 32 context-pickup and 32 factual target-pickup examples. All 96 clean static-food boards matched the pixel-repaint comparator after decoding.

Timing: on the tested directions, control was cheapest at step 1. Step 2 also afforded control in deeper blocks, generally at higher local norm. Step 3 did not reach the 90% target-hit criterion anywhere within the tested range (up to 400% local). The final RGB-proximal decoder and the earlier encoder should not be interpreted as equivalent evidence for an abstract state variable.

## Persistence and snap-back

We released the model after one to four consecutive edited moves and compared it with a simulator starting from the edited state. A separate fixed-release comparison spliced the newest k generated edited frames into the four-frame factual context, retaining identical future actions and noise. Food was scored until consumed or terminal; exact-board agreement also includes later stochastic respawns.

| One intervention, target still observable | +1 | +4 | +8 | +16 | +32 |
|---|---:|---:|---:|---:|---:|
| Respawn food, recorded actions | 64/64 | 64/64 | 59/59 | 54/54 | 39/39 |
| Next head, clean safe-action challenge | 22/32 | 24/32 | 24/32 | 23/32 | 21/32 |
| Static-food pixel edit, recorded actions | 33/33 | 33/33 | 29/29 | 23/23 | 21/21 |

The paired unedited branches matched none of the targets in those cells. At +32, whole-board agreement was 39/62 live respawn boards, 18/32 head boards, and 20/32 live static-food boards. No exact snap-back to the factual feature was observed while both references were distinguishable. This definition allows drift to a third or invalid state, and exposure ends on consumption, crossing or death.

In the fixed-time composition test, one newest target-bearing frame was sufficient for food (30/30 respawn and 15/15 static at +32, versus zero matches with k=0). For head, k=1 gave 26/32 and k=2–4 gave 30/32. In ordinary consecutive forcing on the same safe head cohort, the corresponding values were 21/32 and 30/32. These are different releases. We constructed a safe-action challenge because only 1/22 recorded-action clean head counterfactuals was still alive by +32. The newest frame dominated **food retention on these cohorts**; head persistence did not follow from that frame alone.

## What informs the next head direction?

We held the internally edited newest frame bit-for-bit fixed in every arm, with just one first-step 32×32 encoder intervention. The unedited model scored 0/32 at +32 against the alternative head trajectory. The original k=1 predecessor already has its head at the edited neck, so the last visual displacement already points along the edited heading (verified on every case). “Repaint the predecessor correctly” cannot add that missing displacement to the natural baseline. We therefore separated visual cues synthetically and included natural-frame controls. No hidden activation was edited during the 32 free moves.

For the shape-only arm the two oldest frames contain the same headless occupied silhouette and the penultimate board repeats the newest geometry, giving zero last head displacement. For the motion-marker arm, only two previous-frame head/body tile identities are swapped: the previous head is at the true neck; occupied cells and the entire newest tensor stay fixed. A wrong-marker sham swaps to a different body tile. The real-predecessor arm restores the complete true predecessor on the same neutral older frames. A separate paused-predecessor arm keeps the oldest two *natural* frames. Stored-action controls change only the previous edit-time command to the alternative label *after* generating the edited image. All future commands, initial noise and free-move noise remain paired.

| Clean safe episodes | +1 head | +32 head | Δ vs natural at +32 | +32 whole board |
|---|---:|---:|---:|---:|
| Shape only | 19/32 | 17/32 | -12.5 pp | 9/32 |
| Motion marker | 21/32 | 21/32 | +0.0 pp | 12/32 |
| Real predecessor | 22/32 | 21/32 | +0.0 pp | 16/32 |
| Wrong marker | 18/32 | 17/32 | -12.5 pp | 7/32 |
| Paused predecessor | 21/32 | 20/32 | -3.1 pp | 12/32 |
| Natural one-edit | 22/32 | 21/32 | +0.0 pp | 18/32 |
| Shape + action | 28/32 | 25/32 | +12.5 pp | 16/32 |
| Motion + action | 32/32 | 28/32 | +21.9 pp | 24/32 |
| Natural + action | 32/32 | 30/32 | +28.1 pp | 29/32 |

On the matched visual arms, correct motion improved +32 head hits from 17/32 to 21/32 (7 gained, 3 lost; two-sided exact paired p=0.344). The action-history-only change on natural frames improved 21/32 to 30/32 (9 gained, none lost; p=0.0039, exploratory and unadjusted for other comparisons). It matched the earlier two-internal-edit score with one internal edit. Visual motion contributes on these stimuli, but this does **not** demonstrate that the model requires motion over body shape. The one-edit head reached the two-edit reliability level only with a consistent stored action in the natural-frame comparison. This supports a two-channel account of head state. It is a claim about reliable head persistence on these cases, not a universal requirement for a successful visual edit; 21/32 conflicting histories still tracked, and static-food pixel edits behaved differently. The masked/stalled contexts are artificial and the alternative action label is privileged.

![Paired motion and action-history comparisons](docs/results/head-history.png)

**Where did the k=1 head go?** On the first free move the natural one-edit arm missed 10 of 32. Seven live outputs contained two decoded head cells, two were prematurely terminal, and only one live output had a unique third head. Of the seven duplicates, 7 contained the counterfactual target and 0 contained the factual head. In 7/7, the extra head was exactly one cell on the opposite side of the last model head: the output showed both forward and backward alternatives. This mirrored two-head pattern is the observed signature of a visual/action-history conflict. Seven of 32 natural one-edit rollouts showed it on the first free move. With the stored action corrected, no double head appeared anywhere through +32 (0/32). This association does not establish that channel conflict is the only possible cause. The unique third-head case was window 114060: the expected cell was (4,6), the factual cell (7,5), and the model went down to (6,6) rather than up. Coordinates are zero-based (row, column). By +32, all 11 wrong trajectories were absorbed at a premature model terminal even though both simulator branches were alive. A retained head on a terminal image is not a live trajectory.

![Decoded failure types on the first free move](docs/results/head-drift.png)

With the two *natural* oldest frames held fixed, a paused penultimate frame gave 20/32 versus 21/32 with the real predecessor. With the alternative command in the stored history, the synthetic shape-only and motion-marker arms scored 25/32 and 28/32, respectively. Thus the benefit of the visual cue depends on the accompanying context.

### Tagged motion windows

| Starting window | Shape only | Paired motion marker | Natural one-edit | Natural + corrected stored action |
|---|---:|---:|---:|---:|
| Clean | 17/32 | 21/32 | 21/32 | 30/32 |
| Context pickup only | 4/8 | 5/8 | 6/8 | 8/8 |
| Predicted move is a pickup | 3/8 | 4/8 | 4/8 | 8/8 |

## How small can the activation edit be?

The frozen templates and sites are unchanged. We normalize their joint L2/Frobenius perturbation **per example** to the unedited activation norm on the touched source/destination tiles. Thus 100% means equal local norm, not 100% of the whole feature map. This is a new, case-normalized dose experiment; the earlier gain sweep used a single scalar for a site. The target cases and first-draw noise match the old map cohorts (128 respawns, 96 clean alternately steered heads; unedited hits 0 in both).

We swept 2.5%, 5%, 10%, 20%, 35%, 50%, 75%, 100%, 150%, 200%, 300% and 400% local. The interval below the first coarse passing dose was subdivided into four; the first tested passing subdivision is reported. A dose could stop early only after enough observed failures to make 90% impossible even if every remaining case passed. Every reported crossing scored the *entire* cohort (at least 116/128 or 87/96 hits). The smallest held-out crossing is descriptive; validation was independently swept on 32 cases per task. See the CSV for the held-out accuracy at that validation-selected dose, equal-norm random hits, collateral changes and tagged transfer. This is neither a global minimum over intervention directions nor a guaranteed continuous threshold.

![Minimum tested local norm for 90 percent target hits](docs/results/edit-strength.png)

| Level | Respawn step 1: local / whole | Hits | Head step 1: local / whole | Hits |
|---|---:|---:|---:|---:|
| Input conv · 64² | 27.5% / 5.06% | 120/128 | — | 0/96 at cap |
| Encoder · 64² | 20% / 3.71% | 122/128 | — | 0/96 at cap |
| Downsample · 32² | 35% / 6.67% | 116/128 | — | 0/96 at cap |
| Encoder · 32² | 62.5% / 9.92% | 121/128 | 87.5% / 23.25% | 90/96 |
| Downsample · 16² | 93.75% / 15.30% | 118/128 | 81.25% / 26.17% | 91/96 |
| Middle · 16² | 75% / 13.90% | 119/128 | 81.25% / 30.20% | 96/96 |
| Decoder · 32² | 68.75% / 13.16% | 116/128 | 87.5% / 16.30% | 91/96 |
| Decoder · 64² | 62.5% / 11.17% | 118/128 | 75% / 13.48% | 91/96 |

Target hits alone can hide damage. At the first-step final decoder threshold, the head was correct in 91/96 but the complete board matched in only 4/96. The 32×32 encoder threshold produced 90/96 head hits and 90/96 complete boards. A lower target-only norm need not be the better editor.

**Respawn**: the smallest tested local crossing anywhere was 20% at b0, step 1 (median 3.71% of the whole map; 122/128 targeted hits versus 1 with matched random direction).

**Head**: the smallest tested local crossing anywhere was 75% at u0, step 1 (median 13.48% of the whole map; 91/96 targeted hits versus 0 with matched random direction).

Of 24 task/site/step combinations that crossed 90% on validation, 17 also crossed at that same dose on the held-out cohort. For example, validation selected 15% local at the first-step 64×64 encoder for food; that dose gave 108/128 (84.4%) on test. The empirical test crossing at 20% is a measured threshold on these cases, not a prospectively validated guarantee.

At step 3, neither target crossed 90% at any site through the 400% local cap.
Respawn is nudgeable: its best held-out crossing cost about 4% of the whole map (20% locally). Head steering with these directions needed near-overwrite local magnitudes (75% for the lowest target-only crossing, 87.5% for the more selective 32×32 encoder). These are norms of activation changes, not a claim that the original representation was erased. The local ratio is the useful scale for a nudge/overwrite comparison. A small percentage of the full tensor can still equal or exceed the activation energy in the edited tiles. A high norm by itself does not prove that all local information has been overwritten.

## Scope and limitations

One model, one training seed, one game, an 8×8 board, and a single paired noise draw per case. Episode splits are disjoint, but windows within an episode can overlap. The 32 clean safe head starts are distinct episodes under deliberately collision-free action tapes; the history-only and target-pickup groups each have just eight. No exact snap-back in a censored 32-move sample is not evidence for indefinite persistence. Some deep edits are comparable in magnitude to, or larger than, their native local activations. Template effectiveness does not identify a unique semantic variable. Input actions and motion cues can agree or conflict. Simulator labels, legal target selection and a preliminary unedited draw are available to the research editor. We did not replicate on a second checkpoint, architecture or game.

## Evidence and reproducibility

- [Motion by arm, horizon and event tag](docs/results/head-history.csv) · [Coordinates for k=1 failures](docs/results/head-drift.csv) · [Dose thresholds and controls at all 48 task/site/time combinations](docs/results/edit-strength.csv).
- [History experiment](scripts/test_head_history.py) · [Strength sweep](scripts/sweep_edit_strength.py) · [Report generator](scripts/report_focused.py). Research commands require three denoising steps and zero retries.
- Local artifacts (generated, gitignored): [baseline](runs/baselines/unedited-146041-96cea7d2/REPORT.md), [probes](runs/probes/final-146041/REPORT.md), [single-step edits](runs/edits/single-146041/REPORT.md), [persistence](runs/persistence/146041/REPORT.md), [new measurements](runs/focused/146041/).

Checkpoint SHA-256: `96cea7d2235ed885b3284acd0aa081e0177310caf14993ed77ec06c075023a2b`. No checkpoint or baseline artifact was modified.

[Measured dose grid, including certified upper bounds for early-rejected doses](docs/results/dose-sweep.csv).


## Preregistration: current-action-only replication

**Status: specified before training.** The intervention removes explicit access to the three previous commands. Four visual frames and the current requested action remain available. Two channels for head state is the working explanation: the model can recover recent state from images and can also use the command sequence. Ablating that sequence cannot remove motion information present in the images.

**Primary prediction.** After one internal head edit at the first-step 32×32 encoder (b1), the current-action-only model will place a unique live head at the counterfactual simulator cell after 32 free moves in **at least 30 of the same 32 clean safe episodes**, with **0/32 clips exhibiting multiple decoded heads at installation or on any of those 32 free moves**. These are joint criteria. Report the first-free-move exact mirrored pair separately (previous-head reflection, 7/32 originally). The original natural k=1 comparator was 21/32 at +32, the action-corrected k=1 and the consecutive k=2 comparators were both 30/32. Premature termination and missing or ambiguous heads are misses at the endpoint. Keep all 32 starts even if the edit initially fails. Show installation rate separately; if baseline quality collapses, report it and qualify the mechanistic interpretation. Do not change the threshold, seeds, cohort, or checkpoint after seeing results.

**Failure interpretation.** If k=1 clean head accuracy stays near 21/32 (19–23/32), is worse, or any multiple-head clip remains, dropping historical commands did not remove the failure. We will revise the two-channel explanation: explicit action-history conflict alone is insufficient, and visual ambiguity or other learned dynamics remain candidates. Record whether remaining duplicates have the original mirror geometry. An improvement to 24–29/32 with no duplicates is partial support and still misses the joint prediction. Baseline degradation or broken controls limits attribution; it does not erase a failed endpoint.

**Control predictions.** We expect food placement and retention to be relatively insensitive to explicit action history. Before training, we define “a few” as an absolute difference of **at most 5 percentage points** from each original result. Compare the first-step final-decoder respawn steering hit rate on the locked 794 targets (794/794, 100%); the smallest tested touched-tile norm anywhere on the same dose grid reaching 90% held-out respawn hits (20% local, originally b0/step 1; expected 15–25% local); and static-food persistence at +32 after one newest-frame repaint on the clean matched cohort (21/21 live, uneaten target foods; 100%). For strength the unit is percentage points of local activation norm, not percentage change in hit rate. Report the original b0/step-1 threshold and the whole site profile as diagnostics too. Report denominators and paired changes from each model’s own unedited control. A larger change in either direction, or failure to reach the steering threshold anywhere, flags an unexpected variant difference. These are descriptive specificity checks, not formal equivalence tests, and are separate from the head endpoint.

**Training and checkpoint selection.** Train once from scratch with seed 31415 on the original manifest and episode split, one H100 SXM 80 GB, and the original main-run settings. Stop at 75 training minutes or 146,041 updates, whichever comes first. Use the final EMA checkpoint; log actual updates, examples and wall time. Match tensor shapes and initialization by passing zero features in the three old action slots. No pilot, data recollection, test-based checkpoint selection, or additional replica.

**Paired evaluation.** Run locally with three Euler evaluations, zero retries, unchanged first-draw noise and identical simulator states, actions and legal targets. Refit editing directions on the variant's own training activations and select gains on the original validation cases. Keep b1/step 1 for head and u0/step 1 for respawn. Primary head arm uses the original factual command, one edit and no subsequent corrections. Score whole boards and terminal errors, k=2–4, and the two eight-episode pickup strata separately. Changing a discarded past command at fixed frames, current action and noise must yield an identical prediction by construction; that architectural check is distinct from the rollout prediction.

**Secondary endpoints.** Repeat raw baseline quality (192 safe steering branches, class IoU, 64 rollouts, terminal errors, all 9,258 food windows and the 794 respawns); respawn steering on all 794 chosen legal targets with unedited, matched random-direction and fresh-noise controls; newest-frame-only static-food pixel persistence on the original safe recorded cohorts (33 clean, 10 history-only) through +1/4/8/16/32; and the original local-norm dose grid, validation transfer and collateral scores at all 48 task/site/step combinations. Report each edit against its own unedited paired control and against the corresponding original-model result. Use clean default windows and separate pickup tags. Keep no-crossing entries and all prespecified failures. Secondary endpoints are descriptive.

This prediction concerns one additional training run on Snake. Meeting it would support a causal role for explicit action history in the observed conflict signature. It would not show that all games or all model families rely on the same state channels. [Setup, costs and commands](docs/CURRENT_ACTION_RUNBOOK.md)

[Completed replication: current-action-only results and preregistered decision](docs/CURRENT_ACTION_OUTCOME.md).
