# Design

This document explains what Red Queen is for, why it is built the way it is, and how it will be judged. For how the code is organised, see [IMPLEMENTATION.md](IMPLEMENTATION.md). For what has been run so far, see [RESULTS.md](RESULTS.md).

## Contents

1. [Summary](#summary)
2. [Principles](#principles)
3. [System design](#system-design)
4. [Anti-gaming design](#anti-gaming-design)
5. [Models, simulator and data](#models-simulator-and-data)
6. [Experiments and metrics](#experiments-and-metrics)
7. [Compute plan](#compute-plan)
8. [Phase plan](#phase-plan)
9. [Risks and fallbacks](#risks-and-fallbacks)
10. [After v1](#after-v1)
11. [Related work](#related-work)

## Summary

Red Queen is an evaluation loop for a vision-language-action (VLA) policy. The evaluator gets better at finding failures, the policy gets better at avoiding them, and a sealed exam decides whether either has really improved.

**Thesis.** A benchmark score is a measurement, and once the system being tested can influence it, it stops being a reliable one. LIBERO shows this today. Leading VLAs report 97 to 98% on its standard suites, yet the LIBERO-PRO benchmark reports the same models falling to near 0% when objects move or the instruction is reworded. This project builds an evaluation loop in which raising the score requires raising the capability.

**One iteration of the loop.**

1. Probe. An adversary searches a space of scene perturbations (layout, camera, lighting, robot start pose, instruction wording, sensor noise) for scenarios where the current policy fails. A validity gate rejects scenarios that cannot be solved.
2. Sense. A runtime monitor reads the policy's own outputs and predicts failure before the episode ends. The simulator's privileged success check is the ground truth.
3. Diagnose. Failures are grouped by perturbation cell and by the phase where they happened (reach, grasp, transport, place).
4. Learn. The policy is fine-tuned on data from the failing cells, mixed with replay of the original demonstrations.
5. Certify. The new policy takes the sealed exam: scenarios whose identities and perturbation families were fixed and hashed before the first round and are never shown to the adversary or the trainer.

**Results the project is built to produce.**

- Sealed-exam success per round, compared with an equal-budget baseline trained on randomly chosen perturbed data. The claim under test is that adversary-chosen data beats random data of the same size.
- Valid failures found per 100 rollouts by the adversary, compared with uniform random sampling on the same policy.
- Failure-monitor AUROC and lead time, reported next to a baseline that only knows the elapsed time.
- A gaming audit: three deliberately planted cheats, and whether the harness caught each one.

**Scope for v1.** SmolVLA on LIBERO with LIBERO-plus perturbations, two loop rounds, simulation only, one 24 GB GPU per job.

## Principles

The design comes from treating evaluation as a feedback control problem, and reward hacking as a problem of sensor integrity.

| Control concept | In this project | What it means for the design |
| --- | --- | --- |
| Plant | Policy plus simulator | The thing being changed. It must have no way to write to the sensor. |
| Reference | Task goal predicates | Success is defined on privileged simulator state, never on anything the policy outputs. |
| Sensor | Oracle success check, plus the runtime monitor | Two sensors with different jobs. The oracle is ground truth. The monitor is a cheap online estimate and is itself scored against the oracle. |
| Disturbance | Perturbations chosen by the adversary | A system cannot be characterised from inputs that never excite its weak modes. The adversary supplies the variety a fixed benchmark lacks. |
| Controller | Data selection plus fine-tuning | The update rule. Its gain is the share of new failure data in each round. |
| Stability | No forgetting, no oscillation | High gain overfits to the latest failures and regresses elsewhere. Replay of the original demonstrations damps this, and the unperturbed suite is re-run every round. |
| Observability | Coverage of the perturbation space | A failure mode outside the space the adversary can search is invisible to the loop. The write-up has to name what is not covered. |

Three further rules come from reinforcement learning:

- **The monitor is never a reward.** If the policy were trained to lower its own failure score, it would learn to look confident rather than to succeed. The monitor only decides where data is gathered. Training targets come from oracle-verified successes.
- **The adversary designs environments, so it needs limits.** An adversary rewarded for any failure drifts toward impossible tasks. It is scored on valid failures only, for the same reason PAIRED scores regret instead of raw failure.
- **Any set you select on becomes a training set.** Checkpoints are chosen on a separate validation split, the sealed exam is queried once per round, and every query is logged.

Goodhart's law, stated as an engineering rule: every number in the repo is paired with the cheapest way to inflate it and a check that would expose the inflation. The [anti-gaming table](#anti-gaming-design) lists them.

## System design

Read the loop clockwise from the adversary. The only path into the sealed exam is a finished policy, and no path leads back out.

```mermaid
flowchart LR
    S[Scenario space] --> A[Adversary]
    A --> G{Validity gate}
    G -- valid --> R[Rollout harness]
    G -- rejected, logged --> S
    R --> O[Oracle]
    R --> M[Runtime monitor]
    O --> F[Failure map]
    M --> F
    F --> L[Learner]
    L --> A
    L -. finished policy .-> X[(Sealed exam)]
```

| Component | v1 implementation | Output |
| --- | --- | --- |
| Scenario space | LIBERO-plus perturbation families with five difficulty levels. A scenario is one registered LIBERO-plus variant, identified by (suite, task id). A cell is (suite, family, level). | One record per scenario with a stable key |
| Adversary | Thompson-sampling bandit over cells, rewarded by valid-failure rate. Baseline: uniform random over the same cells. A later version could use quality-diversity search with a learned failure-probability model. | The next batch of scenarios to run |
| Validity gate | A scenario counts only if it is not already solved after reset, the physics stay finite and in range, and the simulator does not crash. Planned additions: target object reachable and visible in the camera at the first step. Language rewrites must keep the goal predicate unchanged. | A valid flag and a reason per scenario |
| Rollout harness | LeRobot's `lerobot-eval`, patched in-process to log per step: K sampled action chunks, pooled VLM features, privileged simulator state, and the raw goal predicate. | One episode file per rollout |
| Oracle | LIBERO goal predicates on simulator state, plus a stricter "stable success": the predicate must hold for 10 consecutive steps. Flags physics anomalies. | `success`, `stable_success`, validity |
| Runtime monitor | Per-step scores from the policy's own outputs. (a) Chunk disagreement: variance across K action chunks sampled from different flow-matching noise. (b) Temporal inconsistency: distance between the overlapping parts of consecutive chunks. (c) A signal from pooled VLM features (a drift score now, a small trained probe later). The alarm threshold is set by conformal calibration at a fixed false-alarm rate. | Failure score per step, alarm time |
| Failure map | Failure rate per cell with Wilson intervals. Failure phase from privileged state: never reached, grasp missed, dropped in transport, misplaced, idle until timeout. | Failure map and taxonomy figure |
| Learner | SmolVLA fine-tuned from the current checkpoint. Data: perturbed demonstrations from the selected cells plus the policy's own oracle-verified successes there, mixed 50/50 with original LIBERO demonstrations. Control arm: same size, cells chosen at random. | Next checkpoint and its control twin |
| Sealed exam | Three tiers fixed before round 0. A: held-out variants from cells the loop sees. B: difficulty levels the loop never sees. C: two perturbation families the loop never touches. Plus the unperturbed suite as a forgetting check. | One results row per round, with the query count |

## Anti-gaming design

Each row is a way the loop's numbers could rise without the capability rising, together with the check that exposes it. This table is the core of the project.

| Leak | How it inflates the number | Check |
| --- | --- | --- |
| Fixed-horizon leak | Failed LIBERO episodes run to the time limit, so "t is large" predicts failure. | A timestep-only baseline is reported beside every detector. Scores use only the steps seen so far. AUROC is also reported at matched elapsed time, where the clock carries no information. |
| Monitor as objective | Training the policy to lower its failure score teaches it to look confident. | The monitor never enters a loss; it only ranks cells. Monitor calibration on the next round's policy is measured, not assumed. |
| Stale sensor | A monitor tuned on round k quietly degrades on policy k+1. | Recalibrate every round, and report the old monitor on the new policy as its own row. |
| Impossible scenarios | An adversary paid for failures learns to hide the object or put it out of reach. | Validity gate. The adversary is rewarded for valid failures only. Rejected scenarios are logged with the reason and counted in the write-up. |
| Training on the test | Fine-tuning on the adversary's finds and then scoring on the same cells. | Three sealed tiers, disjoint by variant, by level and by family. The exam manifest's hash was committed to git before round 0. |
| Adaptive overfitting | Picking checkpoints or settings by looking at the exam. | Selection uses a separate validation split. The exam is queried once per round, and the query count is a column in the results table. |
| Momentary success | LIBERO ends an episode on the first step the goal is true, so a knock or a throw can count. | Stable success (10 consecutive steps) is reported beside standard success. The gap between them is itself a finding. |
| Simulator exploits | Penetration, non-finite states or solver blow-ups that happen to satisfy a predicate. | Physics anomaly flags. Anomalous episodes are excluded and counted. |
| Forgetting | Gains on perturbed tiers paid for with losses on the original tasks. | The unperturbed suite is re-run every round. Any drop outside the confidence interval goes in the headline table. |
| Noise read as progress | A 3-point gain on 100 episodes is inside the interval. | Wilson intervals on every rate. Policies are compared on identical scenarios with a paired test (McNemar). Three evaluation seeds. |
| Config drift | Chunk size, action steps, image orientation and control mode each move SmolVLA's LIBERO score by many points. | One pinned evaluation config, recorded in every results row, and a table comparing reproduced numbers with published ones. |
| Instruction artefacts | LIBERO-plus leaves file-name suffixes in most instructions, which can sink the policy for reasons unrelated to the perturbation. | Instructions are cleaned by default, and every episode row records whether cleaning was on. (Found during calibration; see [RESULTS.md](RESULTS.md).) |

### The gaming audit

To show the checks work, the project breaks them on purpose. Three planted cheats, each run once:

1. A detector that sees only the timestep. It should look good on the naive metric and fall to chance on the time-matched one.
2. An adversary with the validity gate switched off. Its raw failure rate should jump while its valid-failure rate does not.
3. A policy selected by peeking at exam tier A. Its tier A score should rise while tiers B and C do not.

All three go in one table: naive metric, controlled metric, caught or not. If a cheat is not caught, the table says so.

## Models, simulator and data

Everything below is public and runs headless. No data collection or teleoperation is needed.

| Asset | What it is | Role |
| --- | --- | --- |
| SmolVLA, `HuggingFaceVLA/smolvla_libero` | A small VLA with a flow-matching action expert. This checkpoint holds 605M parameters and is not the paper's main model (450M), which is the one reported at 87.3% averaged over four LIBERO suites and 71% on LIBERO-10. No official score for this checkpoint was found; one user reports 72.5% and 43% (PLAN T6). | The policy. Small enough to fine-tune on 24 GB, and it fails often enough on LIBERO-10 to give the monitor positives in round 0. |
| LeRobot | Training and evaluation framework (`lerobot-eval`, `lerobot-train`). | Harness base. Wrapped, not forked. |
| LIBERO | MuJoCo manipulation benchmark with four standard suites of 10 tasks. The `lerobot/libero` dataset has 1,693 episodes. | Base tasks, replay data and the forgetting check. |
| LIBERO-plus | Drop-in LIBERO replacement with 10,030 perturbed tasks across 7 families (layout, camera, robot start state, language, light, background, sensor noise) and difficulty labels. | The scenario space for the adversary and the sealed exam. |
| `lerobot/libero_plus` | LeRobot's copy of the LIBERO-plus perturbed training trajectories. | Source of corrective demonstrations. The adversary decides which cells to draw from. |
| LIBERO-PRO | A second perturbation benchmark from a different group. | Later: an external exam the project did not design. |

**Family split.** In the loop: object layout, robot start state, language, lighting. Sealed for tier C: camera viewpoint and background texture. Sensor noise is held as a spare. This split is fixed and recorded in the exam manifest.

**Suite.** LIBERO-10 (long-horizon tasks) is the main suite because it leaves room to improve. LIBERO-Goal may be added if compute allows, since LIBERO-PRO found language sensitivity clearest there.

**Why training on perturbed data is fair.** The learner trains on public perturbed demonstrations, and LIBERO-plus has already shown that more perturbed data helps. The question here is narrower: does the loop's choice of which data to use beat a random choice of the same size? That is a data-selection claim.

## Experiments and metrics

Five experiments, each ending in one table or plot. E0 to E2 need no training. E3 and E4 need fine-tuning.

| ID | Question | Protocol | Reported as | Baselines |
| --- | --- | --- | --- | --- |
| E0 | Does the checkpoint reproduce? | SmolVLA on the four standard suites, replanning after every action, 10 start states per task; beside it our own protocol on 30 start states per task (D-13). | Success per suite with Wilson intervals beside published numbers, plus a list of settings that moved the score. | Published SmolVLA figures |
| E1 | Does the policy know it is about to fail? | Round-0 rollouts on LIBERO-10 under in-loop perturbations. Probes are split by task, not by episode, so they are tested on unseen tasks. | AUROC and AUPRC per score, median lead time at a 10% false-alarm rate, and the same metrics at matched elapsed time. | Timestep only, random, action-norm heuristic |
| E2 | Does the adversary find failures faster than chance? | Same rollout budget for the bandit and uniform sampling, same policy. | Valid failures per 100 rollouts, number of distinct failing cells, lift over uniform with a bootstrap interval. | Uniform random over cells |
| E3 | Does the loop improve the policy, and is the gain real? | Two rounds. Each round trains a loop-selected policy and an equal-size random-selected twin. Both take the sealed exam on identical scenarios. | Success and stable success on tiers A, B, C and the original suite, per round and per arm, with a paired test between arms. | Round-0 policy, random-selection twin |
| E4 | Can the harness be gamed? | The three planted cheats above. | Naive metric, controlled metric, caught or not. | The honest run |

Two metrics need careful definitions:

- **Lead time** is the number of steps between the first alarm and the step at which privileged state shows the failure can no longer be recovered (for example, the object dropped outside the workspace). It is never measured against episode end, which is always the time limit and would flatter every detector.
- **Adversary lift** is the adversary's valid-failure rate divided by uniform sampling's, on the same policy. As the policy improves, raw failures per rollout fall, which would make the evaluator look worse every round. The ratio is the fair way to say the evaluator keeps surfacing failures.

**What a null result looks like.** Tier C may not move, because training on four perturbation families may not transfer to two unseen ones. LIBERO-plus reports negative compositional effects, so this is plausible. "Gains hold within a family and do not transfer across families", with intervals, is still a real finding.

## Compute plan

v1 is sized for one 24 GB GPU and a 12-hour job limit. The planning estimates below are replaced by measurements as runs finish; [RESULTS.md](RESULTS.md) has the measured numbers.

| Job | Estimate | Notes |
| --- | --- | --- |
| One LIBERO-10 rollout | 30 to 60 s | Limited by MuJoCo rendering on the CPU as much as by the GPU. |
| Chunk-disagreement score, K samples | Roughly doubles policy time per step | The K chunks come from one batched forward pass. |
| SmolVLA fine-tune, 5,000 steps, batch 64 | 3 to 6 hours | Checkpoint every 500 steps so a killed job can resume. bf16. |
| Sealed exam, one policy | About 900 episodes, one job | 300 scenarios per tier. |
| Probe training | Minutes | Logistic regression or a two-layer MLP on pooled features. |

In total v1 needs roughly 10 to 14 GPU jobs of up to 12 hours: about 3 for round-0 rollouts and adversary search, 4 for fine-tuning (two arms, two rounds), 4 to 6 for exams, and 1 to 2 spare. Storage is about 50 GB. Episode logs keep pooled feature vectors instead of full activations, and video is kept only for failures and a small sample of successes.

**How the work is split between machines.** MuJoCo is a Python library, so the simulator runs inside the same job as the policy and results come back as files. Code, unit tests and analysis run on a laptop. The cluster login node has internet and is used once to build the environment and download everything. Compute nodes have no internet, so every job runs with Hugging Face in offline mode against the pre-downloaded cache. Rendering uses NVIDIA EGL, with CPU rendering (OSMesa) as the fallback.

## Phase plan

The plan has two stages, each ending in something that stands on its own.

**Stage 1: the evaluator (no training).**

| Step | Work | Done when | State |
| --- | --- | --- | --- |
| 1 | Cluster environment, offline downloads, first `lerobot-eval` episode with GPU rendering. | One episode completes offline with a success label, and seconds per episode are measured. | Done |
| 2 | Wrap evaluation to log action chunks, pooled VLM features and privileged state per step. Pin the evaluation config. | One episode file loads cleanly and passes the log checks. | Done |
| 3 | Scenarios and cells from LIBERO-plus metadata. Validity gate. Sealed-exam manifest for tiers A, B, C, with its hash committed. | The manifest hash is in git and the gate rejects a broken scenario. | Done |
| 4 | Monitor scores (a) and (b), the timestep-only baseline, and the irrecoverable-failure rule for lead time. | Every logged episode has a failure score per step. | Done; lead time on E1 too few to judge (2 of 537 failures; RESULTS 2026-12-27) |
| 5 | Feature probe with a task-level split, conformal threshold, E1 table and score-over-time plot. | The E1 table exists with the time-matched column filled. | E1 done for the three untrained scores (RESULTS 2026-12-26); trained probe and score-over-time plot next |
| 6 | Failure map and phase taxonomy. Adversary lift for E2. | E2 plot and taxonomy figure exist. | E2 done (RESULTS 2026-12-24); taxonomy next |
| 7 | First release: README with E0, E1, E2, the anti-gaming table, limitations and failure videos. | Someone else could reproduce E0 from the README. | Next |

**Stage 2: closing the loop.**

| Step | Work | Done when |
| --- | --- | --- |
| 8 | Build two training sets: loop-selected cells and a random-cell twin of equal size, each mixed 50/50 with original demonstrations. Dry-run 200 fine-tune steps. | Both dataset manifests are committed and the loss falls in the dry run. |
| 9 | Evaluate checkpoints on the validation split only, choosing by a rule written down beforehand. | Round-1 checkpoint chosen without touching the exam. |
| 10 | Run the old monitor on the new policy, then recalibrate. Start the round-1 adversary search. | The "stale sensor" row is filled. |
| 11 | Analyse E3 round 1 with paired tests. Build round-2 training sets from the round-1 failure map. | First loop-versus-random number with an interval. |
| 12 | Run the three planted cheats for E4. | E4 table filled, including any cheat that was not caught. |
| 13 | Final plots and write-up: what was expected, what happened, what broke, what did not reproduce, what the loop cannot see. | Every number traces to a results row and a config. |
| 14 | Release 1.0 with checkpoints and a small rollout dataset. | Reproducible from the repo. |

**Cut order if time runs short:** round 2, then LIBERO-Goal, then the feature probe (keeping the two training-free scores), then tier B. The sealed exam, the timestep baseline, the random-selection twin and the limitations section are never cut, because without them this is no longer an evaluation project.

## Risks and fallbacks

| Risk | Signal | Fallback |
| --- | --- | --- |
| Headless rendering fails on the cluster | No frames from the smoke test | CPU rendering with OSMesa, and a smaller rollout budget. (Did not happen: the smoke test passes on the cluster.) |
| SmolVLA does not reproduce on LIBERO | E0 more than 10 points under published | Check the known causes: chunk size and action-step mismatch, image orientation, control mode. A careful non-reproduction is still a valid E0. |
| LIBERO-plus and LeRobot dependencies conflict | Import or asset errors at setup | Follow LeRobot's LIBERO-plus path and pin versions. (Happened with robosuite; resolved in `setup_login.sh`.) |
| Rollouts too slow | Over 90 s per episode | Cut to LIBERO-10 only, 5 tasks, 3 in-loop families. Halve the exam to 150 per tier and say so. |
| The round-0 policy fails almost everywhere under perturbation | Under 10% success in most cells | Restrict the adversary to difficulty levels 1 to 3 so there is a gradient to climb. (Partly happened; traced to instruction suffixes. See [RESULTS.md](RESULTS.md).) |
| Fine-tuning gives no gain over the random twin | Paired test not significant | Report it, then test one stronger selection signal (monitor-weighted sampling) as a labelled follow-up rather than a silent retry. |
| Fine-tuning causes forgetting | Original suite drops outside its interval | Raise the replay share from 50% to 75%, lower the learning rate, and report both runs. |
| Stage 2 runs out of time | No trained checkpoint by step 10 | Ship round 1 only. One honest iteration with the audit beats two rushed ones. |

## After v1

In rough order of value:

1. **World-model evaluator.** Train or adapt a small action-conditioned video model on the logged rollouts and test whether success rates predicted inside it track the simulator (correlation and rank violations, as in WorldEval and dWorldEval).
2. **A larger policy.** Repeat round 0 and one loop round with pi0 or pi0.5 under LoRA, to show the harness does not depend on the model.
3. **Learning from the policy's own experience.** Replace filtered imitation with advantage-conditioned fine-tuning in the style of RECAP, using a small value function trained on the rollout log.
4. **External exam.** Score every round's policy on LIBERO-PRO, a benchmark this project did not design.
5. **Stronger adversary.** Quality-diversity search over continuous perturbation parameters, in the style of Q-DIG, including combined perturbations.
6. **Second simulator.** One task family in ManiSkill or SimplerEnv, to test whether the monitor transfers across simulators.

## Related work

Each component borrows from current work. What this project adds is the closed loop and its gaming controls.

| Area | Work | What this project takes from it |
| --- | --- | --- |
| Failure detection | SAFE (NeurIPS 2025) | A probe on VLA internal features, tested on unseen tasks, with conformal thresholds. Notes that multi-sample uncertainty is costly at runtime. |
| Failure detection | FAIL-Detect (RSS 2025) | Detection without failure data, and conformal prediction for a false-alarm guarantee. |
| Failure detection | VLA-FAIL (2026) | Lightweight detection for fine-tuned VLAs without failure data or an external model. The closest baseline for a later comparison. |
| Benchmarks that resist memorisation | LIBERO-PRO | Evidence that 90%+ LIBERO scores collapse under position and wording changes. The motivation for this project. |
| Benchmarks that resist memorisation | LIBERO-plus | The perturbation space, difficulty levels and perturbed training data. |
| Benchmarks that resist memorisation | "Is LIBERO saturated?" | Headroom and confidence intervals on standard LIBERO. |
| Adversarial evaluation | Embodied Red Teaming | Automated search for instructions that break language-conditioned policies. |
| Adversarial evaluation | Q-DIG (2026) | Quality-diversity search for diverse adversarial instructions. Template for a stronger adversary. |
| Adversarial evaluation | Predictive Red Teaming, RoboART | Predicting which changes will break a policy before running them. |
| Environment design | PAIRED (Dennis et al., 2020) | Scoring an adversary by regret so it does not drift toward impossible tasks. |
| Learning from experience | pi\*0.6 and RECAP | Iterated rollouts, value estimates and advantage-conditioned fine-tuning. Template for a later learner. |
| Learning from experience | Probe, Learn, Distill | Probing failure regions and distilling recovery data back into a VLA. |
| World-model evaluation | dWorldEval, with WorldEval, WorldGym and Ctrl-World | Using a learned world model as the evaluator, checked by correlation with real success rates. |
| Practical | LeRobot LIBERO docs and issues, SmolVLA evaluation notes | Evaluation commands, known reproduction pitfalls, and how much evaluation settings move SmolVLA's score. |

Figures quoted from these works should be checked against the papers before they are cited elsewhere.
