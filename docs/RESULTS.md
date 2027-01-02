# Results log

A dated record of every run that produced a number, newest first. Each entry says what was run, what came out, and what changed because of it. Small runs are marked as such; 20 episodes give wide intervals.

## 2026-12-29: Code change: the start scenes can be checked (no run yet)

`scripts/hpc/map_starts.py` (T10/10.1) records what each logged scenario starts from, and `scripts/analyze_starts.py` (T10/10.2) applies D-14's rules to it: which scenarios have an object that dropped in the first second, which pose the arm started in, D-11's headline with and without the affected scenarios (description only), and for an E2 arm the affected scenarios and their failures. The rules are in `redqueen/oracle.py`.

These are new quantities, so neither `!!` label applies: no earlier number changes meaning, the E1 verdict (D-11) and E2's lift are untouched, and no log field changes. **Nothing has been measured:** both scripts have only run on hand-made logs and fakes. The runs are CLUSTER CHECK T10/10.3.

## 2026-12-28: E0, the unperturbed tasks: 66.0%, below the paper and in line with a user report for this checkpoint, not settled

**Run.** CLUSTER CHECK T6/6.4, `scripts/hpc/e0.sbatch` at `1c4c85f` (branch `rq-t6-e0`, not merged into `main` when this was written), job 57365482, 8 array tasks on NVIDIA B200, 12.0 GPU-hours. Logs `$RQ_OUT/e0/e0`, report `$RQ_OUT/e0/analyze_e0.txt`. LeRobot `e581c1d`, LIBERO-plus `4976dc3`, MuJoCo 3.8.1 (read 2026-12-27), no tracked file changed. Checkpoint `HuggingFaceVLA/smolvla_libero`, sha256 `71d9563c...`.

**Protocol.** The 40 original LIBERO tasks inside LIBERO-plus, clean instructions, hooks on, K=4, seed 1000, stable success held for 10 steps. Arm P replans after every action, start states 0 to 9 of each task. Arm R replans every 10 actions, our usual setting, start states 0 to 29.

**Checks.** All 8 jobs and all 8 `check_logs.py` runs passed. 400 and 1200 episodes, none missing, invalid or crashed. First-frame successes counted again from the `.npz` files equal the report's in all 8 logs.

**One trial rule was replaced after its output was seen.** The trial before this run (job 57276604 at `099e7e7`, 160 episodes, `$RQ_OUT/e0/e0_n2`) had to show that each episode began from the stored start state it recorded. As written, that rule failed: 21 of 160 episodes were nearest to another stored state. It compared all joint positions, arm and gripper included, after the first action. A second check on the same logs left out the arm and gripper; how to read it was fixed before its output was seen, and it found the recorded state nearest in 160 of 160. On that basis the trial was passed and this run started. The verdict lines did not change, and the trial's success rates were not read.

**Verdict by the rules fixed before the run (PLAN T6, D-13): rule 3, not settled.** The judged number is arm P's first-frame success averaged over the four suites: **66.00%, 95% interval 58.50 to 73.25** (whole tasks resampled within each suite). It is at least 62.5% and under 77.3%: below the paper, in line with what another user got from this checkpoint. The interval crosses 62.5%, the line under which our setup would be suspect, so this run does not settle the verdict.

First-frame success, %. Intervals are 95%: Wilson for a suite, whole tasks resampled for a mean:

| | Replans every | Episodes per suite | Spatial | Object | Goal | Long | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA paper (its own, differently built model) | 1 | 100 | 90 | 96 | 92 | 71 | 87.3 |
| User report, LeRobot issue 2354 (our checkpoint) | 1 | 100 | 73 | 91 | 83 | 43 | 72.5 |
| **Arm P (judged)** | 1 | 100 | 68 (58.3 to 76.3) | 88 (80.2 to 93.0) | 74 (64.6 to 81.6) | 34 (25.5 to 43.7) | **66.0** |
| Arm R (description) | 10 | 300 | 57.0 (51.3 to 62.5) | 86.7 (82.4 to 90.1) | 68.7 (63.2 to 73.7) | 37.7 (32.4 to 43.3) | 62.5 (56.5 to 68.3) |

**Reading.** This is no evidence of a fault in our setup, and it does not prove there is none. Arm P is 3 to 9 points under the user report in every suite; none reaches the 20 points that would call for a closer look. The 62.5% line rests on that one report, so it is weak.

**Description only, no verdict:**

- **Stable success**, our own measure, mean of the four suites with whole tasks resampled: arm P 65.25% (58.00 to 72.50), arm R 61.42% (55.42 to 67.25). Holding the goal for 10 steps costs about one point.
- **Replanning**, first-frame success. On the 400 shared starts, arm P alone succeeded in 59 and arm R alone in 41: +4.5 points (-0.2 to +9.5, pairs resampled), exact McNemar p = 0.089. No difference shown.
- **The four tasks whose starts settle differently from MuJoCo 3.4.0 on**, first-frame, arm P then arm R, 95% Wilson: Spatial 5, 7/10 (40% to 89%) and 10/30 (19% to 51%); LIBERO-10 0, 0/10 (0% to 28%) and 1/30 (1% to 17%); LIBERO-10 1, 3/10 (11% to 60%) and 8/30 (14% to 44%); LIBERO-10 7, 1/10 (2% to 40%) and 7/30 (12% to 41%). Only for LIBERO-10 0 does the suite's rate lie above the task's interval in both arms; for Spatial 5 it does in arm R only. This run has no older MuJoCo to compare with, so it cannot say why.
- **Beside E1.** Stable success under our usual replanning is 109/300 on the original LIBERO-10 tasks (36.3%, 95% Wilson 31.1 to 41.9) and was 125/663 on E1's perturbed ones (18.9%, 16.1 to 22.0). So this checkpoint fails most LIBERO-10 episodes without any perturbation. The two runs weigh the base tasks differently, so the gap is not a measured effect of the perturbations.

**Limits.** 10 episodes per task in the judged arm, so per-task rates are rough. E0 tests our install (the original tasks inside LIBERO-plus), not stock LIBERO.

**What changed because of it.** Nothing in the code, and no earlier number. Rule 4 does not apply, so E1 and E2 get no caveat from E0.

## 2026-12-28: Code change: E0 can be judged (no run yet)

`scripts/analyze_e0.py` (T6/6.3) applies the rules fixed before the run (PLAN T6, D-13): no verdict if an episode is missing or crashed, in either arm, or a row ran another protocol (a crash is a fault in the run, so that job is rerun; D-13); otherwise arm P's first-frame success, averaged over the four suites with equal weight and the other invalid episodes included, against 77.3% and 62.5%. It also prints an interval that resamples whole tasks within each suite, and arm P against arm R on the 400 shared starts.

These are new quantities. No earlier number changes meaning. **Nothing has been measured:** the script has only run on hand-made rows. The run is CLUSTER CHECK T6/6.4.

## 2026-12-27: Code change: the original tasks can be run, for E0 (no run yet)

!! BREAKS LOG FORMAT: every hooked `run_eval.py` and `search.py` row gains `original_tasks`, and `run_eval.py` rows also gain `n_action_steps` when `--policy.n_action_steps=` is given (search rows already had it). `init_state_id` is now the stored start state the reset used (LeRobot's counter before the reset, modulo the number of states) instead of the counter afterwards minus 1. Every earlier run used one episode per task, where both are 0. Older rows stay readable: a row without `original_tasks` is a variant. No earlier number changes meaning.

`run_eval.py --original-tasks` registers a suite's 10 original LIBERO tasks, in stock order, in place of its variants, and the new `scripts/hpc/e0.sbatch` runs E0's two arms with it (PLAN T6, D-13). `check_logs.py` fails an original-tasks log unless every task ran from each start state 0 to n-1 once, under its own name, with a policy call every `n_action_steps` steps. Every script that looks rows up as variants now refuses original-tasks rows, because original task i and variant i of a suite share `(suite, index)`. **Nothing has been run:** that the real LIBERO-plus and LeRobot take the registration is CLUSTER CHECK T6/6.4.

## 2026-12-27: T5, lead time on the E1 run: too few to judge, 2 of 537 failures are drops off the table

**Run.** CLUSTER CHECK T5/5.5, `scripts/analyze_lead.py` at `586549e` (branch `rq-t5-lead-time`, not merged into `main` when this was written), on the finished E1 logs `outputs/rollouts/e1_full` and their object map `$RQ_OUT/maps/e1_full_objects.jsonl` (job 57228895, CLUSTER CHECK T5/5.3). No new rollouts; the protocol is that of the 2026-12-26 E1 entry. `git status` showed one untracked file, `scripts/hpc/site.env`, and no tracked file changed. Report: `$RQ_OUT/lead_e1_full.txt`.

**What was analysed.** All 663 episodes are valid: 538 failures and 125 successes. One failure is left out, `libero_10` task_index 1958, where the moka pot is already falling at step 0 (D-12, amended). That leaves 537 failures and 125 successes. The held-out alarms, which keep 1958, equal those of the E1 entry.

**Verdict by the rules fixed before the run (PLAN 5.5).** Intervals in this entry are 95% Wilson.

- **The irrecoverable rule did not contradict itself.** No object came back above the line after the rule fired, and no such episode succeeded.
- **Too few to judge.** 2 of 537 failures, 0.4% (0.1% to 1.3%), have an irrecoverable step, where the rule needs 30. One is a Light Conditions scenario of the microwave task, at step 335; the other an Objects Layout scenario of the two-mugs-on-plates task, at step 320. No warned share and no lead time is reported for any score.

**Reading.** Under D-12's rule, a goal object more than 10 cm below its table top, E1's failures are almost never drops off the table. This says nothing for or against how early the alarms warn. The rule is a lower bound: it does not see objects that are out of reach, toppled or wedged on the table.

**Recovery time (description only, no verdict).** A lift is at least 10 steps in a row with a goal object 3 cm or more above its height at step 0. A recovery is a lift that ends and is followed by another lift of the same object.

| | Failures | Successes |
| --- | --- | --- |
| Episodes with at least one recovery | 41/537 8% (6% to 10%) | 1/125 1% (0% to 4%) |
| Recoveries | 58 | not reported back |
| Steps between the lifts | median 23 (1 to 321) | 197, in the one episode |

In the successes, recoveries took 0.6% of all steps to success. The script does not say why an object came down, so a recovery is not proof of a dropped grasp.

**Limits.** One rollout per scenario. The 10 cm line was fixed before any object position was read, but after the E1 alarm results were known. Leaving out 1958 was decided later, after its object positions had been read, and it lowers the count: 1958 meets the rule at step 0 (0.398 m, against a line at 0.80 m). With it kept, the count would be 3 of 538, 0.6% (0.2% to 1.6%), still too few to judge.

## 2026-12-27: Code change: lead time and recovery time can be computed (no run yet)

`scripts/analyze_lead.py` (T5/5.4) applies D-12 to a finished log and its object map: a failure is irrecoverable from the first step at which a goal object is more than 10 cm below its table top, and lead time is that step minus the first-alarm step of E1's held-out alarm, with 0 or less counting as no warning. Scenarios with a goal object off its table at the start are left out and named. It also describes recovery time (a lift that ends and is followed by another lift of the same object).

These are new quantities. No earlier number changes meaning, and the E1 verdict (D-11) is untouched. `analyze_monitor.py`'s closing line now points to the new script instead of saying the rule does not exist. **No lead time or recovery time has been measured:** the script has only run on hand-made logs. The run on `e1_full` is CLUSTER CHECK T5/5.5, judged by the rules of PLAN 5.5.

## 2026-12-26: E1: one of three monitor scores predicts failure, weakly

Dated by the day the output was judged.

**Run.** CLUSTER CHECK T4/4.4 block C, `rollout.sbatch`, job 56791858 (TAG `e1_full`) at `af9d617` with no uncommitted changes: all 663 usable LIBERO-10 loop-pool scenarios, one rollout each, 2 shards, K=4, `n_action_steps=10`, stable success over 10 steps, cleaned instructions, seed 1000, NVIDIA B200. Logs: `outputs/rollouts/e1_full`. All 663 episodes are complete and valid.

**Verdict by the rule fixed before the run (PLAN 4.4, D-11).** Matched time is step 150. The threshold is p < 0.05 / 3 = 0.01667. The interval resamples whole base tasks; it is descriptive and not part of the verdict.

| Score | Headline AUROC | 95% interval | p | Verdict |
| --- | --- | --- | --- | --- |
| inconsistency | 0.622 | 0.559 to 0.698 | 0.00095 | predicts failure beyond elapsed time, perturbation family and task, on the tasks the policy sometimes solves (8 of 10 base tasks contribute) |
| disagreement | 0.563 | 0.448 to 0.687 | 0.08405 | inconclusive, claim nothing |
| feature drift | 0.453 | 0.363 to 0.560 | 0.20244 | inconclusive, claim nothing |

**The alarm is weak.** Held-out alarm at alpha 0.1, unseen-task row:

| Score | Failures caught | Warned before step 350 | False alarms |
| --- | --- | --- | --- |
| inconsistency | 115/538 21% (18% to 25%) | 87/538 16% (13% to 20%) | 14/125 11% (7% to 18%) |
| disagreement | 163/538 30% (27% to 34%) | 119/538 22% (19% to 26%) | 12/125 10% (6% to 16%) |
| feature drift | 45/538 8% (6% to 11%) | 37/538 7% (5% to 9%) | 14/125 11% (7% to 18%) |

The timestep baseline catches 538/538 failures (99% to 100%) with 13/125 false alarms, 10% (6% to 17%), but its first alarm comes at steps 386 to 408, when failures have simply outlasted most successes. It warns of 0/538 before step 350 (0% to 1%).

**A simple baseline also separates outcomes, in the direction not assumed.** Action norm is the largest commanded action so far, set up as "larger = failure". It scored 0.334 (0.258 to 0.400, p 0.00005): compared within family and base task, failing episodes tended to have the smaller largest action by step 150. It was not tested against inconsistency, so nothing here says which is better. The direction was seen in this data, so this is a hypothesis for new data, not a result.

**Success by family.** Language 1/184 1% (0% to 3%); Light 29/71 41% (30% to 52%); Objects layout 50/200 25% (20% to 31%); Robot start state 45/208 22% (17% to 28%); All 125/663 19% (16% to 22%).

**Time and stalls (descriptive).** No failure was a stall (0/538, 0% to 1%), by commanded motion only. 25 of 125 successes, 20% (14% to 28%), became stable at step 350 or later, against 4 of 66, 6% (2% to 15%), in T1 and T3. The two intervals just overlap. T1 and T3 ran only parts of this pool, with a different family mix, and share some scenarios with each other, so their 66 successes are not all independent. Step 350 may be a poorer "overdue" line than those runs suggested. Policy calls took 37% of elapsed time; median time to success was 20.6 s.

**Limits.** One rollout per scenario. The verdict says nothing about the two tasks never solved, or about a new task. No lead time: the irrecoverable-failure rule does not exist.

## 2026-12-24: E1 proving run: the job and the analyses work on the real stack (pipeline check)

**Run.** CLUSTER CHECK T4/4.4 block B, `rollout.sbatch` at `af9d617` with no uncommitted changes (jobs 56789428 and 56789429): the same 16 loop-pool scenarios from LIBERO-10 with K=4 (`e1_prove`) and K=1 (`e1_prove_k1`), 2 shards each, `n_action_steps=10`, seed 1000, NVIDIA L4. This is not an E1 result: 16 valid episodes per run, where the rule needs 597.

**What came out.** All 32 episodes are complete and valid, and both runs hold the same 16 ids. The control frequency is 20 Hz in every episode. Stable success was 2/16 in each run (12%, 3% to 36%). A resubmitted shard refused to start and left the earlier files unchanged.

| | K=4 | K=1 |
| --- | --- | --- |
| Median time per policy call | 0.253 s (776 calls) | 0.210 s (779 calls) |
| Median time between steps without a call | 0.0048 s | 0.0049 s |
| Share of elapsed time on policy calls | 34% | 30% |
| Median time to success (n=2) | 19.67 s | 19.66 s |

**Reading.** The monitor's three extra samples add about 0.04 s to a policy call on this GPU. The simulator stood still during the calls. No failure was a stall (0/14 in each run, 0% to 22%), again by commanded motion only.

## 2026-12-24: code change for T4, E1 is judged within perturbation family and base task (D-11)

!! BREAKS COMPARABILITY: E1's headline is from now on the time-matched AUROC within each family and base task, averaged by success-failure pairs. It is not comparable with the naive or pooled time-matched AUROC that stood for E1 before, which `analyze_monitor.py` still prints and computes as before. No earlier E1 number is in use.

`analyze_monitor.py` adds the headline with a permutation p and, for the three scores, the verdict of PLAN T4 4.4; AUPRC; a family baseline (in-sample, so flattering) and an action-norm baseline (L2 norm of the executed action, higher = failure). A log with one outcome only no longer exits with an error. The held-out alarm's numbers do not change. Checked on the laptop only, on hand-made logs; no real log has been through it.

## 2026-12-24: T4 check on the finished T1 and T3 logs: no failure is a stall (exploratory)

**Run.** `scripts/analyze_time.py` (branch `rq-t4-e1-rerun`; the user was given `b10ded2`, the hash was not pasted back) on `outputs/hook_check/t1_n100/hooked`, `outputs/search/t3_full/uniform` and `outputs/search/t3_full/adversary`. No new rollouts. Protocol as in the T1 and T3 entries. Some scenarios appear in more than one of the three logs, so they are not independent.

**Stalls.** None of the 434 failures (82, 165 and 187) had 50 steps in a row with a commanded arm translation of at most 0.1, and none of the 66 successes did (T1 0/82, 0% to 4%; uniform 0/165, 0% to 2%; adversary 0/187, 0% to 2%). By this measure the policy fails while moving, not by stopping. It is the motion the policy asked for, not whether the arm moved. The installed source confirms the measure: the controller is `OSC_POSE` and LeRobot's default control is relative.

**Overdue.** 4 of 66 successes became stable at step 350 or later (steps 360, 361, 426 and 462), each exactly 9 steps after first reaching the goal.

**A first look at the alarms, seen before the E1 run.** Held-out alarms at alpha 0.1, warnings before step 350, unseen-task row:

| Log | Detector | Failures warned | False alarms before step 350 |
| --- | --- | --- | --- |
| T1 | disagreement | 11/82 (8% to 22%) | 1/18 (1% to 26%) |
| T1 | inconsistency | 9/82 (6% to 20%) | 2/18 (3% to 33%) |
| T1 | feature drift | 9/82 (6% to 20%) | 2/18 (3% to 33%) |
| T1 | timestep | 10/82 (7% to 21%) | 1/18 (1% to 26%) |
| T3 uniform | disagreement | 52/165 (25% to 39%) | 3/35 (3% to 22%) |
| T3 uniform | inconsistency | 19/165 (7% to 17%) | 2/35 (2% to 19%) |
| T3 uniform | feature drift | 8/165 (2% to 9%) | 6/35 (8% to 33%) |
| T3 uniform | timestep | 34/165 (15% to 27%) | 5/35 (6% to 29%) |

Most rates are close to the false-alarm rate or to the clock's. Disagreement in the T3 uniform arm is the only one that stands out, and T1 does not show it as clearly. The adversary arm is left out of the table: 61.5% of it is Language. These are small, exploratory numbers, not controlled for family or task, and not an E1 result.

**What it means for E1.** The verdict rule (D-11, PLAN 4.3 and 4.4) was fixed and committed before these numbers were seen, and must not be changed because of them. E1 runs the same scenarios again with the same eval seed, so these logs are not independent evidence for or against its result.

## 2026-12-24: code change for T4, the log records how long the policy takes to act

!! BREAKS LOG FORMAT: every hooked run from now on (rollout, T1, T2 and E2 jobs) writes a `think_s` array of shape (T,) in each episode's `.npz`, and `control_freq` and `gpu` on each `episodes.jsonl` row. Older logs stay readable: `check_logs.py` asks only E1 rows for the three, and no E1 log was written before them. No earlier number changes meaning.

`think_s` is the wall time from the previous environment step (or reset) returning to the next step being called: the policy, the hooks' per-step logging and LeRobot's loop. The simulator stands still in it, so step counts do not include it. The hooks add no call on the simulator or the predicate. `check_logs.py` also no longer crashes on a K=1 log; it passes one and says it is unusable for the monitor, which `analyze_monitor.py` already refused. Checked on the laptop only, against fakes. Where LeRobot keeps the control frequency is unverified; a wrong path stops the job at its first reset.

## 2026-12-24: code change for T4, E1's alarm is judged on episodes its threshold never saw (D-10)

!! BREAKS COMPARABILITY: E1's alarm numbers from `analyze_monitor.py` (threshold, catch rate, false alarms, for every score and the timestep baseline) are not comparable with what it printed before. The threshold was fitted and scored on the same successful episodes, which bounded the false alarms by construction. No earlier E1 number is in use. The naive and time-matched AUROC do not change on a log that passes the new checks.

Each episode is now judged by a threshold fitted without it: on the successes of the other nine base tasks (unseen task), and on the successes outside its fold in 10 seeded folds (seen task). The rates come by score, by base task and by family, with `n` and Wilson intervals, and the pooled rates with an interval that resamples whole tasks. The analysis now counts invalid rows with their reasons, and stops on a scenario that appears twice, on empty or wrongly shaped features or chunks (which would have scored 0 without a word) and on a row that does not match the registry. Checked on the laptop only, on hand-made logs; the first real log is PLAN T4, step 4.4.

## 2026-12-24: code change for T4, the rollout job's scenarios and seed are fixed and recorded

!! BREAKS COMPARABILITY: success rates of `rollout.sbatch` runs from now on are not comparable with its earlier runs (the discarded first E1 batch and the 20-id runs of 2026-12-02 and 2026-12-22): the pool it draws from now leaves out two ids, so the same `N` and `SEED` draw different ids. The seed is also passed explicitly now; whether it differs from what those runs used is unknown (LeRobot's default was not checked).

!! BREAKS LOG FORMAT: rows written by `rollout.sbatch` gain `experiment` (E1) and `eval_seed`; rows of the T1 and T2 jobs gain `eval_seed` if rerun. Older rows stay readable, and `check_logs.py` asks only E1 and E2 rows for the seed.

`rollout.sbatch` now leaves out LIBERO-10 task ids 1401 and 1292 (663 of the 665 loop-pool scenarios are drawable), passes `--seed` (`EVAL_SEED`, default 1000; before, none was passed and LeRobot's default applied), takes its shard count from `NSHARDS`, and refuses an existing shard directory instead of writing a timestamped copy beside it. No earlier E1 number is in use. Checked on the laptop only; the cluster proof is PLAN T4, step 4.4.

## 2026-12-24: T3, the E2 rerun: the adversary finds failures faster than uniform sampling, by finding the Language weakness (lift 1.13x)

**Run.** `search.sbatch` with `ROUNDS=10 BATCH=20 SEED=1 TAG=t3_full` on `rq-t3-e2-rerun` (`830d260`, read from the cluster clone after the run), job 56706667, COMPLETED 0:0 in 10,676 s, output in `outputs/search/t3_full`. One search on the LIBERO-10 loop pool without the two defective Language ids (663 scenarios, 14 cells), 200 episodes per arm. Sampler seed 1, eval seed 1000 on all 400 rows, `n_action_steps` 10, K=4, hold of 10 steps, cleaned instructions. No episode was invalid or unmatched, and neither defective id ran. The decision rule was fixed before the run (PLAN T3, step 3.3).

**What came out.**

| Arm | Valid failures | 95% interval | Cells tried | Cells with a failure |
| --- | --- | --- | --- | --- |
| Adversary | 187/200 (93.5%) | 89.2% to 96.2% | 14 | 11 |
| Uniform | 165/200 (82.5%) | 76.6% to 87.1% | 14 | 14 |

Lift 1.13x (95% 1.06 to 1.22). The ceiling, with uniform failing this often, is 1.21x.

| Family | Budget, adversary | Budget, uniform | Failures, adversary | Failures, uniform |
| --- | --- | --- | --- | --- |
| Language Instructions | 61.5% | 25.0% | 123/123 (97.0% to 100%) | 50/50 (92.9% to 100%) |
| Robot Initial States | 27.0% | 34.0% | 49/54 (80.1% to 96.0%) | 56/68 (71.6% to 89.6%) |
| Objects Layout | 9.5% | 22.0% | 14/19 (51.2% to 88.2%) | 35/44 (65.5% to 88.8%) |
| Light Conditions | 2.0% | 19.0% | 1/4 (4.6% to 69.9%) | 24/38 (47.3% to 76.6%) |

**Verdict by the rule: the adversary finds failures faster than uniform sampling, spending 61.5% of its budget on Language against 25.0% for uniform, so the claim is that it finds the Language weakness.** No finer learning is claimed.

**What it does not show.**

- Outside Language the adversary failed 64/77 (83.1%, 73.2% to 89.9%) and uniform 115/150 (76.7%, 69.3% to 82.7%). The intervals overlap, and this is a diagnostic, not a fair test: the adversary's share there depends on its own outcomes.
- The adversary found failures in fewer cells than uniform (11 against 14). It finds more failures, not more kinds of failure.
- One search on one pool with one sampler seed, so how much the lift varies between searches is not measured.

**The episodes are not independent.** The lift interval treats them as if they were, but the adversary adapts, and 109 scenarios ran in both arms. In 11 of those the step count, outcome and printed disagreement (min, median, max) are identical, so they are probably exact repeats. The other 98 are reruns of the same scenario; 7 of the 109 ended differently in the two arms (one-off count from the job log, no committed script).

**Proving run.** `t3_prove` (`ROUNDS=2 BATCH=4`, job 56701426, 2026-12-23): adversary 7/8, uniform 8/8. A pipeline check, not pooled with the run above.

## 2026-12-23: code change for T3, the E2 search leaves out two scenarios and fixes the rollout seed

!! BREAKS COMPARABILITY: E2 valid-failure rates, cells hit and lift from `search.py` are not comparable with earlier E2 runs (the discarded run of 2026-12-02 and the pipeline check `check04`).

!! BREAKS LOG FORMAT: E2 search rows in `episodes.jsonl` gain `eval_seed` and `lerobot_args`, and `meta.json` gains `eval_seed`. Older rows stay readable. `check_logs.py` now prints `eval_seed` for E2 logs and fails one whose rows lack it, mix two values or do not carry `--seed=<eval_seed>` in `lerobot_args`; logs with neither field, and the other jobs' logs, pass as before.

Both arms' pool drops LIBERO-10 task ids 1401 and 1292 (registry indices 1400 and 1291), whose instruction text is defective upstream, which leaves 663 of the 665 loop-pool scenarios. Every `lerobot-eval` call now gets an explicit `--seed` (`EVAL_SEED`, default 1000); before, none was passed and LeRobot's default applied. `SEED` still seeds only the samplers. The manifest, the splits and the other scripts' pools are unchanged. The cluster runs (PLAN T3, step 3.3) are in the entry above.

## 2026-12-23: T2, rewording the instruction costs success on the Language scenarios (1/60 against 20/60)

**Run.** `language_check.sbatch` with `N=60` on `rq-t2-language` (`9c4a02e`), LeRobot `e581c1d`, output in `outputs/language_check/n60_ss1_es1000`. Both arms ran the same 60 LIBERO-10 loop-pool Language Instructions ids, 6 per base task, drawn without the two defective ids 1401 and 1292 (sample seed 1, eval seed 1000, `n_action_steps` 10, K=4, hold of 10 steps, cleaned instructions). The only difference is the text: the `reworded` arm gets the variant's own instruction, the `original` arm (`--original-language`) its base task's. All 60 pairs were valid. The decision rule was fixed before the run (PLAN T2, step 2.3).

**What came out.**

| Arm | Stable success | 95% interval |
| --- | --- | --- |
| Reworded | 1/60 | 0.3% to 8.9% |
| Original | 20/60 | 22.7% to 45.9% |

Both arms succeeded on 1 pair, only original on 19, only reworded on 0, neither on 40. Exact McNemar p = 3.8e-06. The paired difference is +31.7 points (95% +20.0 to +43.3). Touched gives the same counts.

**Verdict by the rule: rewording costs success.** The failures are real, and the family stays in the pool. The 1/30 in T1 is not a text-delivery bug.

**The 60 pairs are not independent.** The original arm repeats 10 base scenes, so the McNemar p and the interval above are too confident. Counted by base task (a check added after seeing the data), original is higher in 6 tasks, lower in none and tied at 0/6 against 0/6 in 4. A sign-flip test over tasks gives p = 0.031, and resampling tasks gives about +13 to +53 points (20,000 resamples, seed 0; one-off calculation from the table below, no committed script). The direction holds; the size is uncertain.

| Base task | Reworded | Original |
| --- | --- | --- |
| Book in the caddy | 0/6 | 6/6 |
| White mug on the plate, pudding to its right | 0/6 | 4/6 |
| Stove on, moka pot on it | 1/6 | 4/6 |
| Cream cheese and butter in the basket | 0/6 | 3/6 |
| Bowl in the bottom drawer | 0/6 | 2/6 |
| Alphabet soup and tomato sauce in the basket | 0/6 | 1/6 |
| Alphabet soup and cream cheese in the basket | 0/6 | 0/6 |
| Both moka pots on the stove | 0/6 | 0/6 |
| Two mugs on two plates | 0/6 | 0/6 |
| Mug in the microwave | 0/6 | 0/6 |

The four tasks at 0/6 in both arms say nothing about wording: the policy also failed them with the original text, though 0/6 on one scene still allows a success rate up to 39%.

**At least one mild rewording failed too** (exploratory, one example). "kindly pick up the book and place it in the back compartment of the caddy" failed, while the original text succeeded in all 6 repeats of that scene. Nobody has graded the rewordings, so how the effect depends on their distance from the original is not measured.

**The text reached the policy.** The installed SmolVLA appends the language embedding to its prefix. The first-call features were identical across the 6 original-text episodes of each base task, and differed between the arms in all 60 pairs, so the 6 variants of a task start from the same scene and the arms differ only through the text (10 of 10 tasks).

**What it means for E1 and E2.** The Language family is about 30% of the LIBERO-10 loop pool and failed 59 of 60 times here (defective ids excluded), so E2's adversary can win by picking the family alone and has almost nothing to learn inside it. For E1 it adds failures with almost no successes to compare them with.

**Proving run.** `N=10` (`n10_ss1_es1000`): 0/10 reworded (0% to 27.8%), 5/10 original (23.7% to 76.3%). A pipeline check, not pooled with the run above: it uses the same seeds and shares ids with it.

## 2026-12-23: code change for T2, the original instruction for Language variants

!! BREAKS LOG FORMAT: `episodes.jsonl` rows gain `original_language` (bool). Rows written before this change lack it, which means off; they stay readable.

`run_eval.py --original-language` gives Language Instructions variants their base task's instruction instead of the reworded one. It is off by default, so no earlier number changes its meaning. A run with it on measures a different protocol and is not comparable with a default run on the Language family. New: `scripts/hpc/language_check.sbatch`, `scripts/language_ids.py`, `scripts/compare_language.py`. `check_logs.py` now prints the setting and fails a log that mixes the two. `compare_hooks.py` shares its pairing code with the new analysis through `redqueen/pairing.py`; its output is unchanged. The cluster run (PLAN T2, step 2.3) is in the entry above.

## 2026-12-23: T1, no effect of the logging hooks detected on 100 paired scenarios

**Run.** `hook_check.sbatch` with `N=100 TAG=t1_n100` on `rq-t1-hook-check` (`02fcdb9`), LeRobot `e581c1d`, output in `outputs/hook_check/t1_n100`. Both arms ran the same 100 LIBERO-10 loop-pool ids (sample seed 1, eval seed 1000, `n_action_steps` 10, cleaned instructions). The hooked arm used K=4 and a hold of 10 steps. All 100 pairs were valid. The decision rule was fixed before the run (PLAN T1, step 1.3, and D-09).

**What came out.** "Touched" means the goal predicate fired at least once.

| Arm | Touched | 95% interval |
| --- | --- | --- |
| Unhooked | 23/100 | 15.8% to 32.2% |
| Hooked | 19/100 | 12.5% to 27.8% |

Both arms touched on 9 scenarios, only unhooked on 14, only hooked on 10, neither on 67. Exact McNemar p = 0.54. The paired difference is -4 points (95% -13 to +5).

**Verdict by the rule: no effect detected.** This rules out a large loss, not a small one: the interval still allows the hooks to cost up to about 13 points. It tests all the hooks together, including the extra predicate check at reset (U1), not each one.

**Stable success works.** The hooked arm held success on 18/100 (11.7% to 26.7%). Of the 19 episodes that touched, 18 held it for 10 steps, so these successes are mostly not transient. This is the first usable measurement of stable success.

**Outcomes vary between runs of the same scenario.** 24 of the 33 scenarios that any arm touched were touched by only one arm. One rollout per scenario is a noisy label, which matters for how E2 credits the adversary.

**The earlier 0/20.** At 19% per episode, 0/20 has a probability of about 1.5%, so those twenty ids were probably harder than average, unlucky, or both. The hooks are not needed to explain it, and the two 0/20 runs are near-replicates of each other.

**Exploratory, chosen after seeing the data.** Touched by group, unhooked then hooked:

| Group | n | Unhooked | Hooked |
| --- | --- | --- | --- |
| Language Instructions | 30 | 1 | 1 |
| Light Conditions | 19 | 9 | 5 |
| Objects Layout | 22 | 5 | 8 |
| Robot Initial States | 29 | 8 | 5 |
| Level 1 | 22 | 7 | 3 |
| Level 2 | 28 | 7 | 9 |
| Level 3 | 29 | 5 | 7 |
| Level 4 | 21 | 4 | 0 |

The Language family almost never succeeds in either arm. That is either real sensitivity to rewording or a problem with the text the policy receives, as with the instruction suffixes in November. Nobody has checked which. Difficulty level separates the outcomes less clearly than family does, so `search.py --levels` may not be the right way to find scenarios the policy sometimes solves.

**What it means for E1 and E2.** E1 now has both outcomes to work with, about 18% stable success. In E2 uniform sampling already fails about 82% of the time, which caps the lift at about 1.22x.

## 2026-12-22: Correction, the 4/20 and the 0/20 runs did not use the same twenty ids

**What was wrong.** The two entries below say the 0/20 runs repeated the ids that scored 4/20 unhooked. They did not. `157a3ce` (2026-11-30) changed the draw order in `scripts/sample_ids.py`, after the 2026-11-13 diagnostic. Running the sampler at both commits with `--n 20 --seed 0` gives sets that share 15 ids. Only in the old set: 1364, 1373, 1393, 1416, 2467. Only in the new set: 385, 597, 1985, 2137, 2298. The November run's `eval_info.json` (`outputs/diag-51225748/long_clean`) confirms it used the old set (PLAN T1, step 1.1).

**What this withdraws.**

- "The hooked policy never reaches the goal" is false. In `check04` one adversary episode reached the goal and held it (1 raw hit, 7 failures in 8 valid episodes).
- "The hooks are the main suspect" is not supported. The pre-fix E2 run already had the reset check, the K-sample patch, the feature capture and a step patch, and about 20% of its episodes touched success. Reading the code since then finds no change that acts before the first success.
- The 2026-12-02 claim that hiding the predicate lowered the success rate is not supported either. Its p of 0.012 treated 20% as a known rate. Fisher's exact test on 0/20 against 4/20 gives p = 0.11 two-sided, and the ids differed.
- The two 0/20 runs are not independent evidence. They share ids, K and, as far as we know, the seed, so they are not 0/40.

**On the shared ids.** The four November successes were 2178, 2324, 2467 and 2498. Three of them are on shared ids, so the comparison there is 3/15 unhooked against 0/15 hooked (exact McNemar p = 0.25). Different ids account for only one of the four; the rest is either chance or a real effect, and this sample cannot tell which.

**Where that leaves it.** Nobody has run hooked and unhooked on the same scenarios. PLAN T1 proposes that comparison.

## 2026-12-22: Rerun of the twenty ids still scores 0/20; T0 cluster checks pass

**Run.** Two small runs on branch `rq-t0-audit` (`67fb44e`). `rollout.sbatch` with `SPLIT=loop_pool N=20 K=4 TAG=cc05` used the same twenty LIBERO-10 ids as 2026-12-02 and took 689 s. `search.sbatch` with `ROUNDS=2 BATCH=4 TAG=check04` took 8 episodes per arm.

**What came out.** `cc05`: all twenty episodes ran the full 520 steps and none succeeded, 0/20 again (Wilson 95% 0% to 16%). The run is still short of the unhooked 4/20 on these ids. `summarize_rollouts.py` reports 0 touched success but not stable, so no episode reached the goal even for one frame. Logging is now complete: `check_logs` checked 20 of 20 episodes and printed OK. Every episode has 52 calls with K 4, horizon 50, dim 7, `features (52, 960)` and `actions (520, 7)`. The two episodes printed have disagreement medians of 0.156 and 0.081. `check04`: in the adversary arm, 7 of 8 valid episodes failed (53% to 98%), against 8 of 8 in the uniform arm (68% to 100%). That gives a lift of 0.88x with a 95% interval of 0.62 to 1.00, and `unmatched` was 0 in both arms. This is a pipeline check, not an E2 result: 8 episodes per arm and a near-saturated failure rate.

**What changed.** CLUSTER CHECKs T0/0.4 and T0/0.5 passed, and they close four unverified assumptions (PROGRESS). The 0/20 is still unexplained: 2026-12-02 backed out the predicate suppression, and the success rate did not come back.

**Next.** The hold is not what rejects these episodes: with zero touched, the hooked policy never reaches the goal. The next suspect is the hooks themselves, compared against the unhooked `diagnose.sbatch` arm on the same ids.

## 2026-12-02: Termination fix confirmed, predicate suppression backed out

**Run.** `rollout.sbatch` with `N=20`: the same twenty LIBERO-10 variants `diagnose.sbatch` scored 4/20 on without the patches.

**What came out.** All twenty episodes ran the full 520 steps, so nothing is cut short any more and the termination fix holds. No episode touched success at all, against 4/20 on these exact ids unhooked and about 22% of 170 episodes in the pre-fix E2 run.

**Cause.** The same commit had also hidden `check_success` from `LiberoEnv.step` for the duration of each step, to stop a revision that resets on termination from doing so on a success frame. That is the only patch-side difference from the pre-fix run, though the two draw different scenarios; zero of twenty is unlikely against either rate (p about 0.012 against 4/20, 0.006 against 22%). The mechanism is not established: the patch still evaluated the predicate once per step, so call count alone does not explain it, and nothing here was read off LIBERO's source.

**Fix.** Backed out. The patch reads `info["is_success"]` as `LiberoEnv` computed it and neither calls, skips nor suppresses an evaluation of its own. The reset guard is kept, and its never firing is what rules out the self-resetting revision on this cluster.

**Next.** Rerun the same twenty ids. A non-zero `touched` restores the unhooked baseline; `touched` near 4 with no successes would be the first real measurement of whether these successes are transient.

## 2026-12-02: First E2 run discarded, the stable-success hold was unreachable

**What happened.** `search.py` ran 4 of 10 rounds before being cancelled. Both arms scored a valid-failure rate of exactly 1.000, so `analyze_search.py` reported a lift of 1.00x with an interval of 1.00 to 1.00 — a saturated metric, not a null result. `summarize_rollouts.py` put 35 of the 170 episodes logged by then in "touched success but not stable", about 20%, which matches the 4/20 the unhooked `diagnose.sbatch` arm scored on the same pool.

**Cause.** In every episode that touched success the predicate fired exactly once, on the last step: `steps == first_success_step + 1` and a longest streak of 1, across all 37 such episodes. The success frame was recorded in the same episode, so nothing reset mid-step; the only remaining path is `info["done"]`, which `LiberoEnv.step` passes through from LIBERO and which therefore carries the goal predicate. The patch terminated on `info["done"] or stable`, so the episode ended on the first success frame and a hold of more than one step could never be observed. Stable success was unreachable rather than rare, and every episode scored a failure. That `done` carries the predicate is inferred from the step counts, not read off LIBERO's source.

**Fix.** The patch now terminates on stable success, or on a `done` that does not coincide with the predicate — a `done` on a success frame is that first frame and is ignored. Episode rows carry `holding`, true when an episode ended part-way through a streak, and `analyze_search.py` gained a `touched` column and a warning when the failure rate saturates in both arms. A test with a fake `LiberoEnv` carrying LIBERO's termination semantics pins the hold down without a GPU; against the old code it reproduces the cluster signature exactly.

**Also affects E1.** E1 reads the same `success` field, so logged E1 rollouts carry the same all-failure labelling and `auroc` returns nan with only one class present. Nothing from either experiment is used as a result.

**Still open.** Even once the hold works, the unhooked baseline on this pool is about 20% success, which caps the measurable lift at 1.25x. E2 needs scenarios the policy sometimes solves; `search.py --levels` is the lever, and the loop pool is stratified 189/130/176/170 over levels 1-4.

## 2026-12-01: E2 built, not yet run

**Code.** `scripts/hpc/search.py` runs the adversary and uniform arms in one job over the same loop pool and the same per-arm budget, alternating rounds. `scripts/analyze_search.py` reports the valid-failure rate per arm, the bootstrap lift, cells covered, cells with a failure, and the cumulative failure curve.

**Checked offline.** Three simulated-oracle tests pin the claim down before any GPU time: with one hard cell the adversary finds well over 1.5x the failures of uniform sampling; with every cell equally hard the arms come out level, which is the control that makes a positive lift mean something; and a cell the validity gate always rejects does not attract the budget.

**Not run yet.** No cluster numbers. The run is 400 episodes, about 3 h.

## 2026-12-01: First E1 batch discarded, feature logging was silently empty

**What happened.** `scripts/check_logs.py` on the first shard reported complete action chunks (52 calls, K=4, chunks that differ) but `features (0,)` on every episode, so the run was stopped rather than analysed.

**Cause.** The capture used `register_forward_hook` on the policy's `vlm_with_expert` module. SmolVLA's `sample_actions` calls `self.vlm_with_expert.forward(...)` directly instead of calling the module, and a forward hook only fires through `__call__`. The hook could never run; this was never a partial failure.

**Fix.** `redqueen/lerobot_hooks.py` now wraps `SmolVLMWithExpertModel.forward` itself and keeps the prefix pass, which is the call that arrives with `inputs_embeds=[prefix, None]`. If the first policy call of a run still captures nothing, the run now raises instead of continuing: a monitor score that is identically zero for hours is worse than a job that dies in seconds.

**Kept.** The two chunk-based scores were logged correctly, and the timings match the calibration run (520 steps, 0/5 success on these LIBERO-10 variants). Nothing from this batch is used as a result.

## 2026-11-30: E1 launched

**Run.** Logged rollouts on 400 loop-pool scenarios from LIBERO-10, split over two SLURM array tasks. Settings: `n_action_steps=10`, K=4 sampled chunks per policy call, stable success over 10 steps, instructions cleaned.

**Question.** Can the policy's own outputs (chunk disagreement, temporal inconsistency, feature drift) tell a failing episode from a succeeding one, once the timestep leak is controlled for?

**Status.** Running. Results will be added here with the output of `scripts/analyze_monitor.py`.

Code added for this run: per-episode logging, the stable-success oracle, the validity gate, a log checker, and the E1 analysis with its timestep-only baseline.

## 2026-11-13: Instruction suffixes explain the 0/20

**Run.** `scripts/hpc/diagnose.sbatch`, three arms of 20 episodes each at `n_action_steps=10`.

| Arm | Variants | Instructions | Success | 95% interval | Seconds per episode |
| --- | --- | --- | --- | --- | --- |
| `obj_raw` | LIBERO-Object, difficulty level 1 | As shipped | 2/20 | 3% to 30% | 18 |
| `obj_clean` | Same 20 variants | Suffix removed | 15/20 | 53% to 89% | 13 |
| `long_clean` | The 20 LIBERO-10 calibration variants | Suffix removed | 4/20 | 8% to 42% | 26 |

**Why this run.** LIBERO-Object is the suite this checkpoint is strongest on, so near-zero success there would point to a setup problem rather than a weak policy.

**Finding.** LIBERO-plus builds most instructions from the task's file name and leaves the perturbation suffix in, so the policy reads text like "... table 1" or "... view 0 0 100 0 0 initstate 441". On the same variants, removing the suffix raised success from 2/20 to 15/20. The long-horizon LIBERO-10 tasks stay much harder even with clean instructions.

**What changed.** All runs now go through `scripts/hpc/run_eval.py`, which cleans instructions by default and records `clean_language` in every episode row. `--raw-language` restores the shipped text.

**Caveat.** 20 episodes per arm. The direction is clear, but the size of the effect is not pinned down.

## 2026-11-13: Calibration scores 0/20

**Run.** `scripts/hpc/calibrate.sbatch`: the same 20 LIBERO-10 loop-pool variants at three re-planning rates, with instructions as shipped.

| `n_action_steps` | Success | 95% interval | Seconds per episode |
| --- | --- | --- | --- |
| 10 | 0/20 | 0% to 16% | 27 |
| 50 | 0/20 | 0% to 16% | 16 |
| 1 | 0/20 | 0% to 16% | 149 |

**Finding.** Zero successes at every setting was treated as a likely bug, not a result, and led to the diagnostic above. The timings were kept: re-planning every step costs about five to nine times more than re-planning every 10 or 50 steps.

## 2026-11-13: Sealed exam built

`scripts/build_exam.py` with LIBERO-10, difficulty level 5 held out, seed 0.

| Tier A | Tier B | Tier C | Validation | Loop pool |
| --- | --- | --- | --- | --- |
| 300 | 247 | 300 | 150 | 665 |

SHA-256 of the manifest: `1c1c2fe55833abbeaf4d506dbb1abc87635fd55cd0ece849d0a7ef7f22c95e63`. The manifest and its hash were committed before any loop round and will not be rebuilt.

## Smoke test

`scripts/hpc/smoke.sbatch` ran one SmolVLA episode in LIBERO-plus on a GPU compute node with no internet access. End to end, including model loading, it took 165 s at `n_action_steps=1`. This confirmed headless rendering, the offline cache and the asset pack.
