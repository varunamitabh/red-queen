# Implementation

How the code is organised, what each part does, and where the build differs from [DESIGN.md](DESIGN.md). This page is kept up to date as parts are added.

## Contents

1. [How a run flows through the code](#how-a-run-flows-through-the-code)
2. [The library](#the-library)
3. [Scripts](#scripts)
4. [Episode log format](#episode-log-format)
5. [Object map](#object-map)
6. [Start map](#start-map)
7. [Evaluation protocol](#evaluation-protocol)
8. [Cluster environment](#cluster-environment)
9. [Tests](#tests)
10. [Differences from the design](#differences-from-the-design)
11. [Not built yet](#not-built-yet)

## How a run flows through the code

```mermaid
flowchart TD
    C[configs/task_classification.json<br/>LIBERO-plus metadata] --> B[scripts/build_exam.py]
    B --> E[configs/exam_manifest.json<br/>+ SHA-256, built once]
    E --> S[scripts/sample_ids.py<br/>loop pool or validation only]
    E --> Sp[redqueen/splits.py<br/>open splits only]
    Sp --> Ad[redqueen/adversary.py]
    Ad --> J2[scripts/hpc/search.py<br/>E2 search loop]
    J2 --> R
    S --> J[scripts/hpc/rollout.sbatch]
    J --> R[scripts/hpc/run_eval.py]
    R --> H[redqueen/lerobot_hooks.py<br/>patches LeRobot in-process]
    H --> Rec[redqueen/recorder.py]
    Rec --> L[(episodes/*.npz<br/>episodes.jsonl)]
    L --> K[check_logs.py]
    L --> Sum[summarize_rollouts.py]
    L --> A[analyze_monitor.py: E1]
    L --> At[analyze_time.py: E1, description]
    L --> Mo[scripts/hpc/map_objects.py: T5]
    L --> Ms[scripts/hpc/map_starts.py: T10]
    L --> Al[analyze_lead.py: E1 lead time]
    L --> A0[analyze_e0.py: E0]
    Mo -- object map --> Al
    L --> As[analyze_starts.py: T10]
    Ms -- start map --> As
    L --> A2[analyze_search.py: E2]
    L -. outcomes, adversary arm only .-> Ad
```

1. `build_exam.py` reads the LIBERO-plus task metadata and splits the scenarios into sealed exam tiers, a validation split and a loop pool. It writes the manifest and its hash once and refuses to overwrite them.
2. `sample_ids.py` draws scenario indices from the loop pool or the validation split. It cannot reach the sealed tiers. Draws are spread round-robin over (family, level) cells so even a small sample covers every in-loop family, and they can be split into shards for SLURM job arrays.
3. `rollout.sbatch` leaves the two scenarios with defective instruction text out of the draw, runs `run_eval.py` on one shard with a fixed `--seed`, then `check_logs.py` on it; a failed check fails the job.
4. `run_eval.py` applies the project's protocol to LeRobot's `lerobot-eval` in the same Python process: it cleans instructions, installs the logging hooks, forces settings the hooks depend on, then hands control to `lerobot-eval`.
5. The hooks feed every step and every policy call to `EpisodeRecorder`, which applies the oracle and writes one compressed `.npz` per episode plus a row in `episodes.jsonl`.
6. The analysis scripts read those files. They run on any machine with numpy; no simulator is needed.

## The library

Everything in `redqueen/` is plain numpy and unit-tested on a laptop, except `lerobot_hooks.py`, which imports LeRobot and runs only on the cluster.

### Scenarios and the sealed exam

`scenarios.py` loads LIBERO-plus's `task_classification.json`. In LIBERO-plus every registered task is already one perturbed variant, so a `Scenario` is identified by (suite, task id) and carries its perturbation family and difficulty level. A `Cell` is (suite, family, level). The metadata numbers tasks from 1, while LeRobot's `--env.task_ids` counts from 0; `Scenario.registry_index` does the conversion.

`exam.py` builds the manifest:

| Split | Contents | Size (LIBERO-10) |
| --- | --- | --- |
| Tier A | Held-out variants from cells the loop sees | 300 |
| Tier B | Difficulty level 5 within in-loop families, which the loop never sees | 247 (all that exist) |
| Tier C | Camera viewpoint and background texture families, which the loop never touches | 300 |
| Validation | For choosing checkpoints, never for scoring | 150 |
| Loop pool | Everything the adversary and the learner may use | 665 |

Samples are drawn round-robin across cells so no single cell dominates a tier. The manifest is hashed with SHA-256 over its canonical JSON. `assert_no_leak` raises if any scenario the loop is about to use belongs to a sealed tier or falls outside the loop pool and validation split. `ExamLedger` is an append-only log of every time the exam is scored, so the number of exam queries can be reported.

### Adversary

`adversary.py` has two samplers with the same interface: `propose(n)` returns the next n scenarios, without replacement, and `update(key, valid, failed)` records an outcome.

- `UniformSampler` picks each open cell with equal probability. It is the baseline for E2.
- `ThompsonAdversary` keeps a Beta distribution per cell over the chance of a valid failure, samples from each, and picks the highest. An invalid scenario counts the same as a success, so the adversary gains nothing by drifting toward broken scenes and stops spending budget on them.

Three properties are pinned down by tests that simulate the loop against a fake oracle, so the claim E2 makes can be checked without a GPU: when one cell is much harder than the rest the adversary finds substantially more failures than uniform sampling; when every cell is equally hard the two arms come out level, which is the control that keeps a positive lift meaningful; and a cell that is always rejected by the validity gate does not attract the budget.

### The E2 search loop

`scripts/hpc/search.py` runs both arms in one process over the same loop pool and the same per-arm budget. Rounds alternate between the arms rather than running one arm to completion, so a job that hits the time limit still leaves the comparison balanced. Only the adversary is given outcomes; uniform sampling ignores them, which is what makes it the budget-matched control.

Each round calls `lerobot-eval` in-process for that arm's batch, then reads the new rows from that arm's `episodes.jsonl` and feeds `(valid, failed)` back to its sampler. Outcomes are matched to scenarios by `(suite, registry index)`, never by position in the batch. `redqueen/search_checks.py` holds two checks that need no LeRobot. `match_round_rows` requires the rows a round collected to equal its batch exactly, as a multiset of `(suite, registry index)` (the logged `task_index` is the 0-based registry index, `Scenario.registry_index`); a missing, extra, duplicated or other-suite row stops the run with the difference named, because a mis-attributed or lost outcome would quietly corrupt the adversary's posterior, which is worse than a dead job. `refuse_existing_runs` stops `search.py` at start-up if an arm directory under `--out` already holds an `episodes.jsonl`: the recorder appends to it and restarts its `.npz` counter at 0, so old rows would be read as this run's outcomes and old files could be overwritten (I7). `search.sbatch` also avoids a finished run's directory, by a `meta.json` test; the two guards are independent. The policy is rebuilt once per round per arm, about 40 s, so batches are kept large enough that this stays a few percent of the round.

Scenarios come from `redqueen/splits.py`, which can only load the loop pool and the validation split. Naming a sealed tier raises.

Both arms' pool leaves out the two LIBERO-10 scenarios whose instruction text is defective upstream, task ids 1401 and 1292 (registry indices 1400 and 1291), and `search.py` prints each with the reason. They are named once, as `splits.DEFECTIVE`, keyed by `suite/task id`. `splits.drop_defective` runs on the suite's pool before `--levels` and `--families`, so a filter that leaves them out is not an error, while one of them missing from the unfiltered loop pool stops the run. The validation split holds neither. The manifest and the splits are unchanged, and other scripts still load both ids, except `language_ids.py`, which skips them.

`--seed` seeds the two samplers. `--eval-seed` (default 1000) is passed as `--seed` to every `lerobot-eval` call, in both arms and every round. `meta.json` records both, and each episode row also records its round's LeRobot argument string (`lerobot_args`, without `--output_dir`).

`scripts/analyze_search.py` prints, after the arm table, the lift and the curve:

- invalid episodes per arm by reason (one episode can have several);
- per family and arm: episodes, budget share, valid episodes, valid failures and the failure rate with its Wilson interval. The share is over all the arm's episodes, invalid ones included, since they spend budget; the rate is over valid ones. Rows not in the registry form an `unmatched` group, so the shares add up;
- the failure rate outside Language Instructions, labelled a diagnostic and not a fair test, without the unmatched rows;
- with both an `adversary` and a `uniform` arm, the lift ceiling (1 / uniform failure rate) and one `VERDICT:` line, by the rule of PLAN T3 step 3.3, first match wins: fewer than 180 valid episodes in either arm, a pipeline check; uniform failure rate at least 95%, saturated; lift interval entirely above 1, the adversary finds failures faster, with each arm's budget shares, and "it finds the Language weakness" if its Language share is above uniform's; entirely below 1, unexpected; otherwise inconclusive. With no uniform failure the lift is undefined and the line says inconclusive. Without both arms it prints `no verdict` instead.

`analyze_search.py` exits 0 whatever the verdict, so a verdict never fails `search.sbatch`. The job fails if `search.py` fails (the checks and the analysis are then skipped), or if the analysis or a log check fails. The interval treats episodes as independent, although the adversary adapts and the arms share scenarios.

### Oracle and validity gate

`oracle.py` holds the ground truth, kept apart from anything the policy or monitor sees.

- `StableSuccess` feeds on the raw goal predicate step by step and reports success only once the predicate has held for `hold` consecutive steps (10 by default). LIBERO's own check ends the episode on the first true frame, which rewards knocking an object through the goal region.
- `check_validity` marks a scenario invalid if it was already solved before the policy acted, if the simulator state is non-finite or out of range, or if the simulator crashed. Invalid episodes are excluded from success rates and monitor metrics and score zero for the adversary.
- `irrecoverable_step` (D-12) gives the first step at which any goal object's logged height (body origin) is more than 10 cm below the top of its table; exactly 10 cm is not enough. `back_above` finds an object that went below that line and returned, which would show the rule to be wrong. It is used for lead time only and changes no success.
- `lifts` finds every run of at least 10 steps in which an object is 3 cm or more above its height at step 0 (the first logged step), and `recoveries` the gap between each lift of an object and its next one. Description only.

- The start-scene rules of D-14, fixed before anyone ran them on E1 or E2. Rows are 0-based and row 0 is after the first action. `dropped_at_start`: an object's highest point in rows 0 to 9 is more than 5 cm above its lowest in rows 0 to 19. `moved_by_reset`: row 0 is more than 5 cm sideways from the stored position. `off_its_table`: more than 5 cm below the table top at row 19. `arm_start`: "stored" or "reset", the arm pose row 0 is nearer, judged only if the two poses are at least 3 times as far apart as row 0 is from the nearer one, else "cannot tell" (identical poses included). `robot_label`: the label is "false" if at least 95% of the judged start in the stored pose, "holds" if at least 95% start in the reset pose, else "not settled", as with fewer than 150 judged. They judge the scene, not the policy, and change no success.

The rules in the last three bullets read object positions or arm angles from the logged simulator state, so no monitor score may use them. They expect finite values: `analyze_lead.py` and `analyze_starts.py` check that when they read them.

### Logging

`recorder.py` (`EpisodeRecorder`) collects one episode at a time: the sampled action chunks and VLM features from each policy call, and the action, simulator state and raw predicate from each step. When the episode ends it applies the oracle and writes the files described in [Episode log format](#episode-log-format).

`lerobot_hooks.py` connects the recorder to LeRobot by patching two classes in memory:

- `LiberoEnv.reset` and `LiberoEnv.step` start an episode record, log each step, and replace LIBERO's first-frame success with stable success. The original flag is kept in `info["raw_success"]`. Holding a success for ten steps means the episode has to outlive the frame the predicate first fires on, and LIBERO reports that frame as `done`; the patch therefore terminates on stable success, or on a `done` that does not coincide with the predicate, and never on the predicate itself. It reads the flag `LiberoEnv` already computed rather than evaluating the predicate again — whether suppressing or repeating that evaluation changes the success rate is untested (RESULTS 2026-12-22, correction). A revision that resets inside `step` (lerobot#4152) would destroy the state the hold measures, so it raises instead.
- The row's `init_state_id` is the stored start state that episode's reset used. LeRobot takes its counter modulo the number of states and advances it after, so the hooks read the counter before calling `reset`; an env holding no states raises. An extra reset therefore shows as a skipped number.
- SmolVLA's `VLAFlowMatching.sample_actions` draws K action chunks per call from K different noise samples in one batched forward pass. Sample 0 is executed, so the robot behaves exactly as in a normal rollout; all K go to the log for the disagreement score. The mean-pooled VLM prefix features are captured by wrapping `SmolVLMWithExpertModel.forward` itself: `sample_actions` calls `forward` directly, so a forward hook would never fire. A policy call with no captured feature raises.

- The same two patches time the policy, which step counts leave out because the simulator stands still while it computes. `think_s` for a step is the monotonic time from the previous return to this call. After a step the clock is read as soon as LeRobot's own `step` returns, so the hooks' per-step logging (state read, recorder) counts in the next step's `think_s`, together with the policy, the K samples and LeRobot's loop (any video rendering there included). After a reset it is read at the end of the patched `reset`, so the reset, the hooks' work there and the write of the previous episode are not counted. Nor is the time inside the environment step. `reset` also puts on the row the control frequency, read as an attribute from `LiberoEnv._env.env.control_freq` (no call on the simulator; anything but a positive number raises, and no 20 Hz is assumed), and the GPU name (`torch.cuda.get_device_name()`, or `cpu` when torch sees no CUDA device; it is not read off the policy's tensors). The attribute path is unverified until a cluster run. These reads are in every hooked job, T1, T2 and E2 included.

The hooks assume one environment at a time and synchronous environments. `run_eval.py` enforces both. `install()` patches once per process; a second call only switches the recorder, and one with a different `k_samples` raises instead of keeping the first value.

### Original tasks (E0)

`originals.py` holds the 40 original LIBERO task names in stock LIBERO's order. LIBERO-plus ships their `.bddl` and `.pruned_init` files but registers only variants. `register_original_tasks(suite)` (`run_eval.py --original-tasks`, the suite read from `--env.task=`) replaces, in this process only, `task_maps[suite]` with the 10 originals and every entry of `task_order_dict[suite]` with stock order, then builds the suite's benchmark and raises unless it lists exactly those names. It first checks all 20 files and raises naming the missing ones, changing nothing. The instruction comes from the file name (`clean_instruction`, which leaves all 40 as stock LIBERO words them). The names are written out because the task folder also holds `<name> copy.bddl` files. LIBERO-plus's own `get_task_init_states` is not used: LeRobot reads the start states itself (read in its source at `e581c1d`; run on the cluster in CLUSTER CHECK T6/6.4, 2026-12-28).

Original task i and variant i of a suite are different scenarios with the same `(suite, index)`. `refuse_original_tasks` stops any script that looks rows up as variants: `summarize_rollouts.py`, `analyze_search.py`, `analyze_monitor.py`, `analyze_time.py`, `analyze_lead.py`, `analyze_starts.py`, `map_objects.py`, `map_starts.py` (those six through `read_rows`), `compare_hooks.py`, `compare_language.py` (through `pairing.logged_rows`) and `search.py` (through `match_round_rows`). Rows without `original_tasks` are variants.

`analyze_e0.py <$RQ_OUT/e0/tag>` judges E0 (PLAN T6, D-13) and reads only the eight `<arm>/<suite>/episodes.jsonl`, with a reader of its own; other `episodes.jsonl` under the directory are named and not read.

- **Rule 1 first.** It prints `NO VERDICT`, no rate at all, and exits 1 if, in either arm (arm R is not judged, but the rule names no arm): a log is missing or has an unreadable line; an episode crashed (an invalid reason starting `crashed:`, which the recorder writes when `LiberoEnv.step` raises; D-13); a task lacks, repeats or has an extra start state (0 to 9 in arm P, 0 to 29 in arm R); a row lacks a judged field, is not an original-tasks row, or records another `experiment`, cleaning, K, hold, seed, `n_action_steps` or `lerobot_args` than `e0.sbatch`'s; a task name or instruction is not the original task's at its index; a row names another suite or a task index outside 0 to 9, or contradicts itself (stable success without `first_success_step`, `valid` against `invalid_reasons`); or a valid episode ended before the step limit without stable success, or has another number of policy calls than `ceil(steps / n_action_steps)`. A row over the step limit (`analyze_monitor.SUITE_MAX_STEPS`: 280, 280, 300, 520) fails too. The reasons are summed up per log, not listed row by row: a wrong setting with the number of rows and the first wrong value; other `lerobot_args` once per distinct string; missing, extra and crashed episodes with their number and the first 5; and of the other wrong rows their number and the first one's reason. A log whose rows lack a field, or are not all original-tasks rows, is reported for that alone.
- **Judged number:** arm P's first-frame success (`first_success_step` not null, step 0 included), the equal-weight mean of the four suites' rates, compared with 77.3% and 62.5% as exact fractions. Episodes invalid for any reason but a crash are counted with reasons and stay in it (published numbers drop none). Every suite or task rate, published-table row and under-the-user-report list that holds one says `all episodes, invalid included`. Each mean of an arm that has one, and each suite and task rate that holds one, is printed without them too; that mean has its own interval by the same method, or says there is none if a task has no valid episode.
- **Interval:** `stats.suite_mean_task_ci`. If it holds values on both sides of 77.3% or 62.5%, the output says the verdict is not settled by the run.
- **GPU types (warning only):** the report lists, per arm and suite, how many rows ran on each `gpu` value, and warns if the run has more than one type, naming the arms and suites each ran. A row whose `gpu` is missing, empty, not a string or `cpu` (what the hooks write when torch sees no CUDA device) is counted as `not recorded`, named in a warning of its own and taken to match no type. Neither warning touches rule 1, the verdict or the exit status (`gpu` is not among the judged fields). Under `NO VERDICT` the list is not printed.
- **Also printed:** first-frame and stable success per arm, suite and task with Wilson intervals; our first-frame rates under PLAN's published table; the suites more than 20 points under the user report; the four tasks whose start states settle differently from MuJoCo 3.4.0 on (Spatial 5; LIBERO-10 0, 1, 7), which stay in the mean; and arm P against arm R on the 400 shared starts, matched by `(suite, task, start state)`, with pairs that have an invalid side dropped and counted (`pairing.paired_lines`, so its interval resamples pairs).

The `.npz` logs are not read: a verdict holds only if `check_logs.py` passes on all eight run directories.

### Monitor

`monitor.py` and `scores.py` compute failure scores from the policy's own outputs only. None of them sees the reward, the goal predicate or the simulator state, and none is ever used as a training signal.

| Score | What it measures |
| --- | --- |
| `disagreement` | Variance across the K chunks sampled for the same observation. High means the policy is unsure what to do. |
| `inconsistency` | Mean distance between consecutive chunks on the steps both of them predicted. High means the plan keeps changing. |
| `feature_drift` | Distance of the pooled VLM features from their value at the first call, relative to its size. |
| `timestep` (baseline) | Elapsed steps divided by the suite's step limit. It knows nothing about the robot and exists to expose the fixed-horizon leak. |

The policy is queried once every `n_action_steps` steps, so each call's score is held constant until the next call, which is what a monitor watching the robot would see. The alarm statistic at step t is the running maximum up to t, so it uses only the past.

Two ways of scoring a detector are implemented side by side:

- `episode_auroc` (naive): AUROC of each episode's final score. Failed episodes run to the time limit, so this rewards anything correlated with time.
- Time-matched (controlled): `analyze_monitor.py` takes, at a fixed step t, the running maximum through t of each episode still running at t (`monitor.values_at`) and the AUROC among those, printing `--` when fewer than 4 are running. Every episode compared has seen the same number of steps, so the timestep baseline scores exactly 0.5.

The timestep baseline is divided by the suite's step limit, not by the episode's own length. Dividing by the episode's own length would end every episode at 1.0 and hide the leak the baseline is there to show.

`analyze_monitor.py` prints two further baselines beside it, neither of which is ever given a verdict:

| Baseline | What it is |
| --- | --- |
| `family` | The failure rate of the episode's perturbation family among the valid episodes of this same log. It is in-sample, which flatters it. LIBERO-10 logs only. |
| `action_norm` | DESIGN E1's action-norm heuristic (`scores.action_norm`): the L2 norm of the whole action sent to the simulator at each step, the policy's own output as executed. Higher counts as failure. Its running maximum is taken like any score's. |

AUPRC (`stats.average_precision`, failures positive, tied scores entering together) is printed for every score and baseline, naive and time-matched, beside the failure rate, which is what a random score gets. AUROC and AUPRC columns with fewer than 4 episodes running, and anything a one-outcome log leaves undefined, read `--`.

### E1's headline and verdict (D-11)

The headline is each score's AUROC within a perturbation family and base task, at matched elapsed time, averaged over these strata by their success-failure pairs (ties count half; `stats.stratum_counts`). The clock, the family and the task are the same inside a stratum, so knowing any of them scores 0.5. It covers only strata with both outcomes, so only tasks the policy sometimes solves; the tasks with no pairs are listed. LIBERO-10 logs only.

- **Score at step t:** the running maximum through t (steps 0 to t), over the valid episodes longer than t.
- **Matched time:** the latest of steps 50, 100, 150, 200 and 300 at which at least 90% of the valid successes are still running. It reads lengths and outcomes, never a score, and `--at` does not change it. If there is none, there is no headline and no verdict, and the output says why. The headline at the other steps is printed as secondary, without p.
- **p:** `stats.stratified_permutation_p`, two-sided about 0.5. Outcomes are shuffled within strata only, 20,000 times with seed 0, the same shuffles for every score; p = (1 + shuffles at least as far from 0.5) / 20,001. The comparison is in whole numbers (twice the concordant pairs), so ties between shuffles are exact. A headline of exactly 0.5 has p = 1.
- **Beside it:** a 95% interval that resamples whole base tasks (description only), the same average with family alone as the stratum (the first rule's headline, a diagnostic), and the AUROC within each family with its `n`.
- **Verdict (PLAN T4 4.4), the first case that applies:** fewer than 597 valid episodes is a pipeline check; fewer than 60 successes, or successes in fewer than 6 base tasks, is too few to judge; otherwise each of the three scores is judged at p < 0.05 / 3: above 0.5 it predicts failure (with the number of tasks that contribute), below 0.5 it is reported as reversed, and otherwise it is inconclusive. Every verdict exits 0.

`conformal.py` sets the alarm threshold from successful calibration episodes using split conformal prediction, so a new successful episode raises a false alarm with probability at most alpha. It also defines lead time against the step where failure became irrecoverable, never against episode end (see [Lead time and recovery time](#lead-time-and-recovery-time)).

`analyze_monitor.py` uses it held out (D-10): no episode is judged by a threshold fitted on it. An episode's score is the maximum of its running score, and it alarms at the first step above the threshold (a tie does not alarm). Two rows are reported:

- **unseen task:** each base task's threshold is fitted on the successful episodes of the other base tasks. Unseen tasks are not exchangeable with seen ones, so alpha is a target here and the false-alarm rate is a measurement.
- **seen task:** episodes are dealt into 10 seeded folds (seed 0), successes and failures each spread evenly over the folds, overall and within every base task, and each fold's threshold is fitted on the successes of the other nine.

A threshold needs at least 9 calibration successes at alpha 0.1. With fewer, the episodes it would judge are left out of both rates and counted as not judged. The base task comes from `language.base_task` on the name, and the family from `(suite, registry index)`; the logged instruction is not used, because Language variants reword it.

### Statistics

`suite_mean_task_ci` (E0) is the 95% percentile interval of the equal-weight mean of the four suite rates: each of 10000 draws (seed 0) resamples every suite's 10 tasks, with replacement, from that suite alone.

`stats.py` holds what every results table uses: Wilson score intervals for rates, the exact McNemar test for paired comparisons on the same scenarios, AUROC and average precision with tie handling, the stratified AUROC with its within-stratum permutation test, a bootstrap interval for adversary lift, and `task_bootstrap_ci`, a 95% percentile interval for a rate (or a pair-weighted AUROC) that resamples whole tasks. A draw holding no episode of the class (no success, no failure, or no pair) is left out and counted; with fewer than two tasks holding one there is no interval.

### Helpers

- `language.py`: `clean_instruction` removes the file-name suffix LIBERO-plus leaves in most instructions (for example `table 1` or `view 0 0 100 0 0 initstate 441`). Variants in the language family take their text from the task definition and are left alone by default. With `original_language` (`run_eval.py --original-language`) `rewrite_libero_tasks` gives them their base task's instruction instead: `base_instruction` cuts the task name at `_language_` and cleans what is left, and raises if that is not plain lowercase words, or if the registry holds no Language variant at all. `base_task` gives the base task of any LIBERO-10 variant, Language or not, from its name (the same two functions), and raises on a name that does not come out as plain words. Over the 665 loop-pool names it gives 10 tasks.
- `pairing.py`: what the two paired comparisons (T1, T2) share: reading `episodes.jsonl` rows keyed by `(suite, registry index)`, the check that each arm ran exactly the saved ids once, the rate line with its Wilson interval, and the paired counts, exact McNemar and bootstrap interval.
- `assets.py`: extracts the LIBERO-plus asset pack wherever its folders sit inside the zip, with a path-traversal check and a sentinel file to confirm success.

### Failure type, overdue and elapsed time (description only)

`analyze_time.py` reports three things beside the E1 result. None of them enters a verdict or a monitor score, and none is a lead time. Steps are 0-based.

- **Stalled:** a failure with at least 50 steps in a row where the norm of the first three action values is at most 0.1; other failures are active. This is the arm translation the policy commanded, not whether the arm moved (that the first three values are the translation command is LIBERO's controller layout, not checked on the laptop). The same stretch is counted on successes, and the share of still steps is shown per episode for both outcomes.
- **Overdue:** step 350 is the first overdue step, one cut-off for every task, fixed from T1 and T3. A success came later if it was not stable by step 349. For each held-out alarm of D-10, the timestep baseline included, a failure is warned if its first alarm is at step 349 or earlier, with 350 minus that step left. Shares are of judged failures; late alarms, no alarm, not judged, and false alarms before step 350 on successes are shown beside them.
- **Elapsed time:** steps / `control_freq`, plus `think_s` of the policy-call steps (`chunk_step`). Such a `think_s` is the whole gap before the step, so it includes one step's worth of harness work; `think_s` of the other steps is reported apart as harness overhead. The scene is assumed to stay put while the policy computes, and K=4 includes the monitor's extra samples. Time to success is over successes only, to the step where success became stable; success within 20, 30, 40 and 60 s (at most that long) is over all valid episodes. All of it is split by GPU, K and control frequency.

### Lead time and recovery time

`analyze_lead.py` takes a finished LIBERO-10 log and the object map `map_objects.py` wrote for it. Both are only read. Steps are 0-based.

- **Alarms:** `analyze_monitor.py`'s held-out alarms at alpha 0.1, computed on every valid episode, so they are E1's. Episodes left out below stay in the threshold fit.
- **Join:** each episode takes the map row of its `(suite, task_index)`; the task names and state widths must agree. Map rows with no valid episode in the log are counted and named, and not analysed.
- **Left out:** a scenario with any goal object `off_at_start` is in no lead-time or recovery figure, false alarms included. The count is always printed, with each one named.
- **Lead time:** the irrecoverable step (`oracle.irrecoverable_step`) minus the first-alarm step (`conformal.lead_time`). The alarm at step t precedes action t and `state[t]` follows it, so a lead of 0 or less is too late.
- **What is printed, the first case that applies (PLAN 5.5):** (1) if any episode has an object back above the line after going below it, or succeeded although the rule fired, those episodes are listed and no lead-time figure is printed; (2) with fewer than 30 failures that have an irrecoverable step, their count only; (3) otherwise, for the unseen-task and then the seen-task row, for each score and the timestep baseline: of those failures, the share warned before the step, warned too late, never warned and not judged (no threshold), each with a Wilson interval; the median and range of the lead if at least 10 were warned; and the false alarms over the judged successes. In cases 2 and 3 the failures with an irrecoverable step are also counted by family and by base task, with the median and range of that step. There is no pass mark.
- **Recovery (description only), printed in every case:** per outcome, the share of episodes with a recovery, recoveries per episode (mean and range) and their median length and range, in steps. A recovery belongs to one object. For successes, also the share of all steps to stable success that lie inside a recovery, pooled over the episodes; a step inside two objects' recoveries counts once. That share has no interval: it is a pooled share of steps, not a rate over episodes, and the steps of an episode are not independent trials, so a Wilson interval over them would be far too narrow.

It exits non-zero before any output on everything `analyze_monitor.py`'s loading stops on, a log with no valid episode or not all `libero_10`, a scenario twice in the map, a map object without `off_at_start` (true or false) or with a non-finite `table_top`, a logged scenario missing from the map, another task name or state width than the map's, a log without one state per step, and a non-finite goal object height.

### Start scenes (T10)

`analyze_starts.py <run dir> --map <start map>` asks whether the logged episodes started from the scenes their labels claim (PLAN T10, D-14). The run dir is an E1 log or one arm of an E2 search; the map is [the start map](#start-map), of which `e1_full`'s holds every scenario E2 could draw. Each episode takes the map row of its `(suite, registry index)`; the task name, state width, `init_state_id` and reset seed (`eval_seed`) must agree. LIBERO-10 only. The rules are `redqueen/oracle.py`'s (see [Oracle and validity gate](#oracle-and-validity-gate)). Base tasks are named by the 0-based number of the original LIBERO-10 task (`originals.original_numbers`). Invalid episodes are left out and counted.

What it prints, in order:

- **Sample:** valid and invalid counts, the MuJoCo version of the map run (not proof of the version the episodes ran on, which the log does not record), map rows with no valid episode in the log, and every episode shorter than 20 rows, by name. A short episode is not judged for a drop or for being off the table; "moved" and the arm are read from row 0 and judged as for any other.
- **Instrument check (PLAN 10.3):** how many Language and Light variants of original tasks 0, 1 and 7 are affected. T9 saw `ketchup_1` in the air there under MuJoCo 3.8.1. If an E1 log (rows marked `E1`) holds such variants and none is affected, the whole report is printed, says at the end that the rule, the map or the assumed MuJoCo version is wrong, gives no label verdict, and exits 1.
- **Affected scenarios** (any movable object dropped, whether or not the goal names it): by base task (with the family split) and by family, then each one with its dropped objects and their heights at rows 0 and 19. The drop rule as worded also counts an object raised by more than 5 cm within rows 0 to 9, whatever raised it.
- **Moved by the reset** and **off its table**, each listed apart.
- **Stable success** of affected and unaffected scenarios within each base task, with Wilson intervals. Description only: the groups also differ in family.
- **Arm:** per family, nearest stored, nearest reset and cannot tell, and the min, median and max distance between the two poses (rad). The Robot Initial States reading is given only on the full E1 run, which is a log whose rows, invalid ones included, are all marked `E1` and are exactly the usable loop-pool scenarios (663: the loop pool without `splits.DEFECTIVE`). Any other log gets the counts and the reason. A "not settled" reading lists every Robot scenario with its distances.
- **E1 log:** D-11's headline, interval and p of the three scores, with the timestep baseline beside them, and what E1's verdict code says, for all valid episodes and without the affected ones, by `analyze_monitor.py`'s own functions (`load_run`, `matched_time`, `score_headlines`, `verdict_lines`); the matched time is chosen anew for each set. Description only: D-11's verdict is not replaced. Without the affected scenarios fewer than 597 episodes may remain, and that code then gives no verdict.
- **E2 arm** (rows marked `E2`): affected scenarios and the failures among them, and no lift, since the adversary chose its next batch from those outcomes. The two arms are run one directory at a time.

It exits non-zero before any output on what `analyze_monitor.py`'s loading stops on (for an E2 arm only its row reading, since no score is computed), no valid episode, a suite other than `libero_10`, two E2 arms under the directory, a map that is not a start map, has a scenario twice or a non-finite `table_top`, stored position or arm angle, a logged scenario missing from the map, another task name, state width, `init_state_id` or reset seed, a log without one state per step, and a non-finite object position in rows 0 to 19 or arm angle in row 0. Every other finding exits 0.

## Scripts

### Analysis and sampling (run anywhere)

| Script | Purpose |
| --- | --- |
| `scripts/build_exam.py` | Builds the sealed exam manifest and its hash. Run once, before round 0. |
| `scripts/sample_ids.py` | Prints 0-based task indices for `--env.task_ids` from the loop pool or validation split. Supports cell-balanced draws, shards, and filters by family and level. `--table` prints names instead. It loads the split through `splits.load_split`, so a manifest key the registry lacks stops it; `--suite` samples a suite outside the manifest for diagnostics. `--drop-defective` (off by default, so earlier draws can be repeated) leaves out `splits.DEFECTIVE` before the other filters, lists the dropped ids on stderr, raises if one is missing from the loop pool, and refuses an `--n` above what is left (without it the draw is capped at the pool size). |
| `scripts/check_logs.py` | Checks that a run's logs carry what the monitor needs: K chunks per call that actually differ, VLM features for every call, and a simulator state for every step. Checks every episode under the directory (`--max-episodes N` caps it and says so), each against the `.npz` beside its own `episodes.jsonl`, since arms and shards number their files from 0. Prints each `episodes.jsonl`'s `original_language` values and reports a file that mixes on and off (a row without the field counts as off). For an E2 search log or an E1 rollout log (any row has `experiment` E2 or E1) it also prints the `eval_seed` values and reports a row without one, two different values in one file, and a row whose `lerobot_args` do not hold exactly the one argument `--seed=<eval_seed>`. A search log with neither `eval_seed` nor `lerobot_args` on any row predates both and passes, printed as `not recorded`; nothing tells it from a new log that lost both on every row. Each E2 file is judged on its own, so two arms with different seeds are not reported; E1 shards are pooled by the analysis, so E1 files under the directory with different seeds are reported. Rows of other jobs, and rollout rows written before the `E1` mark, are not asked for `eval_seed`. Exits 1 on any problem, including a missing or unreadable file. A row that records `k_samples` 1 and holds one chunk per call is a timing run: it needs no spread and no VLM features (the hooks capture them only on the K-sample path), passes, and the verdict line counts it as unusable for the monitor; one chunk per call under any other `k_samples` still fails. E1 rows also need a finite, non-negative `think_s` for every step, a positive `control_freq` and a `gpu` name, and their `control_freq` and `gpu` values are printed; logs of the other jobs, which gain these fields too, are not asked for them. A log with any `original_tasks` row (E0) is also failed if it mixes in variant rows; if its rows hold more than one `lerobot_args`; if `lerobot_args` lack `--env.task`, `--eval.n_episodes` or `--policy.n_action_steps` (after any of these three the file's task names, start states and recorded `n_action_steps` are not checked); if a task name is not the original at its index; unless every one of the suite's 10 tasks ran from each start state 0 to n-1 exactly once, n being `--eval.n_episodes` in `lerobot_args`; if a row does not record the `--policy.n_action_steps` given; or if an episode's policy calls are not that many steps apart from step 0. |
| `scripts/summarize_rollouts.py` | Success among valid episodes, by family and level, with Wilson intervals. Also counts episodes that touched success without holding it, and invalid episodes by reason. Rows are matched to scenarios with `splits.by_registry_index`; a valid episode in no family row is counted on its own line (stdout, beside the table). |
| `scripts/analyze_e0.py` | E0: `python scripts/analyze_e0.py $RQ_OUT/e0/<tag>`. The verdict of PLAN T6 and the tables behind it (see [Original tasks](#original-tasks-e0)). |
| `scripts/analyze_starts.py` | T10: `python scripts/analyze_starts.py <run dir> --map <start map>`. The start scenes of an E1 log or one E2 arm by D-14's rules (see [Start scenes](#start-scenes-t10)). Needs numpy only. |
| `scripts/analyze_search.py` | E2. Valid-failure rate per arm with Wilson intervals, the bootstrap lift of the adversary over uniform sampling, cells covered (`cells hit`) and cells with a failure, `raw hits` (valid episodes where the predicate fired at least once), an `unmatched` count of valid episodes not in the registry (kept in the rate, credited to no cell), and the cumulative failure curve by round. Then where the lift comes from, and the verdict (see [The E2 search loop](#the-e2-search-loop)). |
| `scripts/analyze_monitor.py` | E1. Naive and time-matched AUROC and AUPRC for every score and the three baselines, then D-11's headline (see [E1's headline and verdict](#e1s-headline-and-verdict-d-11)), then the held-out conformal alarm of D-10 (see [Monitor](#monitor)), and last the verdict. The alarm runs on the three scores and the timestep baseline: for each, in the unseen-task and seen-task rows, the catch rate over failures and the false alarms over successes, pooled (Wilson and whole-task intervals, median and range of the first-alarm step), then by base task and by family (Wilson, median first-alarm step of the caught failures; the unseen row also shows each task's threshold, and a task or family with episodes not judged shows their counts). A rate with nothing to judge reads `no estimate`. Invalid rows are left out and counted with their reasons. It exits non-zero before any table on: a valid row whose `.npz` is missing beside its own `episodes.jsonl` (all are named and counted), a `(suite, task_index)` that appears twice (invalid rows included), chunks that are not (calls, K≥2, horizon, action dim), features that are not one non-empty vector per call, non-finite chunks, features or actions, a row that does not match the registry or whose name gives another base task, or an unknown suite (no default step limit). A log with no valid episode exits non-zero after the counts. A log with one outcome only is not an error. The family baseline, headline, verdict and held-out alarm are printed only for a log whose valid rows are all `libero_10`; otherwise a line says why not. |
| `scripts/analyze_lead.py` | E1 and T5: `python scripts/analyze_lead.py <run dir> --map <map file>`. Lead time against D-12's irrecoverable step and recovery time (see [Lead time and recovery time](#lead-time-and-recovery-time)). Needs numpy only. |
| `scripts/analyze_time.py` | E1, description only (see [Failure type, overdue and elapsed time](#failure-type-overdue-and-elapsed-time-description-only)). A script of its own because `analyze_monitor.py` refuses a K=1 log and the time table has to run on one; the held-out alarms are imported from `analyze_monitor.py`, at alpha 0.1. No warning time on a log with any K=1 episode or other than all `libero_10`, and no elapsed time if any valid episode lacks `think_s`, `control_freq` or `gpu`; each is said in place of the table, and the other tables are printed. Invalid rows are left out and counted. It exits non-zero before any table on: no valid episode, a missing `.npz`, a scenario that appears twice (so a search run is analysed one arm directory at a time), non-finite or wrongly shaped actions, no policy call, a `think_s` that is not one finite, non-negative time per step, and, where it computes alarms, everything `analyze_monitor.py` stops on. |
| `scripts/compare_hooks.py` | T1. Pairs the two arms of a `hook_check.sbatch` run by `(suite, registry index)`: hooked "touched" is a row with a `first_success_step`, unhooked is `per_task[].metrics.successes` in `eval_info.json` (exactly one episode per task). Each arm must hold the saved `ids.json` list exactly, or it exits non-zero naming the missing, extra or repeated ids. Pairs whose hooked episode is invalid are dropped and counted by reason. Prints the run record, one line per pair, touched per arm with Wilson intervals, the four paired counts, exact McNemar, the paired difference (hooked minus unhooked) with a percentile bootstrap interval (10000 resamples, seed 0), stable success in the hooked arm, the disagreeing ids, and the branch of the PLAN T1/1.3 rule. The 5-per-100 threshold scales with the valid pairs; under 90 valid pairs it says pipeline check, not a verdict. |
| `scripts/language_ids.py` | T2. Draws `--n` Language Instructions variants of LIBERO-10 from the loop pool, `--n`/10 from each of the 10 base tasks, and prints their 0-based indices. `--n` must be a positive multiple of 10, and a base task with too few ids raises. Task ids 1401 and 1292 (1-based, as in the classification file; registry indices 1400 and 1291) are never drawn: LIBERO-plus's text for them is defective (`splits.DEFECTIVE`). |
| `scripts/compare_language.py` | T2. Pairs the `reworded` and `original` arms of a `language_check.sbatch` run by `(suite, registry index)`. It stops, comparing nothing, if an arm did not run exactly the saved ids, a pair's `task_name` or `init_state_id` differ, the two instructions of any pair are equal, an original row is not its base task's instruction, a row's `original_language` does not match its arm, or `k_samples`, `stable_steps`, `clean_language` or `lerobot_args` differ between rows. It prints one entry per pair with both instructions, then stable success (the measure) and touched per arm with Wilson intervals, the four paired counts, exact McNemar and the paired difference (original minus reworded) with its bootstrap interval, the per-base-task table, invalid pairs by reason (a pair is dropped if either episode is invalid), and the branch of the PLAN T2/2.3 rule; under 54 valid pairs it says pipeline check, not a verdict. |

### Cluster (`scripts/hpc/`)

| Script | Purpose |
| --- | --- |
| `env.sh` | Sourced by every shell and job. Points the environment, source checkouts, outputs and all caches at `$RQ_ROOT`, and switches Hugging Face to offline mode inside jobs. |
| `setup_login.sh` | One-time setup on a login node: conda environment, LeRobot, LIBERO-plus at a pinned commit, LIBERO's config file, and a record of installed versions. |
| `download.sh`, `download.py` | Downloads the policy checkpoint, its VLM backbone and the LIBERO-plus assets for offline use. `--with-train-data` also fetches the fine-tuning datasets. |
| `render_check.py` | Confirms MuJoCo renders headless and PyTorch sees the GPU. |
| `smoke.sbatch` | Rendering check (EGL, falling back to OSMesa), asset check, and one full offline episode with its wall time. |
| `calibrate.sbatch` | The same 20 loop-pool variants at several re-planning rates, for seconds per episode and baseline success. |
| `diagnose.sbatch` | The instruction-suffix diagnostic described in [RESULTS.md](RESULTS.md). Only the `obj_raw` arm passes `--raw-language`; the other two arms use `run_eval.py`'s default cleaning. |
| `e0.sbatch` | E0 (PLAN T6). Submitted with `--array=0-7`: tasks 0 to 3 are arm P (`n_action_steps` 1, 10 episodes per task), 4 to 7 arm R (`n_action_steps` 10, 30 episodes), each over `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, on the original tasks, K=4, stable steps 10, seed 1000, `experiment` E0. Settings by environment variable: `N` (episodes per task, replacing both counts; the trial uses 2) and `TAG` (default `e0`, or `e0_n$N`). Writes `$RQ_OUT/e0/$TAG/<P or R>/<suite>/` with `run.txt`, `eval.log` and the logs, refuses to start if that directory exists, even empty, and runs `check_logs.py` on it; a failed check fails the job. |
| `rollout.sbatch` | Logged rollouts over a SLURM job array; its rows are marked `experiment` E1. Settings by environment variable: `NSHARDS` (shards in the whole run; required for an array job, 1 without one; `SLURM_ARRAY_TASK_COUNT` is not used, so one shard can be resubmitted alone), `SPLIT`, `N` (over all shards, or `all`), `SEED` (which ids), `EVAL_SEED` (`lerobot-eval --seed`, default 1000), `NAS` (n_action_steps), `K` (chunks per call), `TAG`; the hold is fixed at 10. The draw uses `--drop-defective`. Array task i writes `$RQ_OUT/rollouts/$TAG/shard<i>/` with `ids.json`, `variants.tsv`, `run.txt` (directories, commits, settings) and the logs, and refuses to start if that directory exists, even empty. A shard index outside `NSHARDS`, a non-array job with `NSHARDS` above 1 and an empty shard stop it before the directory is made. Nothing compares the settings of the shards of one `TAG`, apart from `check_logs.py` on the `TAG` directory comparing their eval seeds. |
| `hook_check.sbatch` | T1. The same loop-pool ids run twice, without hooks and then with them (K=4, stable steps 10), with identical `lerobot-eval` flags (`n_action_steps` 10, batch size 1, one `--seed`). The ids are drawn once into `ids.json`, and `run.txt` records the directory the job ran in (physical path), the commit, the LeRobot commit and both seeds. Settings by environment variable: `N` (default 100), `SAMPLE_SEED` (which ids, default 1), `EVAL_SEED` (rollout seed, default 1000), `TAG`; the rest of the protocol is fixed in the script. Writes to `$RQ_OUT/hook_check/$TAG` (with a timestamp appended if that exists). A failed arm stops the job; after both arms it runs `check_logs.py` on the hooked one and then `compare_hooks.py`, and exits non-zero if either failed. |
| `language_check.sbatch` | T2. The same Language variants run twice, both hooked (K=4, stable steps 10, `n_action_steps` 10, batch size 1, one `--seed`): arm `reworded` with the default protocol, arm `original` with `--original-language` added. The ids are drawn once, before the run directory is made, and saved in `ids.json`; `run.txt` records the directory, commits and seeds. Settings by environment variable: `N` (scenarios per arm, default 60), `SAMPLE_SEED` (default 1), `EVAL_SEED` (default 1000), `TAG`. Writes to `$RQ_OUT/language_check/$TAG` (with a timestamp appended if that exists). A failed arm stops the job; after both arms it runs `check_logs.py` on each and then `compare_language.py`, and exits non-zero if any failed. |
| `map_objects.py` | T5. Run by hand on a cluster node, without a policy or a GPU: `python scripts/hpc/map_objects.py <rollout dir> --out <map file>`. For every valid episode under the directory it builds the scenario's environment once, without rendering, from the task file of the suite's task at the logged 0-based index (another task name there stops it), and finds where each goal object sits in the logged `state` (see [Object map](#object-map)). It proves the map by replaying logged states in the simulator. It flags each goal object that is off its table at the start (see [Object map](#object-map)); such a scenario stays in the map and goes through every other check. Invalid rows are left out and counted. It prints per scenario the objects, their columns, the fixtures the goal names and the seconds taken, then one `off at start:` line per flagged object (scenario, task name, object, first low logged step, height there, table top). After the loop, before the goal-agreement gate, it always prints how many scenarios have a flagged object out of all, also when none, then the same by base task and by table top. It prints no other heights and nothing about an object going low after the first 10 logged steps. It stops, writing no map, on: an existing output file, no valid episode, a missing `.npz`, a scenario that appears twice, a log without one state per step, a scenario that cannot be built, another state width than the model's, a goal argument that belongs to no object or fixture, a goal object without a free joint or with a non-finite height in the first 10 logged steps, a task name no base task can be read from (before anything is built), a position off by more than 0.1 mm, or goal agreement under 99% of all checked states. On the real LIBERO-plus, the version before the flag (which stopped on a start more than 5 cm low) passed on the 16 scenarios of `e1_prove` and stopped on `e1_full` at scenario 410 of 663, on a moka pot that was on the floor by the third step (user, 2026-12-27). The version with the flag then mapped all 663 scenarios of `e1_full`, 0 invalid, and flagged one of them, task index 1958 (CLUSTER CHECK T5/5.2b, job 57228895, user, 2026-12-27). |
| `map_starts.py` | T10. Run by hand on a cluster node, without a policy or a GPU: `python scripts/hpc/map_starts.py <rollout dir> --out <file>`. For every valid episode under the directory it writes what the scenario starts from (see [Start map](#start-map)). It builds the scene and reads the log as `map_objects.py` does, whose code it shares, and takes the stored start state from LeRobot's `get_task_init_states` (`lerobot.envs.libero`, else `lerobot.sim.integrations.libero`) by the row's `init_state_id`. The environment is reset as LeRobot does it: once after building, then seeded with the row's `eval_seed` and reset again, then loaded. It proves its object columns on the stored state and on the logged states `map_objects.py` would replay, and its arm columns by which state columns move the gripper. It applies no start rule and prints no position, height or arm angle: per scenario the objects, the columns, the state width, the goal agreement and the seconds; at the end the check counts, the scenarios with no movable object and the objects left out for lack of a free joint. It stops, writing no file, on: an existing output file, no valid episode, a missing `.npz`, a scenario that appears twice, a row without `eval_seed`, LeRobot's loader not importable, a log without one state per step, another task name at the logged index, a scenario that cannot be built, a logged or stored state of another width than the model's, an `init_state_id` with no stored state, an arm that is not seven single-angle joints found in the model, a non-finite stored state, arm angle or gripper pose, a goal argument that belongs to no object or fixture, a goal object without a free joint, a failed column check, or goal agreement under 99% of the checked logged states. Not run on the real stack yet. |
| `search.sbatch` | E2. Settings by environment variable: `ROUNDS`, `BATCH` (episodes per arm per round), `SEED` (the samplers), `EVAL_SEED` (`lerobot-eval --seed`, default 1000), `NAS`, `K`, `SUITE`, `ARMS`, `TAG`. Checks the logs of every arm and runs the E2 analysis when the search finishes, then exits non-zero if any arm's check failed. |
| `search.py` | The E2 search loop: both arms, one process, alternating rounds (see below). |
| `run_eval.py` | `lerobot-eval` with the project's protocol applied in-process (see below). With `--log-dir`, a `--seed=N` among the forwarded arguments is recorded on every row as `eval_seed`, `--experiment NAME` as `experiment`, and `--policy.n_action_steps=N` as `n_action_steps`. `--original-tasks` swaps in a suite's original tasks (see [Original tasks](#original-tasks-e0)); it is refused with `--original-language`, without exactly one `--env.task=`, and, with `--log-dir`, without `--policy.n_action_steps=`. |
| `summarize_eval.py` | One line per LeRobot `eval_info.json`: successes, interval, seconds per episode, failed task indices. |

## Episode log format

Each episode writes `episodes/<suite>_<task>_<n>.npz`:

| Array | Shape | Type | Contents |
| --- | --- | --- | --- |
| `chunks` | (calls, K, horizon, action dim) | float16 | K sampled action chunks per policy call, in the policy's normalised action space |
| `chunk_step` | (calls,) | int32 | Environment step at which each call was made |
| `features` | (calls, F) | float16 | Mean-pooled VLM prefix features per call (empty if not captured) |
| `actions` | (T, 7) | float32 | Actions sent to the simulator |
| `state` | (T, S) | float32 | Flattened simulator state after each step |
| `raw_success` | (T,) | bool | Goal predicate at each step |
| `think_s` | (T,) | float32 | Wall seconds from the previous step (or reset) returning to this step being called (see [Logging](#logging)). Files written before 2026-12-24 lack it |

and appends one JSON row to `episodes.jsonl` with:

- run settings: `run_tag`, `k_samples`, `stable_steps`, `clean_language`, `original_language` (Language variants got their base task's instruction; rows written before 2026-12-23 lack it, which means off), and the full LeRobot argument string (`lerobot_args`). E2 search rows have no `run_tag`; they carry `experiment`, `split`, `suite`, `arm`, `round`, `seed` (the samplers), `eval_seed`, `n_action_steps`, `rounds`, `batch` and `pool_size` as well. E2 search rows written before 2026-12-23 lack `eval_seed` and `lerobot_args`. Rows from `run_eval.py` carry `eval_seed` when it was given `--seed=N` (the rollout, T1 and T2 jobs pass one), and rollout rows carry `experiment` E1; rollout rows written before T4 have neither;
- the scenario: `suite`, `task_index`, `task_name`, `instruction`, `init_state_id` (the 0-based stored start state the reset used; see [Logging](#logging)) and `original_tasks` (true: `task_index` counts the suite's original tasks, not its variants; rows written before 2026-12-27 lack it, which means false);
- the replanning interval `n_action_steps`, on rows whose job gave it (search rows, and `run_eval.py` rows with `--policy.n_action_steps=`; rollout, T1 and T2 rows written before 2026-12-27 have it only inside `lerobot_args`);
- the timing setting: `control_freq` (environment steps per simulated second) and `gpu`. Rows written before 2026-12-24 lack both;
- the outcome: `steps`, `n_calls`, `success` (stable), `first_success_step`, `stable_step`, `valid`, `invalid_reasons`, `wall_s`.

## Object map

`map_objects.py` writes one JSON row per scenario, in `(suite, task_index)` order:

| Field | Contents |
| --- | --- |
| `suite`, `task_index`, `task_name` | As on the episode's row; the index is 0-based |
| `state_width` | Columns of `state` for this scenario: time, joint positions, joint velocities |
| `goal` | The parsed goal, a list of `[predicate, argument, ...]` |
| `objects` | One `{name, column, table_top, off_at_start}` per movable object the goal names, receiving ones included: `state[:, column:column+3]` is its position, `table_top` the height in metres of its table (the built scene's `workspace_offset`), `off_at_start` true if its height was more than 5 cm below `table_top` at any of the first 10 logged steps (0 to 9, or as many as the episode has; `state[0]` is after the first action) |

`off_at_start` says only what those first steps show (10 steps are 0.5 s at 20 Hz, judged too soon for the arm to have caused it); D-12 leaves a scenario with a flagged object out of lead time and recovery time, which `analyze_lead.py` does. A map written before this field, such as the `e1_prove` trial map of 2026-12-27, lacks it, and `analyze_lead.py` refuses it.

A goal argument that names a region belongs to the object or fixture whose name it starts with. Fixtures have no free joint and are not listed. The map differs between variants of one base task (an extra object shifts the columns). It is written once, after every check has passed (under `<map file>.partial` first), so the named file is never a partial map.

The replay loads the first, last and evenly spaced logged states of each episode, and both states of every `raw_success` flip, into the simulator. Each object's position there must equal the mapped columns, and the goal evaluated again should equal `raw_success`. Fixtures are not part of the state (inferred, not read): a replayed goal that involves one uses wherever this build put it.

## Start map

`map_starts.py` writes one JSON row per scenario, in `(suite, task_index)` order. `analyze_starts.py` reads it (see [Start scenes](#start-scenes-t10)); `map_starts.py` itself judges nothing.

| Field | Contents |
| --- | --- |
| `suite`, `task_index`, `task_name`, `init_state_id` | As on the episode's row; both numbers are 0-based |
| `reset_seed` | The row's `eval_seed`, with which the environment was seeded before the reset |
| `state_width`, `mujoco_version` | Columns of `state`, and the MuJoCo that built the row |
| `objects` | One `{name, column, table_top, in_goal, stored_position}` per object in the scene's `objects_dict` that has a free joint: `state[:, column:column+3]` is its position, `table_top` the built scene's `workspace_offset` height, `in_goal` whether the parsed goal names it (a region of it included), `stored_position` its x, y, z in the stored start state |
| `not_free` | Names of the other objects in `objects_dict`, which have no columns here |
| `arm_joints`, `arm_columns` | The seven joints the robot names, and their columns in `state` |
| `arm_after_reset` | Their angles (rad) after the environment's reset, before any state is loaded |
| `arm_after_load` | Their angles after the stored start state is loaded with `set_init_state` |

Columns are proven by loading states into the simulator. Each object's body position must be within 0.1 mm of its columns (the stored state and the replayed logged states, through `set_init_state`). For the arm, 0.1 is added to every column of the first logged state in turn, set directly on the simulator, so that the proof does not depend on what the environment's own loading does to the arm; the position or rotation matrix of the gripper's grip site (`robots[0].eef_site_id`) must change (by more than 1e-6) with exactly the seven columns of the joints the robot names, else the script stops. Gripper fingers and objects do not move that site, and any other joint that does would be an eighth column. Orientation is compared as well as position because turning the wrist need not move the site. This proves which columns the arm's are, not their order; D-14's distance does not depend on the order, since its three poses are read from the same columns.

`arm_after_reset` is the pose of a reset made now. If a reset adds random noise to the joints, it equals the logged episode's own reset pose only if seeding with `eval_seed` repeats that noise (not verified).

## Evaluation protocol

These settings apply to every logged run unless a flag changes them.

| Setting | Value | Why |
| --- | --- | --- |
| Instructions | Cleaned of file-name suffixes (`--raw-language` turns this off) | The suffixes alone took easy variants from 15/20 to 2/20. Recorded per episode as `clean_language`. |
| Language variants | Their reworded text (`--original-language` gives the base task's instruction) | Off except in the T2 comparison. Recorded per episode as `original_language`. |
| Success | Stable for 10 consecutive steps (`--stable-steps`) | Prevents one-frame successes from counting. |
| Eval seed | 1000 (`EVAL_SEED`, passed as `lerobot-eval --seed`) | Fixed and recorded per episode as `eval_seed`. |
| Chunks per call, K | 4 (`--k-samples`) | Enough spread for the disagreement score at a modest cost. |
| `n_action_steps` | 10 | Actions executed from each 50-step chunk before the policy is asked again. Calibration measured 10, 50 and 1. |
| Environments | One at a time, synchronous | Required for the in-process hooks to see every step. |
| Suite | LIBERO-10 | The main suite in the design. |
| Tasks | LIBERO-plus variants | `run_eval.py --original-tasks` runs a suite's 10 original tasks instead (E0 only, on all four suites). Recorded per episode as `original_tasks`. |
| Policy | `HuggingFaceVLA/smolvla_libero` | Round-0 checkpoint. |

## Cluster environment

All paths derive from one variable, `RQ_ROOT`, which should sit on project or scratch storage: the conda environment, model weights and caches need tens of GB. `env.sh` refuses a path inside `$HOME` for that reason.

| Path | Contents |
| --- | --- |
| `$RQ_ROOT/env` | conda environment (Python 3.12) |
| `$RQ_ROOT/src` | LeRobot and LIBERO-plus checkouts |
| `$RQ_ROOT/hf` | Hugging Face cache (models, datasets) |
| `$RQ_ROOT/outputs` | rollouts, logs, later checkpoints |
| `$RQ_ROOT/cache` | pip, conda, torch and other caches |

A Hugging Face token is optional. If `$RQ_ROOT/.hf_token` exists, `env.sh` exports it for faster downloads; the file is git-ignored.

**Dependency note.** LeRobot's `libero` extra pulls `hf-libero`, which pins `robosuite==1.4.0` and conflicts with the `robosuite==1.4.1` that LIBERO-plus needs. `setup_login.sh` therefore skips that extra, installs the pieces it would have provided, installs LIBERO-plus without dependencies, and removes `hf-libero` if present so `import libero` resolves to LIBERO-plus.

## Tests

`pytest -q` runs the suite (888 tests on 2026-12-29) in about 2 min, with no simulator or GPU. The hook tests import torch (D-08). They cover:

- statistics against known values (Wilson, McNemar, AUROC with ties);
- the monitor scores, and that the timestep cheat looks perfect naively and scores chance when time-matched;
- E1's headline and verdict (`tests/test_t4_headline.py`): a hand-counted stratified AUROC, family-only and task-only scores at exactly 0.5, the permutation p against full enumeration, the matched-time rule at its 90% boundary, average precision and the action norm by hand, every verdict branch and boundary, logs with nothing to compare, the verdicts on 663 episodes held in memory, and each verdict line's numbers and counts against an independent count on a run at the three gates' edges;
- the conformal threshold's false-alarm rate;
- the held-out alarm (`tests/test_t4_alarm.py`): counts, thresholds and first-alarm steps of a hand-made log where the in-sample and held-out alarms differ, a held-out task's scores not moving its own threshold, the fold balance, ties, too few calibration successes, the whole-task interval and its empty draws, the base-task names over the loop pool, and every stop listed under `analyze_monitor.py`;
- failure type, overdue and elapsed time (`tests/test_t4_time.py`): still stretches of 49 and 50 steps and the 0.1 limit, successes stable and alarms raised at steps 349 to 351, hand-counted warnings in both alarm rows and for the timestep baseline, elapsed times and a deadline met exactly, the K=1 and GPU split, each refusal and each stop;
- the exam manifest: disjoint tiers, determinism, hashing, the leak guard and the ledger;
- the adversary finding more failures than uniform sampling while ignoring invalid ones, and sampling without replacement;
- loading the real LIBERO-plus metadata, and cleaning every suffix pattern that appears in it;
- asset extraction from different zip layouts;
- stable success, the validity gate, and the recorder writing a correct episode;
- per-step score series, including episodes with no policy calls;
- the E2 claim against a simulated oracle: more failures than uniform sampling when one cell is harder, no edge when all cells are equally hard, no budget spent on cells the gate rejects;
- the timing (`tests/test_t4_think_time.py`): known `think_s` per step with a hand-driven clock, across two episodes and a crashed step, with the step, reset and file-write time left out; the control frequency and GPU name on the row, the stop when the frequency cannot be read, unchanged calls on the environment, `check_logs.py` on each way the fields can be missing or wrong, and a `rollout.sbatch` run with K=1 that passes its check and is refused by `analyze_monitor.py`. The control-frequency attribute path is unverified;
- lead time and recovery time (`tests/test_t5_lead.py`), on logs written by the real recorder with a hand-built map, no simulator: the 10 cm and 3 cm limits, lifts of 9 and 10 steps, any of two objects, step 0, lead times of a hand-made log (same-step and later alarms, no alarm, no threshold), the left-out scenarios changing no figure wherever they sort by index (no episode takes another's threshold, alarm, task or family) but staying in the alarm fit, a goal touched for less than the hold counted as a failure, the alarms equal to `analyze_monitor.py`'s and unmoved by the state, the join by suite and index, the validity rule, the limits of 30 and 10, the recovery figures, every stop, and that no simulator module is imported;
- the object map (`tests/test_t5_map.py`), against a fake LIBERO-plus built from the user's source read of 2026-12-26 (its unverified parts are named at the end of this item): two variants of one base task get different columns, a map off by one column and a state of another width stop it, goal objects from region names, the free-joint check, the off-at-start flag (the window at steps 9 and 10, exactly 5 cm and just past it, one and two objects, a short episode, its printed lines and counts by base task and table top, the count at none, a non-finite height in the window, nothing shown of a later drop), the 99% goal boundary and the count among logged successes, the flip states, a non-finite logged position, seed 0 before each build, and no map after any failure, a failed write included. The user's runs of 2026-12-27 (16 scenarios of `e1_prove`, then `e1_full` up to scenario 410) got through, on the scenarios they reached: a no-render build and `close()`, the benchmark calls and import places, the logged `task_name` equalling the suite task's `name`, the names and shapes read off `parsed_problem`, `objects_dict` and `obj_body_id`, the region-name rule, and a free joint's first three values matching the body's position within 0.1 mm. Still unverified: numpy integers as joint addresses; fixtures being outside the state; the same joint order as in the environment that wrote the log (only the goal agreement can see a difference); `check_success()` judging a loaded state alone; 0.41 being the top surface of the living room table; and placement drawing from numpy's global generator (from memory);
- the start map (`tests/test_t10_map_starts.py`), on the fakes of the object map extended with a robot, a reset that poses the arm and LeRobot's loader: the whole row with the arm joints in the middle of the state and an object no goal names, the pose read before the load and after it (with a load that overwrites the arm and one that keeps it), LeRobot's reset order and seed, the stored state chosen by `init_state_id`, both LeRobot module paths, an object column off by one and an object misplaced on the stored state alone, arm columns and joint addresses that are not the arm's (off by one, gripper fingers, object columns, a duplicate, an eighth joint that moves the gripper), a wrist roll that turns the gripper without moving it, every stop, objects left out and scenes with none, and that no position or angle is printed. Unverified until a cluster run (CLUSTER CHECK T10/10.1): that LeRobot's loader and its reset order at the cluster's revision are as in the newer clone read; `env.env.robots[0].robot_joints` and `eef_site_id`, `sim.set_state_from_flattened`, `sim.data.site_xpos` and `site_xmat` (all from memory); that the seven arm joints alone move the grip site; that `objects_dict` holds every movable object; that seeding with `eval_seed` repeats the reset's noise; and that a Robot Initial States file name gives the perturbed pose when built as `map_objects.py` builds it;
- the start-scene analysis (`tests/test_t10_analyze_starts.py`), on logs written by the real recorder on real loop-pool scenarios with hand-built start map rows: the windows' ends at rows 9, 10, 19 and 20, exactly 5 cm and just past it, exactly the 3-times ratio, identical and equidistant arm poses, the label's 150 and 95% boundaries, the original-task numbers, an object no goal names that drops, every printed count of a hand-made log, a map with shuffled and extra rows, a short episode, invalid rows, the instrument check on E1 and E2 logs, the headline numbers equal to `analyze_monitor.py`'s with nothing affected and equal to its numbers on a log without the affected episodes otherwise, all 663 scenarios for the label verdict, an E2 arm, every stop, and one run on the file `map_starts.py` writes on the fakes;
- the hooks' termination rule against a fake `LiberoEnv` (a success has to hold, LIBERO's first-frame `done` does not end the episode) and the guard against a LeRobot revision that resets inside `step`.

- the K-sample patch of `sample_actions` and the feature capture, against fakes of `VLAFlowMatching` and `SmolVLMWithExpertModel` (`tests/test_t0_hooks_policy.py`): inputs repeated K times along the batch axis, sample 0 returned, a `(K, horizon, action_dim)` chunk logged with the dimension taken from the action feature, the feature equal to the mean-pooled prefix output with only the prefix call captured, a call with no captured feature raising, and `install()` with another `k_samples` raising. The fakes encode how SmolVLA's `forward` is called and what it returns, which is unverified until a cluster run (PROGRESS "Unverified assumptions").

- `sample_ids.py`, `summarize_rollouts.py` and `analyze_search.py` (`tests/test_t0_analysis_scripts.py`), on rows written by the real recorder and the real classification file: `sample_ids.py` output is pinned by digests of the pre-change script's output (default arguments, validation, shards, `--table`, filters), the manifest-mismatch stop and the `--suite` path are exercised, and both analysis scripts must put registry index 288 and 289 in different families and print the count of valid rows they cannot match.

- T1's job and analysis (`tests/test_t1_hook_check.py`): paired counts, rates and McNemar against hand-worked values, the interval against the exactly computed distribution, id mismatches and invalid pairs, each branch and boundary of the decision rule, and `hook_check.sbatch` under bash with stubbed `python` and `git`, plus one run with the real sampler, log check and analysis around a fake `lerobot-eval`. The `eval_info.json` shape follows a cluster log of 2026-12-22; that an unhooked success means the predicate fired is unverified until CLUSTER CHECK T1/1.3.

- T2's flag, draw, analysis and job (`tests/test_t2_language.py`): the conversion on real task names against hand-written text, the draw's balance and exclusions, paired counts and every branch of the decision rule, each way the arms can be wrong, `language_check.sbatch` under bash with stubbed `python` and `git`, and one run of the job with the real draw, `run_eval.py`, hooks, recorder, log check and analysis around fake `lerobot`, `libero` and `lerobot-eval` modules. That the policy's tokenizer receives `task.language` is unverified until CLUSTER CHECK T2/2.3.

- T3's search changes (`tests/test_t3_search.py`): neither defective id is proposed by either sampler or run by either arm of the real `search.py`, also when the pool is used up, while their neighbours are; a missing id raises; other suites, filters and the validation split still run; every `lerobot-eval` call of every round gets the eval seed, which `meta.json` and the rows record; `language_ids.py` prints what it printed before; and `search.sbatch` under bash passes `EVAL_SEED` through and copies the excluded ids and seeds into the job log. Also: `--seed`, not `--eval-seed`, decides what the samplers propose; `--eval-seed` is 1000 when not given; and `check_logs.py` passes the rows `search.py` writes, older search logs and the other jobs' rows, and fails a search log whose rows lack `eval_seed`, disagree on it or do not carry it in `lerobot_args`. What LeRobot does with `--seed` is not tested.

- T3's analysis (`tests/test_t3_analyze.py`), on hand-written rows (one case on the real recorder's): family counts, shares and rates on family-boundary registry indices, a row from another suite, invalid reasons, the outside-Language rate, every branch of the verdict rule with its boundaries (179 and 180 valid, exactly 95% and 94.7%, an interval end equal to 1), the Language claim by budget share over all episodes, the undefined cases, runs with one arm or other arms, the base script's output as an unchanged prefix, and `search.sbatch` failing when the analysis fails.

- E0's analysis (`tests/test_t6_analysis.py`), on hand-written rows: each verdict line at and around it, exact arithmetic where floats misjudge, first-frame against stable, equal weights, invalid episodes, the interval against hand-derived values, every way rule 1 applies (crashed rows written by the recorder included), pairs matched by start state, and the rows that `e0.sbatch`'s own arguments give through `run_eval.py` and the recorder (LIBERO and `lerobot-eval` faked).

- the original tasks (`tests/test_t6_originals.py`), against a fake LIBERO-plus registry and LeRobot built from a source read of 2026-12-27: all 40 names and instructions written out, the registry change and what it leaves alone, missing files, a registry that does not take the change, no original in the classification file (so none in the exam), the recorded start state with a wrapping and a skipping counter, several episodes of one task, `run_eval.py`'s refusals, each way `check_logs.py` fails an original-tasks log, every consumer refusing such rows, `e0.sbatch`'s eight array tasks, and the job end to end. That the real benchmark and LeRobot take the registration, and that the policy is asked again every `n_action_steps` steps, held on the cluster (CLUSTER CHECK T6/6.4, 2026-12-28: trial job 57276604 at `099e7e7`, full run job 57365482 at `1c4c85f`; `check_logs.py` passed on all 8 logs of each).
- T4's rollout job (`tests/test_t4_rollout.py`): `--drop-defective` leaves exactly the 663 usable loop-pool ids in two disjoint shards, a missing id and an `--n` above the pool raise; `rollout.sbatch` under bash with the real sampler draws the same ids for a shard resubmitted alone, refuses an existing directory and bad shard settings, and, once end to end around fake `lerobot-eval`, writes both shards with the seed on every row; `run.txt` records a non-default `EVAL_SEED`, and a `lerobot-eval` that fails after logging fails the job before the summary; `check_logs.py` fails E1 rows that lack the seed, mix seeds within a file or across shards, or have no features. That SLURM counts only the resubmitted tasks and what LeRobot does with `--seed` are not tested.

## Differences from the design

| Design | As built | Reason |
| --- | --- | --- |
| A scenario is (task, family, level, seed). | A scenario is one LIBERO-plus variant, (suite, task id). | In LIBERO-plus each registered task is already a single perturbed variant. Tier A is therefore held-out variants, not held-out seeds. |
| Corrective data from the LIBERO-plus authors' upload. | `lerobot/libero_plus`. | LeRobot ships its own copy in the format the trainer reads. |
| A separate `rollout.py` wrapper. | `scripts/hpc/run_eval.py` plus `redqueen/lerobot_hooks.py`. | Patching LeRobot in-process keeps its evaluation loop untouched and avoids a fork. |
| Third monitor score: a trained probe on VLM features. | `feature_drift`, a training-free score on the same features. | The probe needs round-0 rollouts to train on. It follows E1. |
| Results in Parquet. | `.npz` per episode plus a JSON-lines index. | No extra dependency, and every file is readable with numpy alone. |
| Validity gate includes reachability and camera visibility. | Gate covers already-solved, non-finite or out-of-range physics, and crashes. | Reachability and visibility checks need segmentation renders; they are planned. |
| LeRobot's evaluation defaults. | Instructions cleaned by default. | Found during calibration. See [RESULTS.md](RESULTS.md). |

## Not built yet

- An irrecoverable rule for an object on the table but out of reach, toppled or wedged, or for doors, drawers and knobs (D-12 covers only objects that leave the table).
- Failure-phase labels (never reached, grasp missed, dropped, misplaced, idle).
- Trained feature probe with a task-level split.
- Data selection: failure map to training-set manifest (`select.py`).
- Fine-tuning jobs for the loop arm and the random twin.
- Sealed exam runner job wired to `ExamLedger`.
- The three planted cheats for E4 (`audit.py`).
