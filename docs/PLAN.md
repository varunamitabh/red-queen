# Plan: tasks, steps and checkpoints

**Status:** v0.26 (2026-12-29). Only steps that [../PROGRESS.md](../PROGRESS.md) lists as approved may run. Everything below is **proposed** until the user approves it.

Rules: [ENGINEERING.md](ENGINEERING.md), with the step loop in §11.2. Each step lists:

- its **checkpoint**: the Tier L commands the builder runs and the reviewer re-runs;
- any **CLUSTER CHECK**: Tier C, run by the user.

Every Tier L command runs from the worktree root with the import check of ENGINEERING §3.1:

```
cd <worktree> && W="$PWD" && (cd / && PYTHONPATH="$W" /opt/anaconda3/bin/python -c "import redqueen; print(redqueen.__file__)")
cd <worktree> && PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q
```

Ticking: `[ ]` open, `[x]` done (reviewer PASS + checkpoint commit), `[C]` done and its CLUSTER CHECK confirmed by the user.

How this relates to DESIGN's phase plan: DESIGN §Phase plan lists the research steps (E0 to E4). Each becomes a task here when it is planned in detail and approved. T0 comes first because it fixes defects in the tools every later step reads its numbers through.

---

## T0: Audit fixes (worktree `t0-audit`, branch `rq-t0-audit`, from `main`) — APPROVED 2026-12-22

Fixes the defects found in the 2026-12-22 audit that need no decision from the user. The steps run in order in one worktree: their code files are mostly separate, but several update `docs/IMPLEMENTATION.md`. Each step puts its tests in a new file `tests/test_t0_<step topic>.py` and imports shared fakes from `tests/test_core.py` instead of copying them.

- [x] **0.1 Job scripts call `run_eval.py` with flags it has, and a failed log check fails the job.**
  - `scripts/hpc/diagnose.sbatch` passes `--clean-language`, a flag `run_eval.py` does not define (it has `--raw-language`, and cleaning is the default). The flag falls through to `lerobot-eval`, and the `obj_raw` arm now gets cleaned instructions, so the diagnostic no longer compares raw with clean. Fix: `obj_raw` passes `--raw-language`; the other two arms pass nothing. Update the comment on `run()`.
  - `scripts/hpc/search.sbatch` runs `check_logs.py ... || true`, so a run whose logs are broken still exits 0. Fix: run every check and the analysis, then exit non-zero if any check failed.
  - `scripts/hpc/rollout.sbatch` never runs `check_logs.py`, though README and RESULTS describe logged runs as checked. Fix: run it on the shard after the rollout, before the summary; a failure fails the job.
  - Test: a pytest that reads every `scripts/hpc/*.sbatch`, extracts the options passed to `run_eval.py` and `search.py` on their command lines, and checks each one is either defined by that script's argparse or starts with a LeRobot prefix (`--policy.`, `--env.`, `--eval.`, `--output_dir`). It fails on today's `diagnose.sbatch`.
  - Checkpoint: the suite passes; `bash -n` on the three scripts; §11.6 ruff on the new test.
  - No CLUSTER CHECK: the next diagnostic or search run shows the behaviour.

- [x] **0.2 `check_logs.py` checks every episode, each against its own file.**
  - Today it checks only the first 5 rows (`--max-episodes 5`), so a capture that breaks later in a 400-episode run passes.
  - It resolves `row["file"]` against the first directory that has a file of that name. Arms and shards each number files from 0 (`{suite}_{task}_{n}.npz`), so a row can be checked against another arm's file.
  - Fix: check all rows by default (`--max-episodes` stays as an explicit cap, printed when used); resolve each row relative to the directory of the `episodes.jsonl` it came from; close each `.npz`.
  - Tests (with `tmp_path` runs written by `EpisodeRecorder`): a defect in the sixth episode is reported; two arm directories with identically named files, one broken, report the broken one and only it; exit code 1 on any problem and 0 on a clean run.
  - Checkpoint: the suite passes; §11.6 gates on the changed files.

- [x] **0.3 `analyze_monitor.py` stops dropping episodes silently.**
  - A row whose `.npz` is missing is skipped with no message, which changes the AUROC sample without saying so. Fix: count missing files, print the count, and exit non-zero if any are missing (a `--allow-missing` flag is **not** added).
  - An unknown suite silently gets a 520-step limit for the timestep baseline. Fix: raise naming the suite.
  - Fix the f-string with no placeholders at line 73 (ruff F541), which the lint gate requires once the file changes.
  - Tests: a run with one missing file exits non-zero and names it; an unknown suite raises; a complete run prints the same table as before.
  - Out of scope: the in-sample false-alarm count of the conformal alarm (PROGRESS U2).

- [C] **0.4 `search.py` refuses to mix runs and checks each round's outcomes against its batch.**
  - If `--out` already holds an arm's `episodes.jsonl`, round 0 reads the old rows as new outcomes and feeds them to the adversary, and the recorder, whose file counter restarts at 0, can overwrite old `.npz` files of the same task (I7). `search.sbatch` guards against this; `search.py` run by hand does not. Fix: refuse an `--out` whose arm directories already hold `episodes.jsonl`.
  - Each round only checks that a row's `(suite, task_index)` is in the pool. A row for a scenario outside this round's batch, or a missing row, goes unnoticed (I5). Fix: the rows a round collects must match its batch exactly, as a multiset of `(suite, registry index)`; anything else stops the run naming the difference. Put this check in a small function in `redqueen/` so it is tested without LeRobot.
  - Tests: exact match passes; a missing row, an extra row, and a row from another suite each raise with a message naming it; a pre-existing `episodes.jsonl` is refused.
  - Checkpoint: the suite passes; §11.6 gates.

- [C] **0.5 Tests for the K-sample patch and feature capture.**
  - No test covers `VLAFlowMatching.sample_actions` with K > 1 or the prefix-feature capture; the existing hook tests run with `k_samples=1` and a stub `sample_actions`. These paths decide what the disagreement and drift scores see.
  - Tests with fakes (each fake behaviour labelled with its source or `UNVERIFIED`): inputs are repeated K times along the batch axis; the returned action is sample 0 of K; the logged chunk is `(K, H, D)` with D taken from the action feature; the captured feature is the mean-pooled prefix output and only the prefix call is captured; a call with no captured feature raises; `install()` called again with a different `k_samples` raises instead of silently keeping the first value.
  - Code change allowed in `lerobot_hooks.py`: only the re-install check, plus a `# noqa: BLE001` (and `S110` on the `pass`) on each of the three existing blind excepts with the reason "pending PROGRESS U3", so the file passes the lint gate without changing behaviour before U3 is answered. Every other line stays as it is; if a test exposes a bug, return `BLOCKED` with it rather than fixing it here.
  - Checkpoint: the suite passes; mutants (execute sample 1 instead of 0; drop `repeat_interleave` on one input) are caught.

- [x] **0.6 Small correctness and wording fixes in the analysis scripts.**
  - `scripts/sample_ids.py` docstring says the validation split is never sampled; `--split validation` samples it. It also reads the manifest directly instead of through `redqueen/splits.py`, which claims to be the only loader. Fix the docstring, and load through `load_split`, keeping the `--suite` diagnostics path that samples a suite outside the manifest.
  - `scripts/summarize_rollouts.py` re-implements the registry-index conversion (`task_index + 1`) and silently drops rows it cannot match from the family table. Fix: use `splits.by_registry_index`; print the count of unmatched rows.
  - `scripts/analyze_search.py` stores "cells hit" under the key `touched` and prints the raw-hit count under the heading `touched`; unmatched rows count as a `None` cell. Fix the names, and count unmatched rows separately. The docstring says "two more numbers" and lists three.
  - Tests for the two behaviour changes (unmatched counts; `sample_ids.py` output unchanged for the default arguments, compared against the base commit's output).

**Gate T0:** all steps PASS, and the CLUSTER CHECKs the builders added (0.4 search-rows, 0.5 features; both in `dev/t0-audit/BUILD_LOG.md`) confirmed by the user. Then the user decides on the merge. **Met 2026-12-22** (`check04`, `cc05`).

## T1: Do the logging hooks change the success rate? (worktree `t1-hook-check`, branch `rq-t1-hook-check`, from `main`) — APPROVED 2026-12-22

**Why.** E1 and E2 read every number through the hooks. Hooked runs scored 0/20 twice and an unhooked run scored 4/20, but on different ids (RESULTS 2026-12-22, correction), so the hooks have never been compared fairly with no hooks. Step 1.1 showed that three of the four unhooked successes are on shared ids (3/15 against 0/15, p = 0.25), so different ids alone do not explain the gap. It is chance or a real effect, and E2 needs the baseline rate in either case.

**Measure.** "Touched": the goal predicate fired at least once. Unhooked LeRobot ends an episode on the first success frame, so its success is the same thing. Stable success is not comparable between the arms and is reported separately.

- [C] **1.1 Read the November run (user, no GPU).** Done 2026-12-22: old ids confirmed; successes 2178, 2324, 2467, 2498; LeRobot `e581c1d`. Print the ids and successes from `diag-*/long_clean/eval_info.json`, and the installed LeRobot revision from `versions.txt`.
  - Confirms or refutes that the November run used the old ids, and shows whether its four successes fall on ids the later runs dropped.
  - If the ids turn out to be the current twenty, stop: the correction is wrong and 1.2 and 1.3 are reconsidered.

- [C] **1.2 One job that runs both arms on the same ids, and a paired analysis.**
  - New `scripts/hpc/hook_check.sbatch`: draws the ids once, saves them with the commit in the run directory, then runs `run_eval.py` on that list twice. The `unhooked` arm has no `--log-dir`; the `hooked` arm uses the same settings as `rollout.sbatch` with K=4. Both pass an explicit `--seed` and otherwise identical LeRobot flags. It runs `check_logs.py` on the hooked arm, then the analysis, and exits non-zero if either fails. It never overwrites an earlier run.
  - New `scripts/compare_hooks.py`: pairs `eval_info.json` with `episodes.jsonl` by task index. It prints touched per arm with Wilson intervals, the four paired counts, `mcnemar_exact` from `redqueen/stats.py`, the paired difference with a bootstrap interval, stable success in the hooked arm, and the ids where the arms disagree. Ids that do not match exactly between the arms, or duplicates, stop it with the difference named. Invalid hooked episodes are dropped as pairs and counted by reason.
  - Tests: known paired counts from hand-made files; a missing, extra or duplicated id raises; a touched but not held episode counts as touched; an invalid episode is dropped and counted; the job passes identical ids, seed and shared flags to both arms (stub python, as in `tests/test_t0_job_scripts.py`).
  - Checkpoint: the suite passes; `bash -n`; §11.6 ruff.
  - No change to `redqueen/lerobot_hooks.py` or `run_eval.py`.

- [C] **1.3 CLUSTER CHECK: 100 loop-pool scenarios per arm (user).** Done 2026-12-23: NO EFFECT DETECTED (23/100 unhooked, 19/100 hooked, p = 0.54). About 31 s per episode, so up to about 1 h 45 min plus loading. Start with `N=2` to prove the job end to end. The rule below is fixed before the run:
  - **Hooked lower, McNemar p < 0.05:** the hooks cost success. Stop, and plan an ablation: K=1 first, on the same ids.
  - **Hooked higher, p < 0.05:** also unexpected. Stop and investigate.
  - **p ≥ 0.05 with unhooked touched above 5/100:** no effect detected. Report the paired difference and its interval, and move on to the E1 and E2 reruns.
  - **Unhooked touched at most 5/100:** too few successes to compare. The baseline is the problem, and E2 needs easier scenarios (`--levels`).
  - Fewer than 90 valid pairs is a pipeline check, not a verdict (D-09). The 5/100 limit scales to 5% of the valid pairs.
  - Power: if the unhooked rate is 20%, 100 pairs detect a drop to 5% about 88% of the time, and a drop to 10% only about 44%. "No effect detected" therefore rules out a large effect, not a small one. More seeds on the same ids would not replace more scenarios.

**Gate T1:** step 1.2 has a reviewer PASS, 1.3 pasted back and judged by the rule above, and the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-23** (`t1_proving`, `t1_n100`). Merged 2026-12-23 (`149fb98`).

**Not in T1.** Changing any hook, U1 (the extra reset check), and a K=1 arm. Each only matters if 1.3 shows a difference.

## T2: Why do the Language Instructions scenarios almost never succeed? (worktree `t2-language`, branch `rq-t2-language`, from `main`) — APPROVED 2026-12-23

**Why.** The family touched the goal in 1/30 scenarios in both T1 arms, against 22/70 (unhooked) and 18/70 (hooked) in the other families. It is about 30% of the LIBERO-10 loop pool. Either the policy gets the wrong text, or it is sensitive to rewording, or it fails these ten base scenes whatever the text says. Each answer changes the E1 and E2 reruns differently.

**What the source already shows** (read 2026-12-23: this repo, LIBERO-plus `4976dc3`, LeRobot `e581c1d`):

- Our cleaning leaves the family alone. LIBERO-plus reads its text from the variant's BDDL file and LeRobot passes `task.language` on unchanged. No suffix and no return to the original text was found, so the November bug is not repeated in the source.
- In all 186 loop-pool variants the BDDL text is present and differs from the original, and everything else in the file, goal included, equals the base task's file. Swapping the text back therefore changes only the text.
- Two upstream defects: id 1401 (in T1) reads "Here are 20 variations of the given instruction while maintaining its core meaning", so the policy is never told the task; id 1292 (not in T1) has 54 words and probably exceeds SmolVLA's 48-token limit.

- [C] **2.1 Read the text the policy received in T1 (user, no GPU).** Done 2026-12-23: PASS, 30 rows as expected. Print `task_name` and `instruction` for the 30 Language rows of `outputs/hook_check/t1_n100/hooked/episodes.jsonl`.
  - **PASS IF** there are 30 rows, each a rewording of its own task with no file-name suffix, except 1401, which shows the junk text.
  - **FAIL IF** a row carries a suffix, belongs to another task, is empty, or equals the original instruction. Then text delivery is the bug: stop, and replace 2.2 and 2.3 with a fix.

- [C] **2.2 One job that runs the same Language scenarios with the reworded and with the original instruction.**
  - `run_eval.py` gets `--original-language`: Language variants receive their base task's instruction (the task name cut at `_language_`, then the existing cleaning). Off by default; refused together with `--raw-language`. A Language name it cannot convert raises.
  - Every episode row records the setting (I6). This adds a field, so the builder labels it under §7 and updates IMPLEMENTATION.md and `check_logs.py`; old rows without the field stay readable.
  - New `scripts/hpc/language_check.sbatch`, modelled on `hook_check.sbatch`: draws the ids once, saves them with the commit, and runs a `reworded` and an `original` arm with the same seed and otherwise identical flags. Both arms are hooked, K=4, hold of 10 steps. It runs `check_logs.py` on both arms, then the analysis; any failure fails the job, and it never overwrites a run.
  - The draw: loop pool only, LIBERO-10, Language family, 6 ids for each of the 10 base tasks, without 1401 and 1292 (named in the code with the reason). A base task with too few ids raises.
  - The analysis pairs rows by `(suite, registry index)`, reusing the pairing and `redqueen/stats.py` instead of copying them. It prints stable success and touched per arm with Wilson intervals, the four paired counts, exact McNemar, the per-base-task table, invalid pairs by reason, and the verdict by the rule below. It stops if the two arms' instructions are equal for any pair, or if an `original` row is not its base instruction.
  - Tests: the conversion on real names from `configs/task_classification.json`, with expected text written by hand; other families unchanged by the flag; the draw's balance, exclusions and split; both arms get identical ids, seed and shared flags (stub python); known paired counts; each branch of the verdict; equal instructions stop the analysis.
  - Checkpoint: the suite passes; `bash -n`; §11.6 lint.
  - No change to the oracle, the validity gate, the splits, the exam or the default protocol.

- [C] **2.3 CLUSTER CHECK: 60 scenarios per arm (user).** Done 2026-12-23: REWORDING COSTS SUCCESS (1/60 reworded, 20/60 original, p = 3.8e-06). `N=10` first, to prove the job end to end, then 60. At about 31 s per episode, 60 pairs take about 1 h 5 min plus loading. The measure is **stable success**; touched is reported beside it. The rule is fixed before the run, for at least 54 valid pairs (fewer is a pipeline check). The first case that applies decides:
  - **Original stable success at most 5%:** the text is not the cause. The policy or our setup fails these base scenes even as shipped. Stop and investigate before any rerun.
  - **Original higher, McNemar p < 0.05:** the rewording costs success. The failures are real, and the family stays in the pool.
  - **Reworded higher, p < 0.05:** unexpected. Stop and investigate.
  - **Otherwise:** inconclusive. Report the paired difference and its interval, and claim nothing.
  - Power (simulated): from a reworded rate of 3%, 60 pairs detect an original rate of 30% about 93% of the time, 20% about 70%, and 15% about 46%. 30 pairs would detect 30% only about 70% of the time.
  - Limit: the 60 original-text episodes come from only 10 base scenes, so they are not independent. McNemar treats them as if they were; the per-task table shows whether one or two tasks carry the result.

**Gate T2:** 2.1 pasted back; 2.2 has a reviewer PASS; 2.3 judged by the rule above, with the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-23** (`n10_ss1_es1000`, `n60_ss1_es1000`). Merged 2026-12-23 (`f34cfb2`).

**Not in T2.** Removing defective ids from the pool (U6), changing the exam, longer token limits, instruction cleaning for other families, and any training on reworded text.

## T3: E2 rerun, does the adversary find failures faster than uniform sampling? (worktree `t3-e2-rerun`, branch `rq-t3-e2-rerun`, from `main`) — APPROVED 2026-12-23

**Why.** E2 has no usable result: the first run was discarded (RESULTS 2026-12-02), and `check04` had 8 episodes per arm. T1 and T2 leave two problems: uniform sampling fails about 82% of the time, and the Language family fails almost always, so the adversary can win by picking it.

**Design.** Full LIBERO-10 loop pool minus the two defective Language ids, 200 episodes per arm (10 rounds of 20), one search. The headline is the lift over uniform. The budget share per family is printed beside it, because it says where a lift comes from.

**Why this design.** Simulated on 2026-12-23 with the repo's samplers and pool, 2,000 searches per design. The per-cell success rates are assumed from T1 and T2, and the two defective ids were still in the pool. "Detected" means the analysis interval lies entirely above 1.

| Design | Mean lift | Detected | Detected if cells differ more | Detected if non-Language cells are equal |
| --- | --- | --- | --- | --- |
| **Full pool, 200 per arm** | 1.12 | 81% | 86% | 80% |
| Without Language, 200 per arm | 1.03 | 5% | 26% | 1.6% (false positives) |
| Without Language, 400 per arm | 1.01 | 2% | 2% | 1.8% (false positives) |
| Without Language, three searches of 200, pooled | 1.03 | 10% | 68% | 1.8% (false positives) |

- Without Language, a sampler that already knew the assumed cell rates would reach only 1.09x (1.18x if cells differ more). More budget makes it worse, because 400 episodes use up most of the 479 scenarios.
- In the full pool the adversary spends about 68% of its budget on Language, against 30% for uniform. The lift is just as large when no other cell differs, so **this run can show that the adversary finds the weak family, not that it learns anything finer.**
- That is still a fair E2 result: T2 showed the family's failures are real, and the adversary is not told about them.

- [x] **3.1 The search leaves out the defective ids and fixes the rollout seed.**
  - Task ids 1401 and 1292 (1-based) are dropped from the pool of both arms, and the job prints them with the reason. They keep one definition in `redqueen/`, which `scripts/language_ids.py` then uses too. The manifest and the split are unchanged.
  - `search.py` passes an explicit `--seed` to every `lerobot-eval` call, set by `EVAL_SEED` in `search.sbatch` (default 1000, as in T1 and T2). Today none is passed, so the run depends on LeRobot's default. `SEED` keeps its meaning (the samplers).
  - Files: `scripts/hpc/search.py`, `scripts/hpc/search.sbatch`, `scripts/language_ids.py`, `scripts/check_logs.py` (added in review: §7 requires it), one module in `redqueen/`, tests, IMPLEMENTATION, RESULTS.
  - Edge cases and patterns: 1-based ids against 0-based registry indices (P7); an excluded id missing from the pool raises (P8); the seed reaches both arms in every round.
  - Tests: neither id is ever proposed by either sampler, even when the pool is exhausted, while its neighbours still are; `language_ids.py` output is unchanged; both arms get the same seed (stubs).
  - Result impact: `!! BREAKS COMPARABILITY` with earlier E2 runs, all of them discarded or pipeline checks.
  - Checkpoint: the suite passes; `bash -n`; §11.6 lint.

- [x] **3.2 The analysis shows where the lift comes from and prints the verdict.**
  - `analyze_search.py` adds, per arm and family: episodes, budget share, valid failures, and failure rate with its Wilson interval. It prints invalid episodes by reason (I3), the ceiling on the lift (1 / uniform failure rate), and the verdict by the rule in 3.3.
  - It also prints the failure rate per arm outside Language, labelled as a diagnostic. It is not a fair test: the adversary's share there depends on its own outcomes, and the simulation leaves it about 64 episodes against 140.
  - The existing rate, lift and interval calculations do not change.
  - Files: `scripts/analyze_search.py`, tests, IMPLEMENTATION.
  - Edge cases and patterns: a family with no episodes in an arm; zero uniform failures (lift undefined); all episodes invalid; a saturated uniform arm (P2); unmatched rows still counted (P8).
  - Tests: hand-made logs with known family counts and shares; invalid reasons counted; each branch of the rule, including its boundaries; existing numbers unchanged on a fixture.
  - Checkpoint: the suite passes; §11.6 lint.

- [C] **3.3 CLUSTER CHECK: the E2 run (user).** First `ROUNDS=2 BATCH=4` to prove the job end to end (16 episodes, about 11 min), then `ROUNDS=10 BATCH=20 SEED=1` (400 episodes, about 3.7 h at 31 s per episode and 40 s per policy build). `SEED=1` because the discarded run used the default 0. The rule is fixed before the run; the first case that applies decides:
  - **Fewer than 180 valid episodes in either arm:** a pipeline check, not a verdict. Explain the invalid episodes first.
  - **Uniform failure rate at least 95%:** saturated. No verdict; find out why it is so far above the 82% in T1.
  - **Lift interval entirely above 1:** the adversary finds failures faster than uniform sampling. Report the family shares in the same sentence. If its Language share is above uniform's, the claim is "it finds the Language weakness", with no claim about finer learning.
  - **Lift interval entirely below 1:** unexpected. Stop and investigate.
  - **Otherwise:** inconclusive. Report the lift and its interval, and claim nothing. By the simulation this happens about 1 time in 5 even if the effect is real. Do not rerun with new seeds until one passes.
  - Limits: one search on one pool. The interval treats episodes as independent, although the adversary adapts and the arms share many scenarios (57% in the simulation). A crash or timeout skips the analysis; finished rounds stay on disk and can be analysed by hand.
  - **Result 2026-12-24** (`t3_full`, job 56706667): lift 1.13x (1.06 to 1.22), Language share 61.5% against 25.0%. Third case: it finds the Language weakness (RESULTS 2026-12-24).

**Gate T3:** 3.1 and 3.2 have a reviewer PASS; 3.3 is judged by the rule above, with the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-24.** Merged 2026-12-24 (`3e44cd2`).

**Not in T3.** Changing the adversary, the reward, the oracle, the validity gate or the exam; U1; removing the defective ids from other scripts; resuming a crashed search; an E2 on an easier suite, which is what a test of finer learning would need and which requires new splits.

## T4: E1 rerun, do the policy's own outputs predict failure? (worktree `t4-e1-rerun`, branch `rq-t4-e1-rerun`, from `main`) — APPROVED 2026-12-24

**Why.** E1 has no usable result. Its first batch logged empty features (RESULTS 2026-12-01), and every episode logged before the hold fix was labelled a failure (RESULTS 2026-12-02). Both faults are fixed. The analysis also fits and scores the alarm on the same episodes; D-10 replaces that.

**Design.** One rollout of every usable LIBERO-10 loop-pool scenario: 663, the pool minus the defective Language ids 1401 and 1292. Protocol as in T1 to T3: `n_action_steps` 10, K=4, hold of 10 steps, cleaned instructions, eval seed 1000. The three scores are disagreement, inconsistency and feature drift. None is trained, and none uses other episodes or labels.

**The headline** (D-11) is each score's AUROC *within* a perturbation family and base task at matched elapsed time, averaged over these strata by their number of success-failure pairs. Knowing the clock, the family or the task alone scores 0.5 on it, so a value above 0.5 cannot come from any of them. It covers only strata with both outcomes: tasks the policy never solves add nothing (4 of the 10 in T1 and T3). The alarm results (D-10) are reported beside it, without a pass mark.

**Why all 663.** Simulated on 2026-12-24 (300 runs per row, one-off script, not committed). Family success rates were assumed from T1 and T2 (Language 2%, Light 26%, Layout 36%, Robot 17%), with normal scores and made-up variation between tasks, and without the time matching. "Detected" means the interval that resamples tasks lies above 0.5. Use it to compare designs, not to predict the result.

| Design | Hours at 31 s per episode | Successes | Detected, true AUROC 0.59 | Detected, true AUROC 0.68 |
| --- | --- | --- | --- | --- |
| 400 episodes, 95% interval | 3.4 | about 86 | 46% | 94% |
| **663 episodes, 95% interval** | 5.7 | about 150 | 66% | 97% |
| 479, without Language, 95% interval | 4.1 | about 146 | 61% | 97% |
| 663 episodes, 98.3% interval (the first rule) | 5.7 | about 150 | 50% | 93% |

- **This table was made for the first rule (within family only), which D-11 replaces.** It still supports the choice of 663 episodes. For the rule in use, see D-11.
- Three scores were judged, so that rule used 98.3% intervals (0.05 / 3). With no signal, a score's interval lay above 0.5 in about 1% of runs.
- Language is kept: it costs about 1.6 h, adds almost nothing to the headline, and is needed for the alarm's catch rate on the whole pool.
- T1's rate of 18/100 would give about 120 successes, fewer than the simulation assumed.

- [x] **4.1 The rollout job runs a fixed, recorded, non-overlapping set of scenarios.**
  - `sample_ids.py` gets an opt-in `--drop-defective`, using `splits.drop_defective`. It is off by default, so earlier draws (T1's included) stay reproducible. `rollout.sbatch` passes it and prints the dropped ids.
  - `rollout.sbatch` passes an explicit `--seed`, set by `EVAL_SEED` (default 1000), and it is recorded in every row. Today none is passed.
  - The shard count comes from `NSHARDS`, not from `SLURM_ARRAY_TASK_COUNT`. Today, resubmitting one shard with `--array=1` is expected to make it draw nearly the whole list again (inferred from SLURM's semantics).
  - A shard refuses to start if its directory exists (I7), instead of writing a timestamped copy beside it that the analysis would pool. Each shard saves its ids, the commit and the settings.
  - `check_logs.py` fails an E1 log whose rows lack the seed or mix seeds, or whose features are empty.
  - Files: `scripts/sample_ids.py`, `scripts/hpc/rollout.sbatch`, `scripts/hpc/run_eval.py` (seed field), `scripts/check_logs.py`, tests, IMPLEMENTATION, RESULTS.
  - Edge cases and patterns: 1-based against 0-based ids (P7); an id to drop that is missing from the pool raises (P8); `N` above the pool size; a shard index outside `NSHARDS`; overwriting (P12).
  - Tests: the shards are disjoint and together hold exactly the 663 ids; a resubmitted shard draws the same ids; default `sample_ids.py` output is unchanged; the seed reaches `lerobot-eval` (stubs); an existing directory stops the job.
  - Result impact: `!! BREAKS LOG FORMAT` (seed field on E1 rows; older rows stay readable).
  - Checkpoint: the suite passes; `bash -n`; §11.6 lint.

- [x] **4.2 The alarm is judged on episodes its threshold never saw (D-10).**
  - One helper gives the base task of any LIBERO-10 variant from `task_name`, reusing `language.py`. It raises on a name it cannot convert. The logged `instruction` is not used, because Language rewords it.
  - Row 1, unseen task: for each base task, fit the threshold on the successes of the other nine and apply it to that task. Row 2, seen task: 10 seeded folds, balanced over tasks, so that both rows calibrate on about nine tenths of the successes.
  - Per score and for the timestep baseline: catch rate and false alarms with `n`, pooled, per task and per family, with Wilson intervals; the pooled rates also get an interval that resamples whole tasks. A task with no successes is shown as "no estimate". The first-alarm step is reported.
  - Invalid rows are counted with their reasons (I3). A scenario that appears twice, an episode with empty features, or chunks of the wrong shape stops the analysis.
  - The in-sample alarm is removed.
  - Files: `scripts/analyze_monitor.py`, `redqueen/language.py`, `redqueen/stats.py` (task bootstrap), tests, IMPLEMENTATION, RESULTS.
  - Edge cases and patterns: in-sample evaluation (P14); fewer than 9 calibration successes (no threshold); a fold with no failures; scores tied with the threshold; silent skips (P8).
  - Tests: a hand-made log where the in-sample and held-out alarms differ, with expected counts by hand; changing a held-out task's scores never moves its own threshold; the helper gives exactly 10 tasks over the loop pool; duplicates and empty features stop it.
  - Result impact: `!! BREAKS COMPARABILITY` for E1's alarm numbers. No earlier E1 number is in use.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **4.3 The analysis reports the headline, the baselines and the verdict.**
  - Per score: the headline, and its two-sided p from a permutation test that shuffles outcomes within each family-and-task stratum (20,000 shuffles, fixed seed, p = (1 + count) / (1 + shuffles)). A 95% interval that resamples tasks is printed as a description only. Also printed: the strata and pairs used, the tasks that contribute none, and the AUROC within each family with its `n`. Naive and time-matched AUROC stay, and AUPRC is added beside the failure rate, which is what a random score gets.
  - **Matched time:** the latest of steps 50, 100, 150, 200 and 300 at which at least 90% of the valid successes are still running. It depends only on episode lengths, never on scores. The other steps are printed as secondary.
  - Baselines: timestep; perturbation family (each family's failure rate in this same log, which flatters the baseline); action norm (DESIGN E1). The verdict covers only the three scores.
  - Diagnostic: the AUROC within family only (the first rule's headline). If it is clearly higher than the headline, the score partly recognises hard tasks.
  - Files: `scripts/analyze_monitor.py`, `redqueen/stats.py`, `redqueen/scores.py` (action norm), tests, IMPLEMENTATION.
  - Edge cases and patterns: a family or stratum with one outcome only (no pairs, weight 0, shown as undefined); a bootstrap draw with no pairs, counted; no stratum with pairs at all; tied scores; clock leak (P5); saturation (P2); scores never read state or the predicate (P10).
  - Tests: a score that only knows the family, and one that only knows the task, get a high pooled AUROC and exactly 0.5 on the headline; a hand-computed stratified AUROC; the permutation p against full enumeration on a tiny log; shuffles never cross strata; the matched-time rule at its 90% boundary; every branch of the verdict and its boundaries.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **4.5 The log records the time the policy takes to act** (added 2026-12-24 at the user's request; built before 4.4).
  - The simulator stands still while the policy computes, so step counts leave that time out. Each episode logs, per step, the wall time between the previous environment step (or reset) returning and this step being called: `think_s`, shape (T,). It covers everything between two steps: policy, logging and LeRobot's loop. The row also records the control frequency read from the environment and the GPU name.
  - The clock reads add no call to the simulator or the predicate (I2, P3). `check_logs.py` fails an E1 log without a finite, non-negative `think_s` for every step, and accepts older logs.
  - The proving run also runs its 16 ids once with K=1, to separate the policy's own time from the cost of the monitor's extra samples. `check_logs.py` crashes on K=1 today; that is fixed here. A K=1 log is never used for the monitor.
  - Files: `redqueen/lerobot_hooks.py`, `redqueen/recorder.py`, `scripts/check_logs.py`, tests, IMPLEMENTATION, RESULTS.
  - Edge cases and patterns: the first step after a reset; two episodes in one process; an instrument that never fires (P1); observing changes the system (P3); a missing control frequency raises, with no assumed 20 Hz.
  - Tests: a fake clock gives known times per step; the time spent inside the environment step is excluded; the calls made to the fake environment are the same as before; K=1 logs pass their check.
  - Result impact: `!! BREAKS LOG FORMAT`. Tier C, in the 4.4 proving run: `think_s` is plausible (calibration suggests about 0.26 s per policy call at K=1), and the frequency is the real one.
  - Checkpoint: the suite passes; `bash -n` if a job script changes; §11.6 lint.

- [x] **4.6 The analysis reports failure type, warning time before overdue, and real elapsed time** (added 2026-12-24 at the user's request; built before 4.4, and before 4.3: it needs only 4.2 and 4.5).
  - All of it is descriptive. None of it enters the verdict or any monitor score, and none of it is called lead time.
  - **Stalled:** a failure with at least 50 steps in a row where the commanded arm translation (norm of the first three action values) is at most 0.1. In T1 and T3 no success was that still for 50 steps even in total. Other failures are "active". It measures what the policy asked for, not whether the arm moved. The share of still steps is also reported for successes and failures.
  - **Overdue:** one cut-off for every task, step 350, fixed from T1 and T3, where 62 of 66 successes had first reached the goal by then; the script counts the step where success became stable (some are reruns of one scenario, and most T3 successes are not from a uniform draw). Reported: how many successes in this run come later, and, for each held-out alarm of 4.2, the share of failures warned before step 350 and the median steps left.
  - **Real elapsed time:** steps divided by the control frequency, plus `think_s` summed over the policy-call steps only (`chunk_step`). `think_s` on the other steps is LeRobot's loop, logging and possibly video rendering, not the policy, so it is reported separately as harness overhead and never called thinking. Reported: time to success, the share spent on policy calls, and success within a deadline (20, 30, 40 and 60 s) with Wilson intervals, by GPU. The K=1 run gives the same split without the monitor's samples.
  - Files: one analysis script (builder's choice between `analyze_monitor.py` and a new one, with the reason), tests, IMPLEMENTATION, README.
  - Edge cases and patterns: a still stretch of exactly 49 and 50 steps; an alarm at or after step 350; no alarm; no successes; logs without `think_s` are refused for the time table (P8); a mix of GPUs.
  - Tests: hand-made episodes with known still stretches, alarm steps and times.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **4.4 CLUSTER CHECK: the E1 run (user).** Done 2026-12-26 (RESULTS): inconsistency passes, disagreement and feature drift are inconclusive. First 2 shards with `N=16` in total (about 5 min per shard plus loading) to prove the job and the analysis end to end, under its own tag. Then all 663 in 2 shards, about 2.9 h each plus loading. The rule is fixed before the run; the first case that applies decides:
  - **Fewer than 597 valid episodes (90%):** a pipeline check, not a verdict. Explain the missing or invalid episodes first.
  - **Fewer than 60 successes, or successes in fewer than 6 base tasks:** too few to judge. Report the counts and the alarm table, and claim nothing.
  - **Otherwise, per score,** by the headline's permutation test (D-11):
    - p < 0.05 / 3 and the headline above 0.5: the score predicts failure beyond elapsed time, perturbation family and task, on the tasks the policy sometimes solves. Name how many tasks contribute in the same sentence.
    - p < 0.05 / 3 and the headline below 0.5: unexpected. Report it as reversed, claim nothing, and investigate. The sign is not flipped after the fact.
    - otherwise: inconclusive. Report the AUROC, its p and its interval, and claim nothing.
  - Limits: one rollout per scenario, and outcomes vary between runs (T1), which pulls every AUROC towards 0.5. With only 10 tasks the interval is approximate. Two base tasks share a scene, so holding one out is not a fully unseen scene. A simulator crash ends its shard; the finished episodes stay on disk.

**Gate T4:** 4.1 to 4.3, 4.5 and 4.6 have a reviewer PASS; 4.4 is judged by the rule above, with the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-26.**

**Not in T4.** Lead time: D-10 asks for it from the held-out alarm, but it needs the irrecoverable-failure rule (DESIGN phase step 4), which does not exist. T4 reports the first-alarm step only. The simulator state is logged every step, so the rule can probably be applied to this run later without new rollouts (unverified: object positions must first be mapped to columns of the state). Also not in T4: the trained feature probe (phase step 5), which needs this run's data; repeated rollouts per scenario; a simulator that keeps running while the policy computes, which changes what success means and would be its own experiment; U1; any change to the hooks beyond the clock reads of 4.5, the oracle, the validity gate, the splits or the exam.

## T5: Lead time, when is a failure past saving, and was there a warning before it? (worktree `t5-lead-time`, branch `rq-t5-lead-time`, from `main`) — APPROVED 2026-12-26

**Why.** DESIGN E1 and D-10 ask for lead time: steps from the first alarm to the step where the failure can no longer be recovered, never to the episode's end. That step has no definition yet. T5 defines it from the logged simulator state and applies it to the finished E1 run (`e1_full`, 538 failures, 125 successes). No new rollouts and no GPU time.

**What the logs hold** (code survey, 2026-12-26).

- `state[t]` is the flattened simulator state after action t, in the same instant as `raw_success[t]`. No row holds object names, goals or column positions, and the state at reset is not saved.
- Expected layout, inferred and unverified: time, then joint positions, then joint velocities. An object is a free joint: 3 position values and 4 rotation values.
- Objects Layout variants may add objects and so shift the columns. The map is therefore built per scenario, never per base task.
- The laptop has no simulator source and no task files, so the map has to be built on the cluster.

**The rule, to be fixed before anyone looks at an object position (D-12).**

- **Irrecoverable step:** the first step t at which the logged position (body origin) of any goal object is more than 10 cm below the top surface of the table it started on. A goal object is a movable object named in the scenario's goal, receiving objects such as plates and the basket included. The arm works above the table and no LIBERO-10 goal is believed to lie below it (5.1 checks this), so such an object is out of play.
- It reads only the current state, not later steps or the outcome. The 10 cm is a margin chosen before any data, because an origin can sit at an object's base.
- **It is a lower bound.** Most failures may never meet it: a policy that keeps missing the grasp until time runs out has not made the task impossible. Those are reported as "never shown irrecoverable", with their count, and get no lead time. Running out of time is never counted as irrecoverable, since that would bring the clock back in (P5).
- Not covered, and named in the output: an object on the table but out of reach, toppled, or wedged; anything about doors, drawers and knobs.
- **Lead time** = irrecoverable step minus first-alarm step. The alarm at step t is computed before action t and `state[t]` is read after it, so a lead of 0 or less counts as no warning.

**Recovery time (description only, never in a verdict).** A lift is at least 10 steps in a row with a goal object 3 cm or more above its height at step 0. A recovery is a lift that ends and is followed by another lift of the same object; its length is the steps between the two. This labels dropped-and-regrasped time. It misses failed grasps that never lifted the object, and drops onto something 3 cm high or more. The 3 cm and 10 steps are judgement calls, fixed now.

- [C] **5.1 Read the simulator source (user, no GPU).** Done 2026-12-26; findings in PROGRESS, nothing breaks D-12. The orchestrator supplies read-only commands. They settle: what `get_sim_state` returns and in what order; how to get a joint's position address; how a scenario's goal and its objects are listed; the name of the table and where its top surface is, in each of the LIBERO-10 scenes; that no LIBERO-10 goal lies below it; whether an environment can be built without rendering. **Any answer that breaks the rule above comes back to the user before 5.2.**

- [x] **5.2 A script maps object names to state columns.**
  - New `scripts/hpc/map_objects.py`, run on the cluster. For each scenario in a finished log it builds the environment once, without a policy, and writes one JSON row: scenario key, state width, goal, and for each goal object its name, first column and table-top height. The log is only read; the map goes to a new file (I7).
  - It proves its own map: it loads logged states into the simulator, compares each object's position there with the mapped columns, and re-evaluates the goal against the logged `raw_success`.
  - It stops on: a state width that differs from the model's, a goal object with no free joint that is not a known fixture, a goal object that starts more than 5 cm below its table top (the height or the origin is not what D-12 assumes), a scenario that cannot be built, an output file that exists.
  - Files: the script, tests with a fake environment labelled from 5.1, IMPLEMENTATION.
  - Edge cases and patterns: 0-based against 1-based ids (P7); an extra object that shifts columns; a goal with two objects, or with a fixture only; inferred semantics (P13); silent skips (P8).
  - Tests: two scenarios of one base task with different columns get different maps; a map off by one column fails the position check; a width mismatch stops it.
  - Result impact: none. The hooks and the log format do not change.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **5.2b The map script lists objects that start off their table, and no longer stops on them.** Added 2026-12-27 after 5.3 stopped at task_index 1958, where the moka pot falls to the floor by step 2 (user: count them first, decide the D-12 treatment after).
  - A goal object is **off at the start** if its logged height (body origin) is more than 5 cm below its table top at any of the first 10 logged steps (0.5 s, judged too soon for the arm to have caused it). An episode shorter than 10 steps is checked over the steps it has.
  - Every object in the map gets `off_at_start` (true or false). The scenario stays in the map with every other check unchanged. This replaces 5.2's stop on a low start.
  - Per flagged object the output names the scenario, the object, the first step it was low, its height there and its table top. At the end it gives the count of flagged scenarios out of all, always, also when 0, and by base task and table top, so that a wrong table height (many flags at one height) stays visible.
  - It says nothing about objects that go low after step 10: the rule stays blind to drops.
  - Files: `scripts/hpc/map_objects.py`, `tests/test_t5_map.py`, IMPLEMENTATION, the task's BUILD_LOG with a new CLUSTER CHECK.
  - Tests: low at step 0; first low at steps 9 and 10 (0-based; only the first is flagged); exactly at and just past 5 cm; one of two objects low; a short episode; the count line at 0; the run goes on after a flagged scenario; a position mismatch still stops it.
  - Result impact: none. The logs, the gate and the E1 numbers do not change.

- [C] **5.3 CLUSTER CHECK: build the map (user, no GPU).** First the 16 scenarios of `e1_prove`, which also gives the time per scenario; then all 663. Pass if every scenario is mapped, every checked object position agrees to within 0.1 mm, and the goal agrees with `raw_success` on at least 99% of checked states (logged states are rounded to float32, so contact at the edge may flip). It prints no drop counts, so the rule stays blind.

- [x] **5.4 The analysis reports lead time and recovery time.**
  - New `scripts/analyze_lead.py`, taking the log and the map. It reuses the held-out alarms of 4.2 and `conformal.lead_time`, joined by (suite, index), never by position.
  - Scenarios with any goal object `off_at_start` in the map are left out of every lead-time and recovery figure, and are counted and named in the output, also when there are none (D-12, amended 2026-12-27). They stay in the alarm fit, so the alarms are exactly those of E1. A map row without `off_at_start` stops the script.
  - Lead time per score and for the timestep baseline, unseen-task row first: failures with an irrecoverable step; how many of them were warned before it, warned too late, never warned, or not judged, with Wilson intervals; the median and range of the lead among those warned; false alarms beside it.
  - Also printed: irrecoverable failures by family and base task, and the step at which they happen.
  - Recovery: the share of successes and of failures with at least one recovery, recoveries per episode, median length, and the share of time to success spent on them.
  - Files: the script, `redqueen/oracle.py` (the rule, since it reads privileged state), tests, IMPLEMENTATION, README, RESULTS.
  - Edge cases and patterns: irrecoverable at step 0; two objects falling; alarm at the same step; no alarm, stored as nan; a threshold that could not be fitted; a lift of 9 and of 10 steps, or still going at the end; a log scenario missing from the map; no irrecoverable failure at all (P2); the monitor never sees the state (P10).
  - Tests: an off-at-start failure and an off-at-start success change no figure except the left-out count, and are named; the alarms are identical with and without the exclusion; hand-made paths with known fall, alarm and lift steps; shuffling the map's rows changes nothing; the scores are identical with and without the map.
  - Result impact: a new quantity. No earlier number changes meaning, and the E1 verdict (D-11) is untouched.
  - Checkpoint: the suite passes; §11.6 lint.

- [C] **5.5 CLUSTER CHECK: lead time on `e1_full` (user, no GPU).** Run 2026-12-27: the second rule decides, too few to judge (2 of 537 failures; RESULTS). Judged by rules fixed now; the first that applies decides:
  - **An object comes back above the 10 cm line after the rule fired, or the episode succeeds:** the rule is wrong. Report no lead time and bring those episodes to the user.
  - **Fewer than 30 failures with an irrecoverable step:** too few to judge. Report the count, which is itself a finding: these failures are mostly not drops off the table.
  - **Otherwise:** report the warned share per score beside the timestep baseline's. Give a median lead only for a score that warned at least 10 failures. There is no pass mark and no "better than" claim.

- [x] **5.6 Two leftovers before the merge.** Approved by the user 2026-12-27 ("Fix, then merge").
  - **Cluster commands:** every command on the branch that tells the user to run `map_objects.py` with `MUJOCO_GL=osmesa` tries `egl` first, then `disabled`, and prints the one it used. `osmesa` failed on import on this cluster (job 57207694). Which of the other two worked in job 57228895 was not reported, so nothing may say. Records of what was run in the past stay as they are, with a note.
  - **Missing test:** a failed episode that touched the goal but never held it long enough must count as a failure in `analyze_lead.py`, and so stay out of the successes the alarm threshold is fitted on. The code is right today, so the test is proved by a mutant that takes "touched" for success.
  - Files: `dev/t5-lead-time/BUILD_LOG.md`, `tests/test_t5_lead.py`, and any other branch file that gives the `osmesa` command. No change to `redqueen/` or to what a script computes.
  - Result impact: none.
  - Checkpoint: the suite passes; the mutant fails the new test; §11.6 lint.

**Expect small numbers.** At this alarm level inconsistency caught 115 of 538 failures and disagreement 163. If 100 failures had an irrecoverable step and the alarms fell on them at the same rate, about 21 and 30 would be caught at all, and fewer in time.

**Gate T5:** 5.2 and 5.4 have a reviewer PASS; 5.1, 5.3 and 5.5 are answered, with the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-27; merged into `main` the same day.**

**Not in T5.** Logging the object map in new rollouts (worth doing before the next large run, but it changes the hooks and the log format); an out-of-reach or toppled rule; the failure-phase taxonomy (phase step 6), which can reuse the map; any change to the monitor, the alarm level, the oracle's success, the validity gate, the splits or the exam.

## T6: E0, does our setup reproduce the published SmolVLA numbers? (worktree `t6-e0`, branch `rq-t6-e0`, from `main`) — APPROVED 2026-12-27

**Why.** Every result so far uses perturbed tasks, where stable success is 19% (E1). Without an unperturbed run nobody can tell how much of that is the perturbations, the checkpoint, or a fault in our setup. DESIGN asks for E0 before the first release.

**What the sources say** (read 2026-12-27; web pages and public repositories, nothing run).

| Source | Checkpoint | Actions run per plan | Trials per suite | Spatial | Object | Goal | Long | Mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolVLA paper, Table 2 (arXiv 2506.01844) | the paper's own | 1 | 100 | 90 | 96 | 92 | 71 | 87.3 |
| User report, LeRobot issue 2354 (2025-11-01) | **ours**, `HuggingFaceVLA/smolvla_libero` | 1 | 100 | 73 | 91 | 83 | 43 | 72.5 |
| arXiv 2611.38676, Table 25 | `lerobot/smolvla_libero` | 10 | 500 | 75.4 | 92.8 | 89.0 | 70.6 | 82.0 |
| The same | the same | 50 | 500 | 58.8 | 69.0 | 77.6 | 46.8 | 63.1 |

- **Our checkpoint is not the paper's model.** Its config has an action expert 0.5 times the backbone's width and no cut to the first 16 backbone layers, and the file holds 605M parameters. The paper's main model has 450M, a width of 0.75 and 16 layers. The two public checkpoints are different weights (different SHA-256). DESIGN's "450M, reported at 87.3%" therefore describes the paper's model, not the one we run. No official score for our checkpoint was found; other users' partial reports for it, or probably for it, put Long at 38 to 51.
- **We replan every 10 actions; the paper and our checkpoint's config replan after every action.** In the paper's ablation 1 and 10 score alike (80.3 and 82.8) and 50 is far worse (51.8).
- **Published success counts the first frame the goal holds.** Ours needs 10 steps in a row. E0 reports both and compares only the first with published numbers.
- **The 40 original tasks can run in the installed LIBERO-plus.** At our pinned commit it holds their task files and start states, all identical by hash to stock LIBERO's, but it registers only the perturbed variants. 18 of the simulator's code files differ from stock LIBERO, so E0 tests our install, not stock LIBERO.
- **The MuJoCo version can move scores.** From 3.4.0 some stored start states settle differently (LeRobot issue 4390): Spatial task 5 (one SmolVLA fine-tune fell from 80% to 28% on it), and LIBERO-10 tasks 0, 1 and 7. **Ours is 3.8.1** (user, 2026-12-27), so it is affected. This probably also touches E1 and E2, by an amount nobody has measured.

**Design.** Two arms on the original 40 tasks, with our hooks on, K=4 and seed 1000:

- **Arm P (the paper's protocol):** replan after every action, start states 0 to 9 of each task: 400 episodes. Only this arm is judged.
- **Arm R (our protocol):** replan every 10 actions, start states 0 to 29 of each task: 1200 episodes. Description only.
- DESIGN says 10 episodes per task and 3 seeds. LeRobot starts trial i from stored state i whatever the seed, so three seeds would repeat the same 10 starts. Arm R uses 30 different starts for the same cost.
- **Cost, estimated from the calibration timings:** at most about 13 GPU-hours for arm P and 7 for arm R, if every episode fails; less with successes. Split by arm and suite into 8 jobs; the longest is about 5 hours.

**The verdict, fixed now.** The number judged is arm P's first-frame success, averaged over the four suites with equal weight. The first rule that applies decides:

1. **An episode is missing or crashed, or a check of 6.4 fails:** no verdict. (Crashes added 2026-12-28 by the user, before any E0 data; D-13.)
2. **77.3% or more** (at most 10 points under the paper, DESIGN's line): our setup is in line with the paper.
3. **62.5% or more** (at most 10 points under the user report for our checkpoint): below the paper, in line with what another user got from this checkpoint. That is no evidence of a fault in our setup, and it does not prove there is none.
4. **Below 62.5%:** our setup is suspect. Nothing new is run on it until the cause is found, and the E1 and E2 entries get a caveat.

An interval that resamples whole tasks is printed beside the number. If it crosses one of the lines, the entry says the verdict is not settled by this run. Any suite more than 20 points under the user report is named for a closer look, whatever the verdict. The yardstick in rule 3 is one user's run of 100 trials per suite, so it is weak.

- [x] **6.1 Read the installed versions (user, no GPU).** Done 2026-12-27: MuJoCo 3.8.1, robosuite 1.4.1, LeRobot 0.7.1; step limits 280, 280, 300, 520, read in LeRobot's source at `e581c1d`; the checkpoint's hash equals the public one (`71d9563c...`, snapshot `6721902`); 10 original start-state files on disk per suite. The original task files (BDDL) and the checkpoint's config on disk were not listed; 6.2 stops on a missing file. **MuJoCo stays at 3.8.1 (user, 2026-12-27).**

- [x] **6.2 Run the original tasks through the existing launcher.** Done 2026-12-27 (`099e7e7`).
  - `run_eval.py --original-tasks` registers a suite's 10 original tasks, in stock LIBERO's order, in place of its variants, for that process only. New `scripts/hpc/e0.sbatch` runs one arm and one suite per array task and refuses an existing directory (I7).
  - Every row records `original_tasks`, the start-state number and the replanning interval. Task 0 of the originals and variant 0 are different scenarios with the same `(suite, index)`, so every script that looks up variants must refuse such rows (I5, P7); `summarize_rollouts.py` would mislabel them today.
  - Files: `run_eval.py`, the hooks and recorder only for the new fields, `check_logs.py`, `e0.sbatch`, the scripts that must refuse, tests, IMPLEMENTATION, RESULTS.
  - Edge cases and patterns: variants still registered without the flag; an unknown suite; a missing file; several episodes per task, never run here before; start states that skip or repeat after a success; the sealed exam stays out of reach (I1).
  - Result impact: BREAKS LOG FORMAT (new fields). No earlier number changes meaning.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **6.3 The analysis.** New `scripts/analyze_e0.py`. Done 2026-12-28 (`d32067f`).
  - Per arm and suite: first-frame and stable success with Wilson intervals, beside the table above; the equal-weight mean with its task-resampled interval; the verdict; per-task rates.
  - The four tasks whose start states settle differently from MuJoCo 3.4.0 on (Spatial 5, LIBERO-10 0, 1 and 7) are also listed separately. They stay in the judged mean.
  - Arm P against arm R on the 400 shared starts: difference and exact McNemar.
  - Invalid episodes are counted with reasons. Published numbers drop none, so if there are any the mean is also given with them included, and the verdict uses that one. A crashed episode is different: it stops the verdict (rule 1).
  - Tests: each verdict line at, just above and just below it; a missing episode and a repeated start state stop the verdict; first-frame and stable success kept apart; equal weights with unequal suites; pairs matched by (suite, task, start state), never by position.
  - Result impact: a new quantity.
  - Checkpoint: the suite passes; §11.6 lint.

- [x] **6.3b Name the GPUs (approved by the user 2026-12-28).** Done 2026-12-28 (`1c4c85f`). After 6.3, since it changes the same script.
  - `analyze_e0.py` prints the GPU type per arm and suite, from the `gpu` field every row already has, and warns if the run used more than one type, naming which arm and suite ran on which. A row with no GPU recorded is flagged, never taken as a match.
  - A warning only: the verdict and its rules do not change.
  - Tests: one type; two types across jobs; two types within one job; a missing or empty value; the verdict is the same with and without the warning.
  - Result impact: none. Checkpoint: the suite passes; §11.6 lint.

- [x] **6.4 CLUSTER CHECK (user, GPU).** Done 2026-12-28: trial passed (its nearest-state rule was replaced, PROGRESS), full run 66.0%, rule 3, not settled (RESULTS). First a trial, 2 episodes per task in both arms (160 episodes), to check that the original tasks load with clean instructions, that start states 0 and 1 are used and differ, that the step limits hold, and the time per episode. Its success rates are not read as a result. Then the full run, judged by the rules above.

**Gate T6:** 6.2 and 6.3 have a reviewer PASS; 6.1 and 6.4 are answered, with the result in RESULTS.md. Then the user decides on the merge. **Met 2026-12-28; merged into `main` the same day.**

**Decided with the approval** (user, 2026-12-27: the recommended choice in both; D-13):

- **Which checkpoint.** Ours only, since E1 and E2 used it. `lerobot/smolvla_libero` is closer to the paper's model and has the better-documented score; adding it means a download of about 0.9 GB and up to 20 more GPU-hours. It matters more for E3, which fine-tunes.
- **Arm R's starts.** 30 different ones, against DESIGN's 3 seeds on the same 10.

DESIGN's description of the checkpoint and its E0 row were corrected with the approval.

**Not in T6.** Stock LIBERO in its own environment, and an arm without our hooks: both are the first diagnostics if rule 4 applies. LIBERO-90; the other checkpoint; any perturbed task; any change to the oracle, the validity gate, the splits or the exam.

## T7: a test suite under one minute (worktree `t7-fast-tests`, branch `rq-t7-fast-tests`, from `rq-t6-e0`) — APPROVED 2026-12-27

**Why.** ENGINEERING §3.2 asks for a suite under a minute. It took 77 to 98 s on 2026-12-27, and the T6 tests add to it, so the branch starts from T6's. It goes back into `rq-t6-e0` after a reviewer PASS after which it was to reach `main` with T6. T6 was merged without it on 2026-12-28, with T7 paused by the user, so T7 goes into `main` on its own.

- [ ] **7.1 Cut the repeated work.**
  - Measure first (`pytest --durations`), and record where the time goes. The expected cause is one torch import per fake job in the tests that run a job script end to end.
  - Remove the repeated cost: for example share one job run between tests that only read its output, or stop importing torch where the test does not need it. A test that needs a separate process keeps it.
  - No test is deleted, skipped, marked slow or loosened, and none stops running the code it runs today. No new dependency.
  - Change production code only if a lazy import is the plain fix and behaviour stays the same.
  - Checkpoint: the same tests by name pass before and after; the full suite takes under 60 s in three runs in a row, times recorded; the mutants earlier BUILD_LOGs name for every changed test are still caught; §11.6 lint.
  - Result impact: none.

## T9: draft a LeRobot PR for its LIBERO-plus MuJoCo version (worktree `t9-mujoco-pin`, branch `rq-t9-mujoco-pin`) — APPROVED 2026-12-29

**Why.** From MuJoCo 3.4.0 some stored LIBERO start states settle differently (LeRobot issue 4390). Plain LIBERO is fixed (`hf-libero` 0.1.6 requires a version below 3.4). At LeRobot `bba596a` the LIBERO-plus image still pins 3.7.0 and the LIBERO-plus guide names no version (read 2026-12-29). LIBERO-plus uses the same stored states.

- [x] **9.1 Draft, post nothing.** Done 2026-12-29, `338cf5f` (reviewer PASS, 3rd try; 822 tests). Files under `dev/t9-mujoco-pin/`: the patch (image pinned to 3.3.1, as the plain LIBERO image; the guide's install command), a no-policy settle check, the PR text. No Red Queen code changes.
- [x] **9.2 CLUSTER CHECK (user, CPU).** PASS 2026-12-29, job 57563306. The user opened LeRobot PR 5927 the same day. The settle check under 3.3.1, 3.3.7, 3.7.0 and 3.8.1. Its pass rule is fixed before the run.

Posting anything on GitHub needs the user's explicit yes, after 9.2. Result impact: none on our numbers, but it showed that our own MuJoCo 3.8.1 changes the start of `libero_10` tasks 0, 1 and 7 (PROGRESS, Start-scene check).

## T10: start-scene check, did E1 and E2 start from the scenes their labels claim? (worktree `t10-start-scenes`, branch `rq-t10-start-scenes`, from `main`) — APPROVED 2026-12-29

**Why.** Two faults were found on 2026-12-29 (PROGRESS, "Start-scene check"): the reset throws some objects into the air in LIBERO-10 tasks 0, 1 and 7, and the "Robot Initial States" family probably starts in the unperturbed arm pose. Neither has been measured in our logs, and T8 would publish E1 and E2 without knowing. T8 waits for this task. No new rollouts and no GPU.

**What is known** (code survey, 2026-12-29).

- **Exposure:** 160 of E1's 663 scenarios are variants of tasks 0, 1 and 7 (53, 52 and 55). 208 are Robot Initial States, 62 of them inside those three tasks. E2 drew from the same 663.
- **The first logged state is 11 control steps after the stored state is loaded** (10 waiting steps and the first action, about 0.55 s). The stored state and the waiting steps are not in the log.
- **The T5 object map does not help with ketchup:** it holds only objects the goal names. The script's way of building a scene and finding columns can be reused.
- **Robot scenarios load their base task's stored state.** LeRobot cuts the `_view_..._initstate_N` part of the name when it picks the file, and loads the state after the reset that sets the arm.
- That the arm's joints are the first columns is assumed, not proven. The script must look the joints up by name.

**The rules, fixed before anyone runs them on E1 or E2 (D-14).**

- **Dropped at the start:** a movable object whose highest point in logged rows 0 to 9 is more than 5 cm above its lowest point in rows 0 to 19 (one second). A scenario is affected if any of its objects is. That one second is too soon for the arm to be the cause is a judgement, as in D-12.
- **Moved by the reset:** an object more than 5 cm sideways from its stored position at row 0. This catches one that landed before the log starts. Listed separately from the drops.
- **Off its table:** more than 5 cm below the table top at row 19, for every movable object, not only goal objects.
- **Arm pose:** for each scenario the script takes the seven arm joint angles twice, after the environment's reset (the pose LIBERO-plus asked for) and after the stored state is loaded. The logged row 0 is compared with both. It is **judged** only if the two poses are at least three times as far apart as row 0 is from the nearer one; otherwise it is "cannot tell". Distance is the root of the summed squared joint differences.

- [ ] **10.1 A script records every scene's start.**
  - **Goal:** new `scripts/hpc/map_starts.py` writes one JSON row per logged scenario: every movable object's name, columns, table top, stored position and whether the goal names it; the arm joints' columns; the arm pose after the reset and after the load; the MuJoCo version.
  - **Approach:** a sibling of `map_objects.py`, sharing its scene building and log loading. Changing `map_objects.py` itself would alter the map T5's results rest on. The stored state is chosen as LeRobot does it, by the row's `init_state_id`, through LeRobot's own function if it can be imported there.
  - **It proves its own columns** as T5 did: logged states loaded into the simulator must give the mapped object positions to within 0.1 mm, and the arm angles likewise.
  - **It stops on:** a state width that differs from the log's, another task name at that index, an arm joint not found, a scenario that cannot be built, an output file that exists.
  - **Files:** the script, `map_objects.py` only if a helper must move to be shared (its output stays byte-identical), tests, IMPLEMENTATION.
  - **Edge cases and patterns:** 0-based against 1-based ids (P7); an extra object that shifts columns; layout variants with their own stored state; a scene with no movable object; inferred simulator behaviour labelled UNVERIFIED (P13); silent skips (P8).
  - **Tests:** a fake scene whose load overwrites the arm and one whose load does not give different rows; robot joints that are not first in the state are still found; a map off by one column stops it; an `init_state_id` other than 0 picks that state.
  - **Result impact:** none. **Checkpoint:** the suite passes; §11.6 lint.

- [ ] **10.2 The analysis applies the rules.**
  - **Goal:** new `scripts/analyze_starts.py`, taking a log (E1, or one E2 arm) and the map from 10.1, joined by `(suite, index)`. numpy only.
  - **Objects:** affected scenarios by base task and family, each object with its height at row 0 and row 19, whether a goal object is among them, and stable success for affected and unaffected scenarios within each base task, with Wilson intervals.
  - **Arm:** per family, how many start nearest the stored pose, nearest the reset pose, or cannot be told. The other families are the control: for them the script also prints how far apart the two poses are.
  - **E1 without the affected scenarios:** D-11's headline, interval and p for the three scores, calling the existing code. Description only.
  - **E2:** affected scenarios and failures among them, per arm. The lift is **not** recomputed: the adversary chose its next batch from those outcomes, so dropping them afterwards gives no valid lift.
  - **Files:** the script, the rules in `redqueen/oracle.py` beside D-12's, tests, IMPLEMENTATION, README, RESULTS.
  - **Edge cases and patterns:** no affected scenario at all, or every one in a task (P2); an episode shorter than 20 rows, counted and named; exactly 5 cm and just past it; exactly the 3-times ratio; a non-finite height; a logged scenario missing from the map stops it; no monitor score sees the state (P10).
  - **Tests:** hand-made paths that fall, rest, rise late or are lifted; a ketchup-like object that no goal names is caught; shuffled map rows change nothing; with nothing affected, the E1 numbers equal `analyze_monitor.py`'s.
  - **Result impact:** a new quantity. No earlier number changes meaning. **Checkpoint:** the suite passes; §11.6 lint.

- [ ] **10.3 CLUSTER CHECK (user, CPU).** Three parts, in order.
  - **Trial:** the map on the 16 scenarios of `e1_prove`. Pass if every column check holds. No start result is read from it.
  - **Map:** all 663 of `e1_full`. T5's map took 25 minutes for the same scenes; this one does a little more per scene.
  - **Analysis:** `e1_full`, then each arm of `t3_full` with the same map. An E2 scenario that is not in the map stops it.
  - **The instrument must fire (P1):** T9 saw `ketchup_1` in the air after the waiting steps in tasks 0, 1 and 7. If no Language or Light variant of those tasks is affected, the rule or the map is wrong, or E1 did not run on MuJoCo 3.8.1. No result is reported until that is explained.

**How the results are read, fixed now.**

- **Objects.** None affected outside that check's failure: nothing to add. Any affected: E1 and E2 get a caveat in RESULTS with the counts. If a score's verdict differs without the affected scenarios, the release says so beside it. D-11's verdict is not replaced, and since fewer scenarios also mean less power, a lost verdict is not proof that the objects caused it.
- **Arm.** Of the Robot scenarios that can be judged, at least 95% nearest the stored pose: the label is false, and the release calls the family "unperturbed arm start" in E1 and E2. At least 95% nearest the reset pose: the label holds. Anything between, or fewer than 150 of 208 judged: not settled, back to the user with the list.
- **It cannot say whether the thrown objects changed the success rate.** Whole base tasks are affected, so task and fault are mixed. That needs rollouts under an older MuJoCo.

**If the Robot label is false, it reaches past E1 and E2.** The family is one of the four in the loop, so exam tiers A and B would hold scenarios with a perturbation that never happens. The exam is not touched in this task (I1). What to do about it is a decision for the user, needed before the first exam query and not before T8.

**Cost, estimated:** under an hour of one CPU node.

**Gate T10:** 10.1 and 10.2 have a reviewer PASS; 10.3 is answered, with the result in RESULTS.md. Then the user decides on the merge, and T8 is planned.

**Not in T10.** Rerunning anything under another MuJoCo; fixing LIBERO-plus's reset order; the exam, the splits, the validity gate or the hooks; E0's tasks, which RESULTS already lists separately (Spatial 8 is a sentence for T8); the 360 px image size, a limitation to state in T8.

## Next tasks (to be planned after T0 and the open questions)

Follow-ups found during T0 (proposed, not approved): `analyze_monitor.py` still drops rows the validity gate rejected without counting them or giving reasons (I3; a stderr line would leave the table unchanged); its missing-file test would not catch counting by distinct file name (reviewer nit, 0.3); `search.py`'s refusal does not catch leftover `episodes/*.npz` or `lerobot/round*` without an `episodes.jsonl`, and no test repeats a scenario within one batch (reviewer nits, 0.4). Two 0.6 tests grep source text (reviewer nits, 0.6). `sample_ids.py --suite <unknown>` prints `[]` silently (builder note, 0.6). `pyproject.toml`'s dev extra lacks torch, so without it `pytest` stops at collection (T0 merge audit). `docs/IMPLEMENTATION.md` ("Tests") and a comment in `tests/test_t1_hook_check.py` still call "unhooked success means the predicate fired" unverified; T1/1.3 run A closed it (T1 merge audit). Cleaning leaves a stray "moved" at the end of 187 LIBERO-Goal Objects Layout instructions (for example id 1913), and the test regex misses it; no LIBERO-10 name is affected (T2 research).

From DESIGN §Phase plan, in order: T1, then the E1/E2 reruns; step 4's irrecoverable-failure rule for lead time; step 5's feature probe with a task-level split; step 6's failure map and phase taxonomy; step 7's first release with E0. **Chosen next by the user, 2026-12-28: step 7, the first release, as T8, ahead of steps 5 and 6. Its steps are still to be written and approved.**

## Change log

- 2026-12-22 v0.1: first draft; T0 from the audit.
- 2026-12-22 v0.2: T0 done and merged; T1 proposed.
- 2026-12-23 v0.3: T1 done and merged.
- 2026-12-23 v0.4: T2 proposed.
- 2026-12-23 v0.5: T2 approved.
- 2026-12-23 v0.6: T2 done and merged.
- 2026-12-23 v0.7: T3 proposed.
- 2026-12-23 v0.8: T3 approved.
- 2026-12-24 v0.9: T3 done and merged; T4 (the E1 rerun) proposed.
- 2026-12-24 v0.10: T4 approved.
- 2026-12-24 v0.11: T4 gains 4.5 (time to act) and 4.6 (failure type, overdue, elapsed time) at the user's request.
- 2026-12-24 v0.12: T4's verdict compares within family and base task (D-11), before any E1 data.
- 2026-12-26 v0.13: T5 (lead time and recovery time) proposed.
- 2026-12-26 v0.14: T5 approved.
- 2026-12-26 v0.15: D-12 fires 10 cm below the table top; 5.2 checks starting heights.
- 2026-12-27 v0.16: 5.2b added, scenes broken from the start left out of 5.4 (D-12 amended); 5.5 run, Gate T5 met.
- 2026-12-27 v0.17: 5.6 added, two leftovers before the merge.
- 2026-12-27 v0.18: T5 done and merged.
- 2026-12-27 v0.19: T6 (E0) proposed.
- 2026-12-27 v0.20: T6 approved; 6.1 partly done.
- 2026-12-28 v0.23: a crashed episode means no verdict (rule 1); 6.3b (GPU types) added.
- 2026-12-27 v0.22: 6.2 done; T7 (faster tests) approved and planned.
- 2026-12-27 v0.21: 6.1 done, MuJoCo stays at 3.8.1; 6.3 lists the four affected tasks separately.
- 2026-12-28 v0.24: T6 done and merged; T7 paused; the first release chosen as T8, not planned yet.
- 2026-12-29 v0.25: T10 (start-scene check) proposed, ahead of T8.
- 2026-12-29 v0.26: T10 approved (D-14).
