# Plan: tasks, steps and checkpoints

**Status:** v0.6 (2026-12-23). Only steps that [../PROGRESS.md](../PROGRESS.md) lists as approved may run. Everything below is **proposed** until the user approves it.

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

## Next tasks (to be planned after T0 and the open questions)

Follow-ups found during T0 (proposed, not approved): `analyze_monitor.py` still drops rows the validity gate rejected without counting them or giving reasons (I3; a stderr line would leave the table unchanged); its missing-file test would not catch counting by distinct file name (reviewer nit, 0.3); `search.py`'s refusal does not catch leftover `episodes/*.npz` or `lerobot/round*` without an `episodes.jsonl`, and no test repeats a scenario within one batch (reviewer nits, 0.4). `analyze_search.py`'s docstring wrongly says `raw hits` was called "touched" in RESULTS 2026-12-02; two 0.6 tests grep source text (reviewer nits, 0.6). `sample_ids.py --suite <unknown>` prints `[]` silently (builder note, 0.6). `pyproject.toml`'s dev extra lacks torch, so without it `pytest` stops at collection (T0 merge audit). `docs/IMPLEMENTATION.md` ("Tests") and a comment in `tests/test_t1_hook_check.py` still call "unhooked success means the predicate fired" unverified; T1/1.3 run A closed it (T1 merge audit). Cleaning leaves a stray "moved" at the end of 187 LIBERO-Goal Objects Layout instructions (for example id 1913), and the test regex misses it; no LIBERO-10 name is affected (T2 research).

From DESIGN §Phase plan, in order: T1, then the E1/E2 reruns; step 4's irrecoverable-failure rule for lead time; step 5's feature probe with a task-level split; step 6's failure map and phase taxonomy; step 7's first release with E0.

## Change log

- 2026-12-22 v0.1: first draft; T0 from the audit.
- 2026-12-22 v0.2: T0 done and merged; T1 proposed.
- 2026-12-23 v0.3: T1 done and merged.
- 2026-12-23 v0.4: T2 proposed.
- 2026-12-23 v0.5: T2 approved.
- 2026-12-23 v0.6: T2 done and merged.
