# T1 build log (t1-hook-check)

## Step 1.2 micro-plan (base 5dcbcfe)

Files
- `scripts/compare_hooks.py` (new): `load_saved_ids`, `load_unhooked`, `load_hooked`, `check_ids`, `diff_interval`, `plan_rule`, `main`.
- `scripts/hpc/hook_check.sbatch` (new): draw ids once, run.txt with commit, `run()` for both arms, check_logs, compare.
- `tests/test_t1_hook_check.py` (new).
- `tests/test_t0_job_scripts.py`: its option guard must know `--seed` (a lerobot-eval flag that run_eval.py forwards).
- `docs/IMPLEMENTATION.md`: script tables, tests paragraph.
- Untouched: `redqueen/lerobot_hooks.py`, `scripts/hpc/run_eval.py`, `configs/`, other job scripts. No callers of the new files exist.

At risk: I5/P7 (pair by (suite, registry index), never by position), I6 (protocol printed beside the numbers), I7/P12 (fresh run dir),
I8/P15 (Wilson, n, McNemar, small-run wording), P2 (zero-width bootstrap when no pair disagrees), P4 (cleaning on in both arms: banner lines printed),
P8 (dropped pairs counted by reason), P13 (unhooked success = predicate fired once is inferred: CLUSTER CHECK reads the source).

Edge cases (section 5): zero valid pairs (error); N=2; fewer ids from the sampler than N (error before GPU time); missing/extra/duplicate id, both arms
agreeing with each other but not with the saved list, another suite; touched not held; invalid (one or two reasons); boundaries 5/6 per 100, scaled for 95;
89/90 valid pairs; existing run dir; either arm, the check or the analysis failing.

Worked examples
- libero_10 task id 325 -> registry index 324 = `--env.task_ids` 324 = eval_info `task_id` 324 = episodes `task_index` 324.
- predicate true at step 4 only: first_success_step 4, stable_step none -> touched, not held. True on steps 4..13 with hold 10: stable_step 13, steps 14.
- ids [324, 366, 441]: unhooked {F, T, T}, hooked first {-, 4, -} -> neither 324, both 366, unhooked only 441.
- rule: 100 valid pairs, unhooked 5 and p >= 0.05 -> too few; 6 -> no effect. 95 pairs: 4 -> too few (4 <= 4.75), 5 -> no effect.
  unhooked 0, hooked only 6: p = 2/64 = 0.031 -> hooked higher (significance is read before the 5/100 test).

Impact (section 7): none. New job and analysis; no logged number or log format changes.

## Step 1.2 result

Files: `scripts/compare_hooks.py`, `scripts/hpc/hook_check.sbatch`, `tests/test_t1_hook_check.py` (44 tests), `tests/test_t0_job_scripts.py`
(`--seed` added to the option guard as `LEROBOT_FLAGS`), `docs/IMPLEMENTATION.md`. No RESULTS entry: no number changes meaning (section 7: none).

Failing first: the tests against empty skeletons of the two scripts: 43 failed (`ValueError: not enough values to unpack (expected 1, got 0)`:
no report line; the id-mismatch cases `assert (0 != 0)`). The end-to-end job test (real sampler, check_logs, compare_hooks; fake lerobot-eval) was
written after the code; it is backed by the mutant `job-output-dir-moved`.

Checks: import check inside the worktree; full suite 157 passed (12 to 20 s); `bash -n` ok; `py_compile` ok; ruff gate clean on the 3 Python files.
`run_eval.py`'s argparse, rebuilt from its source, passes `--seed=7` through to lerobot-eval.

Mutants (scratch copies outside the worktree), all caught, 25 of 25:
- compare_hooks: stable counted as touched; paired by position; arms checked only against each other; invalid pairs kept; discordant counts
  swapped; 5-per-100 read before significance; `<` for `<=`; threshold not scaled; no pipeline guard; unpaired bootstrap; suite ignored;
  only the first episode of a task read; no duplicate check.
- hook_check.sbatch: arm seeds differ; sample seed follows SEED=0; ids redrawn for the hooked arm; run dir reused; check failure swallowed;
  check failure stops the analysis; analysis failure swallowed; arm failure ignored; no id-count check; output dir moved; unhooked arm given
  `--raw-language`; unhooked arm given `--log-dir`.

Decisions for later builders:
- Run layout: `ids.json`, `run.txt`, `unhooked/lerobot/eval_info.json`, `hooked/episodes.jsonl`, `check_logs.txt`, `compare.txt`.
- Defaults: SAMPLE_SEED 1 (100 distinct ids, 3 shared with the SEED=0 twenty), EVAL_SEED 1000. NAS=10, K=4, stable 10 are fixed in the job
  (not env vars), so a stray exported `K` or `NAS` cannot change the protocol. A K=1 arm would need a job edit, and check_logs.py fails K=1.
- "Much smaller than 100" is coded as fewer than 90 valid pairs (`MIN_VERDICT_PAIRS`).
- The test job stubs are shell functions in the stubbed env.sh: a new executable per test costs about 0.4 s on macOS.

CLUSTER CHECK T1/1.3: the block of this first pass was replaced; the current one is at the end of this file.

## Step 1.2 retry 1 (reviewer FAIL, four blockers; base 5dcbcfe)

1. `tests/test_t0_job_scripts.py`: `LEROBOT_FLAGS` is now per script, `--seed` exempt on `run_eval.py` lines only; new test
   `test_seed_is_lerobots_only_on_run_eval_lines` (failed first: `assert [] == ['search.py: --seed']`).
2. `tests/test_t1_hook_check.py`: a "solved" fixture episode now holds the predicate (held 1, dropped), and the invalid-pairs test asserts
   `stable success ... 0/2`. No code change: the code was already right, the test could not see it.
3. CLUSTER CHECK item 7 and FAIL IF rewritten (below). The rule as written was applied to pair lines from the real patched step, recorder and
   `pair_line` (scratch script, fake LiberoEnv of test_core): held, no success, first true on step 520 (first 519), done off the predicate with and
   without an earlier touch, ended on the first success frame, solved at reset: 9 of 9 judged as intended.
4. `hook_check.sbatch` writes `submit dir: $(pwd -P)` to run.txt; `compare_hooks.py` prints the resolved import path. Physical on both sides,
   because `$PWD` can go through a symlink and the editable install's path may not. The job never changes directory (no `cd` or `--chdir` in it
   or env.sh), and SLURM starts it in the submit directory, so this is the clone submitted from. Two new tests and one new line in the record
   test (all three failed first: no `submit dir:` line; the import path went through the link).

Also: test count in IMPLEMENTATION 157 -> 160, and `run.txt` there now names the directory.
Mutants (scratch copies), all 6 caught: search.py `--seed` renamed (reviewer 1); stable success over `saved`, with denominator `n` and with
`len(saved)` (reviewer 2); `$PWD` for `pwd -P`; no `submit dir` line; unresolved import path.
Checks: see the end of this section.

CLUSTER CHECK T1/1.3
PURPOSE: (1) the job runs end to end on the real stack with both arms on the same scenarios and protocol; (2) unhooked "success" means the
predicate fired at least once, the premise of the comparison (read off LiberoEnv.step); (3) then the PLAN T1/1.3 comparison itself.
SETUP (needs rq-t1-hook-check pushed to origin; in the clone redqueen was pip-installed from, with RQ_ROOT set):
  git fetch origin && git checkout rq-t1-hook-check && git pull --ff-only && git rev-parse HEAD
COMMAND A (proving run, do this first):
  sbatch <your --account/--qos/--partition/--gres flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=2,TAG=t1_proving scripts/hpc/hook_check.sbatch
  grep -rnE "def step|check_success|is_success|terminated|done|self\.reset\(" --include=libero.py $RQ_ROOT/src/lerobot/src/lerobot
COMMAND B (only after A passes):
  sbatch <your --account/--qos/--partition/--gres flags> --export=ALL,RQ_ROOT=$RQ_ROOT,N=100,TAG=t1_n100 scripts/hpc/hook_check.sbatch
RUN LENGTH: A: 4 episodes, about 5 min with two model loads. B: 200 episodes at about 31 s, about 1 h 45 min plus loads; job limit 4 h.
PASS IF, for A with N=2 and for B with N=100 (1 to 9 from the slurm file, 10 from the grep):
  1. there is a line `job OK: <dir>` (the script prints it last) and no `FAILED:` line;
  2. `commit:` is the hash SETUP printed (the T1/1.2 checkpoint); `uncommitted changes to tracked files: none`;
     `lerobot commit: e581c1d5701f846788662079d4ac08835c96def9`; `sample seed: 1`; `eval seed: 1000`; `n_action_steps: 10`;
     `K (hooked arm): 4`; `stable steps (hooked arm): 10`; `redqueen imported from:` is exactly the `submit dir:` path followed by
     `/redqueen/__init__.py`;
  3. `unhooked: clean-language: rewrote M instructions` and `hooked: clean-language: rewrote M instructions` with the same M > 0; one
     `hooked: red-queen logging:` line and no `unhooked: red-queen logging:` line;
  4. `checked N of N episodes in 1 episodes.jsonl` and `OK: logs carry chunks, features and state`;
  5. `ids: N saved; unhooked N, hooked N, all match`; `hooked protocol: k_samples [4], stable_steps [10], clean_language [True]`;
     `hooked lerobot args:` contains `--seed=1000`, `--policy.n_action_steps=10`, `--env.task=libero_10`, `--eval.batch_size=1`;
  6. exactly N lines start with `pair libero_10 `, their ids being (A) 1364 and 2111 or (B) the list below;
  7. every `pair` line without DROPPED has calls = steps/10 rounded up, and is one of:
       (a) `held 1`: first and stable are numbers, stable - first >= 9, steps = stable + 1;
       (b) `held 0`, `stable -`, `steps 520`: any first (`-` or 0 to 519; `first 519` is the predicate firing first on the last step);
       (c) `held 0`, `stable -`, steps below 520, and first is `-` or below steps - 1: LIBERO said `done` without the predicate. Allowed:
           count these lines and report the count with the result. But two or more (c) lines and no (b) line means a step limit below
           520, not a `done`, and fails.
     DROPPED lines are not held to this item; item 8 counts them;
  8. `valid pairs: V   dropped invalid pairs: D {reasons}` with V + D = N, the four `paired:` counts add up to V, and in B V >= 90;
  9. `PLAN 1.3 rule:` says PIPELINE CHECK in A, and in B one of HOOKED LOWER, HOOKED HIGHER, TOO FEW SUCCESSES, NO EFFECT DETECTED
     (whichever it is, that is the result, not a failure);
  10. (A only) in the grep, `def step` sets is_success from check_success and ends the episode (terminated) on done or is_success.
FAIL IF: any of 1 to 9 (in B) or 1 to 10 (in A) does not hold. In particular: a `FAILED:` line, `the arms cannot be paired`, `the sampler
returned`, an eval.log tail; a `pair` line without DROPPED that is `held 0` with steps below 520 and first = steps - 1 (the episode ended on the
first success frame, so the hold was never possible), or with steps above 520; two or more (c) lines and no (b) line. For 10: if `step` does not
end the episode on is_success, unhooked success is not "touched"; do not run B, and T1's measure is reconsidered.
STAYS UNVERIFIED: that the two arms draw the same policy noise for the same seed (K=4 draws four chunks, so they are expected to differ; the
pairing is by scenario only, and some disagreeing ids are expected even with no hook effect). A (c) line cannot show on which frame the episode
ended beyond first < steps - 1; that the hooks end an episode only on stable success or a `done` without the predicate is what
`redqueen/lerobot_hooks.py` does and Tier L tests on a fake env.
PASTE BACK: the whole of slurm-rq-hookcheck-<jobid>.out from the directory you submitted from (it holds the commit, both arms' banners, the log
check and the full report), and for A also the output of the grep. If the job died, the same file.
B's ids (100): 290,295,328,338,345,371,372,380,391,411,412,428,429,432,433,451,477,498,504,526,527,537,553,556,581,619,632,647,653,1102,1105,1127,1148,1158,1159,1208,1225,1237,1277,1279,1281,1288,1294,1310,1311,1314,1316,1317,1329,1348,1358,1364,1373,1381,1400,1453,1456,1471,1477,1940,1951,1954,1961,1972,2000,2010,2032,2063,2071,2073,2077,2079,2100,2111,2115,2119,2131,2185,2197,2199,2241,2250,2265,2268,2272,2294,2307,2309,2338,2339,2360,2438,2443,2456,2470,2480,2498,2499,2511,2517

Retry 1 checks: import check inside the worktree; full suite 160 passed; ruff gate clean on the 3 Python files; `py_compile` ok;
`bash -n scripts/hpc/hook_check.sbatch` ok. `redqueen/lerobot_hooks.py`, `run_eval.py`, `search.py` and `configs/` untouched. Nothing committed.
