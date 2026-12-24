# T4 build log

## Step 4.1: the rollout job runs a fixed, recorded, non-overlapping set of scenarios

Base: e520fab. Import check: redqueen resolves to the worktree. Suite before changes: 322 passed, 56 s.

### Micro-plan

Files:
- `scripts/sample_ids.py`: opt-in `--drop-defective` (per suite, `splits.drop_defective`, before level/family filters);
  lists dropped ids on stderr; with the flag, `--n` above what is left is an error. Default output unchanged.
- `scripts/hpc/rollout.sbatch`: NSHARDS (required for an array job; never SLURM_ARRAY_TASK_COUNT), EVAL_SEED
  (`--seed`), `--drop-defective`, refuses an existing shard directory, saves ids.json / variants.tsv / run.txt,
  refuses an empty shard, draws before it creates the directory, marks rows `--experiment E1`.
- `scripts/hpc/run_eval.py`: records `eval_seed` from the `--seed=` it forwards; `--experiment` goes on the rows.
- `scripts/check_logs.py`: E1 rows need eval_seed like E2 rows; E1 seeds must also agree across shard files.
- README (the rollout command needs NSHARDS), IMPLEMENTATION, RESULTS, tests (`tests/test_t4_rollout.py`,
  git stub and RQ_SRC in `tests/test_t0_job_scripts.py::run_sbatch`).

Why a marker (`experiment` = "E1"): check_logs cannot otherwise tell a new E1 log that lost the seed from an older
rollout log or a T1/T2 log, none of which has `eval_seed`.

Invariants and patterns: I5/P7 (1-based ids 1401, 1292 are registry indices 1400, 1291), I6 (seed recorded),
I7/P12 (no shared directory), P8 (missing id to drop raises; empty shard raises), P9 (README, job header),
I1 (open splits only, unchanged).

Edge cases (§5): N above the pool; N < NSHARDS (empty shard); index outside NSHARDS; NSHARDS unset/0/non-number;
non-array submission with NSHARDS > 1; existing (also empty) directory; failed draw leaves no directory;
rows without the seed, mixed seeds within one file and across shards; older rows stay readable.

Worked examples: loop pool 665 -> 663. N=all, NSHARDS=2 -> shard "0/2" 332 ids, "1/2" 331. N=16 -> 8 + 8.
Shard 1 resubmitted with `--array=1` has SLURM_ARRAY_TASK_COUNT=1 but NSHARDS=2 -> still "1/2", same ids.

Impact (§7): BREAKS LOG FORMAT (`eval_seed`, `experiment` on rollout rows; `eval_seed` on any run_eval row given
`--seed=`). No BREAKS COMPARABILITY beyond the new E1 run itself having no earlier number in use.

### Record (step 4.1)

Tests first: `tests/test_t4_rollout.py` on the unchanged code gave 24 failed, 3 passed (the 3 that passed guard
existing behaviour: no seed -> no field, empty features fail, older rows pass). Key lines:
`sample_ids.py: error: unrecognized arguments: --drop-defective`; the job accepted `NSHARDS=2` without an array
(`assert 0 != 0`); no `ids.json`; `assert {} == {'eval_seed': 8}`. Afterwards three job and run_eval cases were
merged or cut to keep the suite under a minute. The E1-without-lerobot_args test was added after the diff review and
seen failing before the one-line fix.

Verify: import check -> worktree; `pytest -q` 347 passed in 46 s; `bash -n` ok; ruff gate and py_compile clean;
sample_ids default, `--n 400` and `--n-all --shard 1/2` output identical to the base commit's script.

Mutants (scratch copy outside the worktree, `tests/test_t4_rollout.py`), 10 run, 10 caught: shard count from
SLURM_ARRAY_TASK_COUNT; refuse only if episodes.jsonl exists; no `--drop-defective` in the job; no `--seed` in the
job; run_eval records no eval_seed; check_logs asks only E2 rows; check_logs judges each shard alone; no `--n` above
pool check; dropped ids not removed from the draw; array without NSHARDS defaults to 1.

Files: README.md, docs/IMPLEMENTATION.md, docs/RESULTS.md, scripts/sample_ids.py, scripts/check_logs.py,
scripts/hpc/rollout.sbatch, scripts/hpc/run_eval.py, tests/test_t4_rollout.py, tests/test_t0_job_scripts.py
(git stub and RQ_SRC in `run_sbatch`).

Decisions for later steps:
- Rollout rows carry `experiment` = "E1" (new `run_eval.py --experiment`), so check_logs can tell a new E1 log that
  lost its seed from an older log. Analysis code can rely on it for new runs.
- `run_eval.py` records `eval_seed` for any `--seed=N`, so T1/T2 reruns gain the field too.
- With `--drop-defective`, `--n` above the pool raises. So `SPLIT=validation` with the default N=400 now stops
  (150 scenarios); before, it was silently capped.
- A shard that fails after its directory is made must have the directory moved out of the TAG before resubmitting.
- Shards of one TAG are not compared with each other (NSHARDS, N, SEED, commit): each records them in run.txt.
  Only `check_logs.py <TAG dir>` compares eval seeds. 4.2's duplicate-scenario stop would catch an overlap.

### Review fixes (step 4.1, second pass)

- CLUSTER CHECK rewritten: it expected two "excluded" lines per slurm output, a correct run prints four. Found while
  replaying the block: the indented `python -c` snippet would not paste as written (now at column 0); `source
  scripts/hpc/env.sh` was missing; the seed grep matched run_eval.py's own banner first; "commit:" also matched
  "lerobot commit:"; "shard1 is unchanged" had no command. The commands were then run verbatim from this file
  against the test fakes (`<flags>` removed, `sbatch` a shell function, `sha256sum` -> `shasum`): 8 + 8 ids,
  "16 []", resubmit refused, empty diff; a changed shard1 does show in the diff. N=all: 332 and 331, 4 lines each.
- RESULTS: the seed is now passed explicitly; whether it differs from the old runs' seed is unknown.
- Two tests added: run.txt follows EVAL_SEED=7 and SEED=3; a lerobot-eval that exits 3 after logging fails the job
  before the summary. Mutants (scratch copy), 4 run, 4 caught: run.txt hardcodes 1000; run.txt records SEED; the
  failure branch drops `exit 1`; the branch becomes `|| true`.
- Import check -> worktree; `pytest -q` 349 passed in 55 s; ruff gate, py_compile, `bash -n` clean.

### CLUSTER CHECK T4/4.1 (run as part of PLAN 4.4's proving run)

```
CLUSTER CHECK T4/4.1
PURPOSE: on the real stack, two array tasks run disjoint, recorded sets of scenarios with --seed=1000, the logs
  carry the seed and non-empty features, and a resubmitted shard is refused.
COMMAND: from the repo root on the cluster, branch rq-t4-e1-rerun checked out, no uncommitted changes, RQ_ROOT set.
  Paste one part at a time; replace <flags> with your account/partition/GPU flags.

# part 1: submit both shards
source scripts/hpc/env.sh
git rev-parse HEAD
sbatch <flags> --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,TAG=e1_prove scripts/hpc/rollout.sbatch

# part 2: when both tasks have finished (in a new shell, source scripts/hpc/env.sh again first)
python scripts/check_logs.py $RQ_OUT/rollouts/e1_prove
(cd $RQ_OUT/rollouts/e1_prove && python -c "
import json
ids = [json.load(open(f'shard{i}/ids.json')) for i in (0, 1)]
for i in (0, 1):
    rows = [json.loads(l) for l in open(f'shard{i}/episodes.jsonl')]
    print(i, len(ids[i]), sorted(r['task_index'] for r in rows) == sorted(ids[i]),
          {(r['experiment'], r['eval_seed']) for r in rows})
u = set(ids[0]) | set(ids[1]); print(len(u), sorted(u & {1400, 1291}))
")
grep -n "seed" $RQ_OUT/rollouts/e1_prove/shard0/eval.log | grep -v "red-queen logging" | head -5

# part 3: resubmit shard 1 with the same settings (it should stop within seconds, before loading the model)
(cd $RQ_OUT/rollouts/e1_prove && find shard1 -type f -exec sha256sum {} + | sort -k2) > $RQ_OUT/e1_prove_shard1.sha256
sbatch <flags> --array=1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,TAG=e1_prove scripts/hpc/rollout.sbatch

# part 4: when that job has ended
(cd $RQ_OUT/rollouts/e1_prove && find shard1 -type f -exec sha256sum {} + | sort -k2) | diff - $RQ_OUT/e1_prove_shard1.sha256
ls $RQ_OUT/rollouts/e1_prove

RUN LENGTH: 16 episodes; about 4 to 5 min per shard plus loading (8 episodes at about 31 s, from earlier runs).
PASS IF:
  - each of the two slurm outputs of part 1 (stdout and stderr go to one file) shows, with <i> its shard:
    "shard: <i> of 2"; "variants in this shard: 8"; a line starting "commit:" equal to part 1's git rev-parse;
    "uncommitted changes to tracked files: none"; four lines starting "excluded libero_10/", that is the
    1292 line twice and the 1401 line twice (the job runs sample_ids.py twice: ids, then the table);
    "checked 8 of 8 episodes in 1 episodes.jsonl"; "OK: logs carry chunks, features and state";
  - check_logs on the TAG directory: "checked 16 of 16 episodes in 2 episodes.jsonl",
    "eval_seed in shard0/episodes.jsonl: 1000 8", "eval_seed in shard1/episodes.jsonl: 1000 8",
    "OK: logs carry chunks, features and state";
  - the snippet prints "0 8 True {('E1', 1000)}", "1 8 True {('E1', 1000)}" and "16 []";
  - the grep shows LeRobot's own configuration with a top-level seed of 1000. That lerobot-eval prints it is
    UNVERIFIED. The grep leaves out run_eval.py's own "red-queen logging" line, which shows only what was passed.
    If it prints nothing, say so: the seed is then shown only to have been passed;
  - the resubmitted job fails with ".../e1_prove/shard1 exists: ...", part 4's diff prints nothing and ls prints
    only shard0 and shard1.
FAIL IF: any count differs; the ids overlap or hold 1400 or 1291; a row lacks the seed or features; the grep shows
  LeRobot running with another seed; or the resubmitted job starts a rollout, changes shard1 or creates a directory.
PASTE BACK: part 1's printed commit, both slurm outputs, everything parts 2 and 4 print, and the resubmitted job's
  slurm output.
```
The full run (PLAN 4.4) is part 1 with `N=all,TAG=<its own name>`: 332 and 331 scenarios, and the same four
"excluded" lines in each slurm output.

## Step 4.2: the alarm is judged on episodes its threshold never saw (D-10)

Base: 9225486. Import check: redqueen resolves to the worktree.

### Micro-plan

Files: `redqueen/language.py` (`base_task`), `redqueen/stats.py` (`task_bootstrap_ci`), `scripts/analyze_monitor.py`
(held-out alarm, invalid counts, stops; in-sample alarm removed), `tests/test_t4_alarm.py` (new),
`tests/test_t0_analyze_monitor.py` (fixture on real scenarios), IMPLEMENTATION, RESULTS, README.
Callers: `analyze_monitor.py` has no job-script caller (README command only).

Invariants and patterns: I3 (invalid counted with reasons), I4 (timestep baseline judged identically), I5/P7
(family by (suite, registry index), cross-checked against the name), I8 (n and Wilson on every rate), P14 (no
episode judged by its own threshold), P8 (empty features, K=1, chunks not 4-D, duplicates stop), P2 (no
threshold under 9 calibration successes: not judged and counted, never "not caught"), P10 (scores unchanged).

Edge cases: fewer than 9 calibration successes, none at all (one task), a task without successes or without
failures, ties, one task only (no task interval), draws without the class, invalid row without features,
episode without a policy call, shard order, another suite.

Worked examples. Tasks A, B, C with 9 successes each of peak 4, 9, 25, alpha 0.1. Unseen: A and B are judged at
the 18th smallest of 18 = 25, C at 9 (from A and B): C's 9 successes alarm (9/27); in-sample the threshold
would be 25 (26th of 27) and none would. Seen: every fold leaves at most one success per task out, so every fold
threshold is 25. Step indices are 0-based: a call that starts at step 4 and first exceeds the threshold alarms
at step 4.

Impact (§7): BREAKS COMPARABILITY for E1's alarm numbers. No log-format change.

### Record

Tests first (before any code change): `test_t4_alarm.py` 31 failed, 1 passed (shard order, which the old script
already satisfied). Failures were missing tables, lines and stops (assertions), `ValueError: 'By family' is not
in list` for the missing section, and ImportError for the two new library functions. One expectation of mine was
then wrong and was fixed by hand: in the 9-success case task C has no successes, so it keeps all 9 and its
failures are judged. The "empty draws are left out" assertion in `test_task_bootstrap_counts_draws_without_the_class`
was added after the code, against the mutant below that survived without it.

Verify: `pytest -q` 381 passed in about 48 s; ruff gate and py_compile clean. The AUROC table on the new T0
fixture is identical from the base-commit script and the new one.

Mutants (scratch copy, `test_t4_alarm.py` + `test_t0_analyze_monitor.py`), 18, all caught in the end: in-sample
threshold; calibrate on failures too; `>=` instead of `>`; unjudged counted as not caught; random folds; folds
balanced over outcome only; tasks taken from families; no duplicate stop; duplicates only among valid rows; no
features check; no chunks check; no registry name check; base task not validated; language variants grouped
apart; base task from clean_instruction only (caught as a collection error); episode bootstrap; invalid rows not
counted; empty draws read as rate 0 (survived at first; assertion added, then caught).

Decisions for later steps (4.3, 4.5, 4.6):
- `analyze_monitor.py` now has `main()`; `load_run` returns valid episodes as {"row", "series"} sorted by
  (suite, task_index); `held_out_alarm(series, failed, groups, alpha)` returns (threshold, calibration n,
  first-alarm step or nan) per episode, with inf = not judged. 4.6 can use its first-alarm steps.
- The held-out alarm runs only when every valid row is libero_10; other suites keep the AUROC tables and get a
  line saying why there is no alarm.
- Seeds are constants (folds 0, bootstrap 0), no new flag. The task interval does not refit thresholds per draw,
  is 95%, and is zero-width when every task agrees (said in the header). 4.3's 98.3% headline interval is not
  `task_bootstrap_ci`, which covers rates only.
- Stops added beyond the step's list, all loud: non-finite chunks or features; a row whose task_name gives
  another base task than the registry's name at its index. The second assumes the cluster's task_name converts
  like the classification file's name (as T2's analysis did on real logs for Language names); if it does not,
  the analysis stops rather than mislabelling.
- `--at` and the AUROC tables are unchanged. The script still exits before the alarm when the pool has only
  failures or only successes, as before (after printing the invalid count).

No CLUSTER CHECK of its own: the first real log goes through this in PLAN 4.4.

### Review fixes (step 4.2, second pass)

- The shard-order test passed with `episodes.sort` deleted. It now also compares the fold of every scenario
  between the two layouts (the script's own `load_run`, `tasks_and_families`, `seeded_folds`). With the sort deleted
  the layouts differ for 1000 of 1000 fold seeds (0 of 1000 with it): the same permutation of a block read in
  another order deals other folds, so the failure does not depend on the seed.
- Header: the first alarm is "the first 0-based step at which the score is above the threshold" (the timestep
  baseline alarms between policy calls).
- Task and family lines show "not judged F failures, S successes" when there are any, in both rows.
- `task_bootstrap_ci` lost its unused `seed` argument (seed 0 inside; output unchanged).
- New test at the registry boundary 364 -> 365 (two base tasks) for the lookup index.
- The header, not-judged and boundary assertions were seen failing on the unchanged code (3 failed, 31 passed; the
  boundary one only for the missing counts, so its lookup value is shown by the mutants). Mutants (scratch copy),
  5 run, 5 caught: no sort; lookup at task_index+1; at task_index-1; no not-judged field; its counts swapped.
- Import check -> worktree; `pytest -q` 383 passed in 48 s; ruff gate and py_compile clean.

## Step 4.5: the log records the time the policy takes to act (built before 4.3)

Base: deba101. Import check: redqueen resolves to the worktree. Suite before changes: 383 passed, 48.7 s.

### Micro-plan

Files:
- `redqueen/lerobot_hooks.py`: `step` reads a monotonic clock on entry and again right after the real step returns;
  `reset` reads it as its last statement. New `_control_freq(env)` (attribute read only, raises) and `_gpu_name()`;
  both values go into the episode meta.
- `redqueen/recorder.py`: `add_step(..., think_s=None)`; array `think_s` (T,) float32 in the .npz. Nothing is filled
  in for a missing value (check_logs then fails the E1 row).
- `scripts/check_logs.py`: E1 rows need think_s of shape (T,), finite, >= 0, and control_freq and gpu. A row whose
  k_samples is 1 and whose chunks hold 1 sample passes without spread or features, and is reported as unusable for
  the monitor. K<2 with any other k_samples (or none) stays a failure.
- No change to `analyze_monitor.py` (it already refuses K<2, tested in test_t4_alarm) or to any job script.
- IMPLEMENTATION, RESULTS, tests (`tests/test_t4_think_time.py`; `control_freq` added to `_fake_libero_env`;
  `write_episode` and `e1_run` give the new E1 fields).

Clock attribution: think_s[t] = call of step t minus the last return. After a step the clock is read right after
LiberoEnv's own step, so the hooks' per-step logging (state read, recorder) counts as think time of the next step
(PLAN: "policy, logging and LeRobot's loop"). After a reset it is read at the end of the patched reset, so the reset,
the write of the previous episode (inside `start`) and the hook's own reset work are not counted.

Worked example: patched reset returns at 100.0; step 0 called at 100.25 -> think_s[0] = 0.25; the real step takes
1000 s; the state read takes 0.125 s; the loop takes 0.5 s -> think_s[1] = 0.625.

Invariants and patterns: I2/P3 (no added call on simulator or predicate), P1 (think_s missing fails E1), P8 (missing
control frequency raises), P13 (attribute path `LiberoEnv._env.env.control_freq` is UNVERIFIED), I4 (no score reads
time), I6 (rows gain control_freq, gpu). Edge cases: first step after reset, two episodes in one process, crashed
step, K=1, older logs.

Impact (§7): BREAKS LOG FORMAT (`think_s` array; `control_freq`, `gpu` row fields). No number changes meaning.
No E1-marked log exists yet (4.4 has not run), so E1 rows need the fields without an old-format exemption.

### CLUSTER CHECK T4/4.5 (run with 4.4's proving run, next to T4/4.1's block)

```
CLUSTER CHECK T4/4.5
PURPOSE: the control frequency is where the hooks look for it and is the real one; think_s on the real stack is the
  policy's time; the GPU is named; a K=1 run passes the job.
COMMAND: from the repo root on the cluster, branch rq-t4-e1-rerun, RQ_ROOT set.

# part 0: login node, NO GPU, before anything is submitted (reads installed source, imports nothing heavy)
source scripts/hpc/env.sh
L=$(python -c "import importlib.util as u; print(u.find_spec('lerobot').submodule_search_locations[0])")
R=$(python -c "import importlib.util as u; print(u.find_spec('robosuite').submodule_search_locations[0])")
grep -rnE "class LiberoEnv|self\._env = |OffScreenRenderEnv\(" --include='libero*.py' "$L"
grep -nE "class ControlEnv|class OffScreenRenderEnv|self\.env = |control_freq" $RQ_SRC/LIBERO-plus/libero/libero/envs/env_wrapper.py
grep -n "control_freq" "$R/environments/base.py"

# part 1: the K=1 run, on the same 16 ids as T4/4.1's part 1 (which is the K=4 run, TAG=e1_prove)
sbatch <flags> --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,K=1,TAG=e1_prove_k1 scripts/hpc/rollout.sbatch

# part 2: when the K=4 and K=1 jobs have finished
source scripts/hpc/env.sh
python scripts/check_logs.py $RQ_OUT/rollouts/e1_prove | sed -n '/^checked /,$p'
python scripts/check_logs.py $RQ_OUT/rollouts/e1_prove_k1 | sed -n '/^checked /,$p'
python -c "
import glob, json, sys
import numpy as np
drawn = []
for tag in ('e1_prove', 'e1_prove_k1'):
    call, between, rest, over, hz, gpu, ids, k = [], [], [], 0, set(), set(), [], set()
    for log in sorted(glob.glob(sys.argv[1] + '/' + tag + '/shard*/episodes.jsonl')):
        for line in open(log):
            r = json.loads(line)
            z = np.load(log.replace('episodes.jsonl', r['file']))
            t = z['think_s']
            at = np.isin(np.arange(len(t)), z['chunk_step'])
            call += list(t[at])
            between += list(t[~at])
            rest.append((r['wall_s'] - t.sum()) / len(t))
            over += int(t.sum() > r['wall_s'] + 0.01)
            hz.add(r['control_freq'])
            gpu.add(r['gpu'])
            ids.append(r['task_index'])
            k.add(r['k_samples'])
    drawn.append(sorted(ids))
    print(tag, 'K', k, 'episodes', len(ids), 'control_freq', hz, 'gpu', gpu)
    print('  median think_s: call steps %.3f (n=%d), steps between %.4f (n=%d)'
          % (np.median(call), len(call), np.median(between), len(between)))
    print('  median (wall_s - sum think_s) per step %.4f; episodes with sum think_s above wall_s: %d'
          % (np.median(rest), over))
print('same ids in both runs:', drawn[0] == drawn[1])
" $RQ_OUT/rollouts

RUN LENGTH: part 0 seconds; the K=1 run is 16 episodes, 2 shards, about 5 min per shard plus loading.
PASS IF:
  - part 0 shows the whole chain: LiberoEnv puts an OffScreenRenderEnv in self._env; OffScreenRenderEnv is a
    ControlEnv, which builds self.env with a control_freq argument (note its default); robosuite's base.py stores
    self.control_freq. If a link is missing, submit nothing and paste part 0: the path is wrong;
  - both check_logs print "checked 16 of 16 episodes in 2 episodes.jsonl"; the K=4 one ends
    "OK: logs carry chunks, features and state", the K=1 one "OK: logs are complete, but 16 of 16 episodes are K=1
    and unusable for the monitor";
  - the snippet: "K {4}" and "K {1}", "same ids in both runs: True", control_freq equal to the default seen in
    env_wrapper.py (expected {20.0}), gpu the job's GPU model (not 'cpu');
  - median think_s on call steps: K=1 from 0.05 to 1.0 s; K=4 from 0.05 to 2.0 s and at least 0.8 of K=1's;
  - median think_s on the steps between calls: under 0.1 s and under a quarter of that run's call-step median;
  - no episode with sum think_s above wall_s, and median (wall_s - sum think_s) per step above 0.
FAIL IF: a job stops with "no control frequency" or any check_logs FAILED; the frequency differs from the source; gpu
  is 'cpu'; a median is outside its range (a between-steps median as large as the call-step one means the clock is
  read in the wrong place or the policy is called every step); or any episode has more think time than wall time.
PASTE BACK: part 0's lines and everything part 2 prints.
```
`think_s` includes LeRobot's loop, video rendering there too if it renders (UNVERIFIED); the steps between calls show
how large that part is. The first call of a process may include warm-up; the medians are not moved by it.

### Record (step 4.5)

Tests first (`tests/test_t4_think_time.py`, unchanged code): 27 failed, but 14 of them only because `write_episode`
passed the new `think_s` argument. With the argument and then the array added to the recorder alone, 26 failed and 1
passed (the older-log guard), all on behaviour: no `think_s` values, no `control_freq`/`gpu`, no raise, check_logs
passing bad E1 logs, and the K=1 crash `ValueError: need (K>=2, H, D) sampled chunks`. The call-record test's first
assertion already held on the unchanged hooks (it guards "no new call"). The test for untimed steps was written after
the code, against the mutant that survived without it. `analyze_monitor.py` already refused K=1
(`test_t4_alarm`, `({"k": 1}, "chunks")`); the new job test also runs it on a real K=1 log from the hooks.

Verify: import check -> worktree; `pytest -q` 411 passed in 51 s; py_compile and the ruff gate clean; no shell or
job script changed. CLUSTER CHECK part 2 replayed verbatim against the fakes (K=4 and K=1, 16 ids each): runs,
"same ids in both runs: True"; its medians mean nothing there.

Mutants (scratch copy, `test_t4_think_time.py`), 16, all caught in the end: reset clock read right after LiberoEnv's
reset; step clock read after the logging; think time includes the env step; clock not re-read after a step; 20 Hz
assumed; zero frequency accepted; extra predicate call; gpu always "cpu"; recorder writes 0 for an untimed step
(survived at first; test added); check_logs never checks timing; checks it on all rows; ignores a short think_s;
allows a negative value; any K=1 passes; K=1 still needs features; K=1 verdict silent.

Files: redqueen/lerobot_hooks.py, redqueen/recorder.py, scripts/check_logs.py, docs/IMPLEMENTATION.md,
docs/RESULTS.md, tests/test_t4_think_time.py, tests/test_core.py, tests/test_t0_check_logs.py,
tests/test_t4_rollout.py. README and job scripts unchanged.

Decisions for later steps (4.6, 4.4):
- think_s[t] is time before step t; real time to step n is n / control_freq + sum(think_s[:n]). The logging of the
  last step and anything after it are in nobody's think_s.
- `gpu` is "cpu" when torch sees no CUDA device; it is the node's current device, not read off the policy's tensors.
- Logs without `think_s` pass check_logs unless E1; 4.6 must refuse them for the time table itself.

## Step 4.6: failure type, warning time before overdue, real elapsed time (built before 4.3)

Base: a17e38b. Import check: redqueen resolves to the worktree.

### Micro-plan

One new script, `scripts/analyze_time.py`, not a part of `analyze_monitor.py`: that one refuses a K=1 log (and a log
with one outcome only), and the time table must run on the K=1 log alone. The alarm is 4.2's, imported.

Files:
- `scripts/analyze_monitor.py`: split out, with no change of output, what the new script shares: `valid_rows`
  (invalid counted, missing-file stop), `invalid_line`, `count_cell`, `held_out_results`, `ALPHA`.
- `scripts/analyze_time.py` (new): stalled, overdue and warning time, elapsed time.
- `tests/test_t4_time.py` (new), README, IMPLEMENTATION. No job script calls either script. No RESULTS entry:
  no existing number changes meaning. No log-format change.

Invariants and patterns: I3 (invalid counted), I4/P5 (timestep baseline warned the same way, false alarms beside
every warned share), I5 (load_run + tasks_and_families), I8 (n and Wilson), P8 (no think_s: table refused with the
count, never a subset), P10 (nothing here enters a score), P14 (held-out alarm only).

Edge cases: still run of 49/50, two runs that add up to 60, norm exactly 0.1, run at the episode end; success
stable at 349/350/351; alarm at 349/350/351; no alarm; not judged; false alarm before/after 350; no successes;
no failures; deadline met exactly; think_s absent, on some rows only, wrong length, negative; K=1 alone; mixed
GPU and K; non-LIBERO-10 log; invalid row; missing .npz; no rows; an episode with no policy call.

Conventions and worked examples (0-based steps):
- Step 350 is the first overdue step. A warning is a first alarm on a failure at step <= 349: at 349, 1 step
  left (350 - 349); at 350 or 351, not a warning. A success is overdue if it became stable at step >= 350
  (351 steps or more): stable at 349 is in time, 350 and 351 came later.
- Elapsed time to step n (success: n = stable_step) = (n + 1) / control_freq + sum of think_s[c] over policy-call
  steps c <= n. 100 steps at 20 Hz with calls at 0 and 50 taking 2 s and 3 s: 5 + 5 = 10 s. A deadline is met
  at <= D.
- Stalled: at least 50 consecutive steps with float32 norm(actions[:, :3]) <= 0.1.

Impact (§7): none (new descriptive numbers only).

### CLUSTER CHECK T4/4.6 (no new rollouts: parts 0 and 1 now, part 2 with 4.4's proving run)

```
CLUSTER CHECK T4/4.6
PURPOSE: the first three action values are the arm's translation command (not checked on the laptop); the new
  script reads real logs, and on T1 and T3 reproduces what PLAN 4.6 says about them.
COMMAND: from the repo root on the cluster, branch rq-t4-e1-rerun, RQ_ROOT set. Login node, no GPU.

# part 0: the action layout (reads installed source)
source scripts/hpc/env.sh
L=$(python -c "import importlib.util as u; print(u.find_spec('lerobot').submodule_search_locations[0])")
grep -rnE "control_mode|use_delta|OffScreenRenderEnv\(" --include='libero*.py' "$L"
grep -n "controller" $RQ_SRC/LIBERO-plus/libero/libero/envs/env_wrapper.py

# part 1: the finished T1 and T3 logs. The second command reads episodes.jsonl itself: one "later" line per
# valid success that became stable at step 350 or after.
source scripts/hpc/env.sh
for d in hook_check/t1_n100/hooked search/t3_full/uniform search/t3_full/adversary; do
  echo "== $d"; python scripts/analyze_time.py $RQ_OUT/$d
  python -c 'import json,sys,pathlib; [print("later", r["task_index"], "first_success_step", r["first_success_step"], "stable_step", r["stable_step"]) for p in pathlib.Path(sys.argv[1]).rglob("episodes.jsonl") for r in map(json.loads, p.read_text().splitlines()) if r["valid"] and r["success"] and r["stable_step"] >= 350]' $RQ_OUT/$d
done

# part 2: after the proving run
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove_k1

RUN LENGTH: seconds to a few minutes (numpy only).
PASS IF:
  - part 0: the controller is OSC_POSE and LeRobot's LiberoEnv uses relative (delta) control, so that the first
    three of the seven values are a translation command and not a target position;
  - part 1: T1 prints "100 valid episodes: 82 failed, 18 succeeded"; the two T3 arms' valid episodes add to 400
    and their successes to 48; each directory has as many "later" lines as its "successes that came later"
    count; those counts add to at least 4 of 66, with exactly 4 "later" lines at first_success_step 350 or
    after (PLAN's 62 of 66 by step 350 is by first_success_step) and every other "later" line having
    stable_step - first_success_step > 9 (its hold restarted); every "successes with such a stretch" is 0;
    all three say "Elapsed time: REFUSED" with every valid episode lacking;
  - part 2: each of the two runs has 16 rows in all ("N valid episodes" plus "invalid episodes, excluded: M",
    any invalid ones listed with their reasons); e1_prove shows "K=4, 20 Hz" (one block per GPU model),
    e1_prove_k1 shows "K=1, 20 Hz" and "No warning time: ... K=1"; the time on policy calls of a success is
    about its number of calls (stable step / 10, rounded up) times T4/4.5's median call think_s (within a
    factor of 1.5).
FAIL IF: absolute control or another controller (then the stalled rule does not mean what it says); the script
  stops on T1 or T3 logs; fewer than 4 successes came later, or one with first_success_step before 350 has
  stable_step - first_success_step of 9 or less; another count differs; or a time table appears for T1 or T3.
PASTE BACK: part 0's lines and everything parts 1 and 2 print, the "later" lines of part 1's one-liner
  included.
```

### Record (step 4.6)

Tests first (`tests/test_t4_time.py`): against a stub `analyze_time.py` that only printed an empty line, 28 failed,
all on missing output or a missing stop, e.g. `assert '7 valid episodes: 5 failed, 2 succeeded' in '\n'`. Two
fixture faults found on the first run against the real script and fixed by hand: chunks of horizon 4 are shorter
than the gap between calls, and the validity gate's reason string is "solved before the policy acted".

Verify: import check -> worktree; `pytest -q` 439 passed in about 52 s (28 new, under 1 s); ruff gate and py_compile
clean; no shell or job script changed. `analyze_monitor.py` prints byte for byte what the base commit's script
printed, on two logs (24 and 2 episodes).

Mutants (scratch copy, `test_t4_time.py`), 25, all caught in the end: alarm at 350 warns; alarm at 349 late; steps
left off by one; "later" by first_success_step, `>` 350, `>=` 349; stall needs 51, 49; still steps counted in all
rather than in a row; per-axis limit; norm of all 7 values; 0.1 not still; all think_s counted; time to first
success; deadline strict; deadline over successes; warned over all failures; false alarms at any time; K=1 not
gated; lacking rows dropped; GPUs pooled; negative think_s allowed; overhead includes call steps; control_freq fixed
at 20 (survived at first: no success at another rate; added); still share pooled over outcomes.

Files: scripts/analyze_time.py (new), scripts/analyze_monitor.py, tests/test_t4_time.py (new), README.md,
docs/IMPLEMENTATION.md, this log.

Decisions for later steps:
- `analyze_monitor.py` now also offers `valid_rows`, `invalid_line`, `count_cell`, `held_out_results`, `ALPHA`; 4.3
  can use them. Its missing-file message says "the sample" where it said "the AUROC sample".
- "Came later" is judged by stable_step (the oracle's success and the step the episode ends), not by the first step
  the predicate was true.
- A search run's two arms share scenarios, so `analyze_time.py` (like the monitor analysis) takes one arm at a time.

### Review retry (step 4.6)

- Elapsed-time fixture changed: success sim and policy medians differ (15 s and 5 s), the share is 24% (17.25 s of
  72.3 s), and one success is stable on a policy call (101 steps, calls at 0 and 100). Mutants "sim/policy
  swapped", "share from simulated time" and "`<= last` made `< last`" passed the old elapsed-time test and fail
  the new one (scratch copy).
- Label is now "not stable by step 349" (a success stable at step 350 is stable at 350): script and test.
  IMPLEMENTATION and the conventions above already said so; README's "warning before step 350" agrees.
- CLUSTER CHECK: the "came later" count is "at least 4", since a restarted hold can make stable_step later than
  first_success_step + 9; a one-liner in part 1 prints both. Part 2 counts 16 rows per run, not 16 valid
  episodes. Parts 1 and 2 replayed on synthetic logs (a restarted hold, an invalid row, K=4 and K=1 runs).

## Step 4.3: the analysis reports the headline, the baselines and the verdict (the last build step)

Base: b10ded2. Import check: redqueen resolves to the worktree. Suite before changes: 439 passed, 52 s. Docs read
from the main checkout (D-10, D-11, PLAN T4 as changed on 2026-12-24).

### Micro-plan

Files:
- `redqueen/stats.py`: `midranks` (factored out of `auroc`), `average_precision`, `stratum_counts`,
  `stratified_auroc`, `stratified_permutation_p`; `task_bootstrap_ci` reused for the headline's interval.
- `redqueen/monitor.py`: `values_at` (the time-matched convention, now used by `time_matched_auroc` and the script).
- `redqueen/scores.py`: `action_norm`.
- `scripts/analyze_monitor.py`: baselines, AUPRC, headline, matched time, verdict; one-outcome logs no longer exit.
  `analyze_time.py` imports from it; its imports are unchanged.
- Tests `tests/test_t4_headline.py`; IMPLEMENTATION, RESULTS, README. No job script calls the analysis.

Invariants and patterns: I3 (invalid counted), I4/P5 (timestep baseline exactly 0.5; matched time), I8 (n and
Wilson on the failure rate), P2 (undefined shown as "--"), P8 (no valid episode and non-finite actions stop),
P10 (action norm reads actions only), P14 (family baseline is in-sample and says so), P15.

Edge cases: stratum or family with one outcome; no stratum with pairs; zero successes; zero failures; no matched
time; a bootstrap draw without pairs; ties; 90% boundary; 596/597, 59/60, 5/6, p at the threshold.

Worked examples (0-based steps): a 151-step episode runs at t=150, a 150-step one does not. Score at t=50 is the
maximum over steps 0..50. Failures 3, 5 against successes 1, 4 in one stratum: 3 concordant of 4; adding 0.5 of 1
and 1 of 3 from two more strata gives 4.5 of 8 = 0.5625 (not the unweighted mean 0.528). p floor: 1/20001;
p < 0.05/3 means at most 332 shuffles as extreme.

Impact (§7): BREAKS COMPARABILITY (E1's headline is a new quantity; old AUROC columns unchanged). No log-format
change.

### Record

Tests first (`tests/test_t4_headline.py`): the first run failed on an import error only, so empty stubs were added
and it was run again: 30 of 30 failed on behaviour (`assert ... == {'x': (3.0, 4), ...}` against `{}`; "AUROC needs
both failures and successes" on the one-outcome logs; missing headline lines). Stubs removed before implementing.
Two fixture faults found then and fixed by hand (calls further apart than the chunk horizon; a scenario name not in
the registry). Added after the code, each shown by a mutant: the task-interval assertion, the step-t convention
test, the no-valid-episode stop, and the "failures do not count" matched-time case (strengthened).

Verify: import check -> worktree; `pytest -q` 471 passed in 52 to 65 s on a loaded laptop (the new file takes 1.8 s; without it 52 to 66 s); ruff gate and
py_compile clean; no shell or job script changed. On a synthetic 663-episode log (50-step chunks, 960 features) the
whole analysis takes 5.4 s on the laptop; on it the old AUROC rows and the whole alarm section are identical to
what the base commit's script prints.

Mutants (scratch copy, `test_t4_headline.py`), 34, all caught in the end: earliest matched step; len >= t; 80%;
failures counted for matched time; final running max; step t left out (survived at first; test added); ended
episodes kept; strata family only, task only; unweighted mean; p shuffled across strata, without +1, one-sided,
strictly more extreme; ties not averaged; alpha 0.05; p <= alpha; sign ignored; 597 refused; 60 refused; 6 tasks
not asked; gates swapped; success tasks = all tasks; contributing = all tasks; missing matched time ignored;
baselines judged; interval over strata; family baseline = success rate; action norm = max abs; AUPRC ties split,
successes positive; no stop without a valid episode; failure rate counts successes; non-finite actions accepted.

Files: redqueen/stats.py, redqueen/monitor.py, redqueen/scores.py, scripts/analyze_monitor.py,
tests/test_t4_headline.py (new), tests/test_t0_analyze_monitor.py (the golden table ignores the two added baseline
rows), README.md, docs/IMPLEMENTATION.md, docs/RESULTS.md, this log.

Decisions a reviewer should know:
- Action norm: L2 norm of all action values as executed (the `actions` array), per step, higher = failure, running
  maximum like every score. Not the chunks (normalised space, K samples), not the translation part only.
- The family and action-norm baselines are in the AUROC, AUPRC and headline tables, not in the held-out alarm
  (a family rate fitted on the judged log would be in-sample there).
- A log with no valid episode still stops (bad input). Every other one-outcome or small log exits 0.
- `--at` sets only the AUROC and AUPRC columns; the matched time comes from the fixed five steps.
- Columns with fewer than 4 running episodes read "--" in AUPRC as in AUROC (the existing AUROC rule).
- Replay: the job fake's chunks have horizon 3 with calls every 3 steps, so the monitor scores raise on its logs
  (the base script too). The replay padded them to 50 before the analysis commands; nothing else was changed.

### CLUSTER CHECK T4/4.4 (one block; supersedes the T4/4.1, T4/4.5 and T4/4.6 blocks above)

A is closed: PASS 2026-12-24, run by the user on b10ded2. Do not rerun it. Run B, then C. Do not submit C until B passes.
Every part is pasted from the root of your red-queen clone on the cluster with `RQ_ROOT` set, in bash. Before anything, once the branch has been pushed with 4.3 on it:

```
git fetch origin
git switch rq-t4-e1-rerun && git pull --ff-only
git log --oneline -1
git status --porcelain --untracked-files=no
grep -c "def print_verdict" scripts/analyze_monitor.py
```
PASS IF: the log line is the T4/4.3 commit or a later one, `git status` prints nothing and grep prints 1.

T4/4.5 part 0 (where LeRobot keeps the control frequency) is closed: PASS 2026-12-24 (PROGRESS). Not repeated.

```
CLUSTER CHECK T4/4.4 A (login node, no GPU, no new rollouts; was T4/4.6 parts 0 and 1)
STATUS: PASS 2026-12-24 (run by the user on b10ded2). Kept for the record; do not rerun.
PURPOSE: the first three action values are the arm's relative translation command; analyze_time.py reads real logs
  and reproduces on T1 and T3 what PLAN 4.6 says about them.
COMMAND:

# A0: the action layout (reads installed source)
source scripts/hpc/env.sh
L=$(python -c "import importlib.util as u; print(u.find_spec('lerobot').submodule_search_locations[0])")
grep -rnE "control_mode|use_delta|OffScreenRenderEnv\(" --include='libero*.py' "$L"
grep -n "controller" $RQ_SRC/LIBERO-plus/libero/libero/envs/env_wrapper.py

# A1: the finished T1 and T3 logs. The second command reads episodes.jsonl itself: one "later" line per valid
# success that became stable at step 350 or after.
for d in hook_check/t1_n100/hooked search/t3_full/uniform search/t3_full/adversary; do
  echo "== $d"; python scripts/analyze_time.py $RQ_OUT/$d
  python -c 'import json,sys,pathlib; [print("later", r["task_index"], "first_success_step", r["first_success_step"], "stable_step", r["stable_step"]) for p in pathlib.Path(sys.argv[1]).rglob("episodes.jsonl") for r in map(json.loads, p.read_text().splitlines()) if r["valid"] and r["success"] and r["stable_step"] >= 350]' $RQ_OUT/$d
done

RUN LENGTH: seconds to a few minutes (numpy only).
PASS IF:
  - A0: the controller is OSC_POSE and LeRobot's LiberoEnv uses relative (delta) control, so that the first three of
    the seven values are a translation command and not a target position;
  - A1: T1 prints "100 valid episodes: 82 failed, 18 succeeded"; the two T3 arms' valid episodes add to 400 and
    their successes to 48; each directory has as many "later" lines as its "successes that came later" count;
    those counts add to at least 4 of 66, with exactly 4 "later" lines at first_success_step 350 or after (PLAN's
    62 of 66 by step 350 is by first_success_step) and every other "later" line having
    stable_step - first_success_step > 9 (its hold restarted); every "successes with such a stretch" is 0; all
    three say "Elapsed time: REFUSED" with every valid episode lacking.
FAIL IF: absolute control or another controller (then the stalled rule does not mean what it says); the script
  stops on a T1 or T3 log; fewer than 4 successes came later, or one with first_success_step before 350 has
  stable_step - first_success_step of 9 or less; another count differs; or a time table appears for T1 or T3.
PASTE BACK: A0's lines and everything A1 prints, the "later" lines included.
```

```
CLUSTER CHECK T4/4.4 B (the proving run)
PURPOSE: on the real stack, the job runs disjoint, recorded sets of scenarios with --seed=1000, logs features,
  think times, the real control frequency and the GPU, refuses to reuse a shard directory, and every analysis
  reads the result. The same 16 ids run with K=4 and with K=1, 2 shards each.
COMMAND:

# B1: submit. Add your --account and --partition to FLAGS. Note the two job ids it prints.
source scripts/hpc/env.sh
FLAGS="--gpus=1"
git rev-parse HEAD
A=$(sbatch --parsable $FLAGS --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,TAG=e1_prove scripts/hpc/rollout.sbatch)
B=$(sbatch --parsable $FLAGS --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,K=1,TAG=e1_prove_k1 scripts/hpc/rollout.sbatch)
echo "A=$A B=$B"

# B2: when all four tasks have finished (in a new shell: source env.sh and set A, B and FLAGS again)
grep -E "^shard:|^variants in this shard:|^commit:|^uncommitted|^excluded |^checked |^OK|no control frequency|FAILED|Traceback" slurm-rq-roll-${A}_*.out slurm-rq-roll-${B}_*.out
python scripts/check_logs.py $RQ_OUT/rollouts/e1_prove | sed -n '/^checked /,$p'
python scripts/check_logs.py $RQ_OUT/rollouts/e1_prove_k1 | sed -n '/^checked /,$p'
grep -n "seed" $RQ_OUT/rollouts/e1_prove/shard0/eval.log | grep -v "red-queen logging" | head -5
python - $RQ_OUT/rollouts <<'EOF'
import glob, json, sys
import numpy as np
drawn = {}
for tag in ('e1_prove', 'e1_prove_k1'):
    call, between, rest, over, hz, gpu, ids, k, marks = [], [], [], 0, set(), set(), [], set(), set()
    for i in (0, 1):
        d = f'{sys.argv[1]}/{tag}/shard{i}'
        rows = [json.loads(line) for line in open(d + '/episodes.jsonl')]
        listed = json.load(open(d + '/ids.json'))
        print(tag, 'shard', i, 'ids', len(listed), 'rows match ids.json:',
              sorted(r['task_index'] for r in rows) == sorted(listed))
        for r in rows:
            z = np.load(d + '/' + r['file'])
            t = z['think_s']
            at = np.isin(np.arange(len(t)), z['chunk_step'])
            call += list(t[at])
            between += list(t[~at])
            rest.append((r['wall_s'] - t.sum()) / len(t))
            over += int(t.sum() > r['wall_s'] + 0.01)
            hz.add(r['control_freq'])
            gpu.add(r['gpu'])
            ids.append(r['task_index'])
            k.add(r['k_samples'])
            marks.add((r['experiment'], r['eval_seed']))
    drawn[tag] = sorted(ids)
    print(tag, 'K', k, 'marks', marks, 'episodes', len(ids), 'unique', len(set(ids)),
          'defective', sorted(set(ids) & {1400, 1291}))
    print('  control_freq', hz, 'gpu', gpu)
    print('  median think_s: call steps %.3f (n=%d), steps between %.4f (n=%d)'
          % (np.median(call), len(call), np.median(between), len(between)))
    print('  median (wall_s - sum think_s) per step %.4f; episodes with sum think_s above wall_s: %d'
          % (np.median(rest), over))
print('same ids in both runs:', drawn['e1_prove'] == drawn['e1_prove_k1'])
EOF
python scripts/analyze_monitor.py $RQ_OUT/rollouts/e1_prove; echo "analyze_monitor exit $?"
python scripts/analyze_monitor.py $RQ_OUT/rollouts/e1_prove_k1; echo "analyze_monitor K=1 exit $?"
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove; echo "analyze_time exit $?"
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_prove_k1; echo "analyze_time K=1 exit $?"

# B3: resubmit shard 1 of e1_prove with the same settings (it should stop within seconds, before loading the model)
(cd $RQ_OUT/rollouts/e1_prove && find shard1 -type f -exec sha256sum {} + | sort -k2) > $RQ_OUT/e1_prove_shard1.sha256
R=$(sbatch --parsable $FLAGS --array=1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=16,TAG=e1_prove scripts/hpc/rollout.sbatch)
echo "R=$R"

# B4: when that job has ended
cat slurm-rq-roll-${R}_1.out
(cd $RQ_OUT/rollouts/e1_prove && find shard1 -type f -exec sha256sum {} + | sort -k2) | diff - $RQ_OUT/e1_prove_shard1.sha256
ls $RQ_OUT/rollouts/e1_prove

RUN LENGTH: 32 episodes in 4 array tasks of 8; about 5 min per task plus loading (about 31 s per episode, from
  earlier runs). Analysis: seconds.
PASS IF:
  - B2's grep shows, for each of the 4 slurm outputs: "shard: <i> of 2" for its shard, "variants in this shard: 8",
    a "commit:" equal to B1's git rev-parse, "uncommitted changes to tracked files: none", four "excluded
    libero_10/" lines (the 1292 and the 1401 line twice each: the job draws the ids, then the table) and
    "checked 8 of 8 episodes in 1 episodes.jsonl"; the K=4 ones show "OK: logs carry chunks, features and state",
    the K=1 ones "OK: logs are complete, but 8 of 8 episodes are K=1 and unusable for the monitor";
  - check_logs on each TAG: "checked 16 of 16 episodes in 2 episodes.jsonl" and "eval_seed in
    shard0/episodes.jsonl: 1000 8" and the same for shard1; e1_prove ends "OK: logs carry chunks, features and
    state", e1_prove_k1 "OK: logs are complete, but 16 of 16 episodes are K=1 and unusable for the monitor";
  - the seed grep shows LeRobot's own configuration with a top-level seed of 1000. That lerobot-eval prints it is
    UNVERIFIED. If it prints nothing, say so: the seed is then shown only to have been passed;
  - the Python check: each shard "ids 8 rows match ids.json: True"; "K {4}" for e1_prove and "K {1}" for
    e1_prove_k1; marks {('E1', 1000)}; "episodes 16 unique 16 defective []"; control_freq {20.0}; gpu the job's GPU
    model, not 'cpu'; "same ids in both runs: True";
  - median think_s on call steps: K=1 from 0.05 to 1.0 s; K=4 from 0.05 to 2.0 s and at least 0.8 of K=1's;
  - median think_s on the steps between calls: under a quarter of that run's call-step median, and under 0.1 s (if
    only this absolute limit fails, that is time in LeRobot's loop such as video rendering, not a misplaced clock:
    say so and go on);
  - no episode with sum think_s above wall_s, and median (wall_s - sum think_s) per step above 0;
  - analyze_monitor on e1_prove exits 0 without a traceback: "N valid episodes" plus "invalid episodes, excluded:
    M" with N + M = 16 (invalid ones with reasons), the AUROC and AUPRC tables, "Headline (D-11)", the held-out
    alarm, and under VERDICT "pipeline check, not a verdict: N valid episodes, fewer than 597". "--", "none: no
    valid success" and "not judged" are normal here. It did not stop on "does not match the registry" (the logged
    task_name converts to the registry's base task);
  - if it has a headline table: timestep and family read 0.500 with p 1.00000 wherever they are not "--";
  - analyze_monitor on e1_prove_k1 refuses with "need (calls, K >= 2, horizon, action dim)" and exit 1;
  - both analyze_time runs exit 0 with 16 rows in all (valid plus invalid); e1_prove shows "K=4, 20 Hz" (one block
    per GPU model), e1_prove_k1 "K=1, 20 Hz" and "No warning time: ... K=1"; where there is a success, its time on
    policy calls is about its number of calls (stable step / 10, rounded up) times the Python check's median call
    think_s (within a factor of 1.5);
  - B4: the resubmitted job's output says ".../e1_prove/shard1 exists: ...", diff prints nothing and ls prints only
    shard0 and shard1.
FAIL IF: a job stops with "no control frequency" or any check_logs FAILED; any count differs; the ids of the two
  shards overlap or hold 1400 or 1291; a row lacks the seed or features; LeRobot runs with another seed; the
  frequency is not 20 or gpu is 'cpu'; a median is outside its range (a between-calls median as large as the
  call-step one means the clock is read in the wrong place or the policy is called every step); any episode has
  more think time than wall time; an analysis ends in a traceback or prints "nan"; or the resubmitted job starts a
  rollout, changes shard1 or creates a directory.
PASTE BACK: B1's commit and job ids, everything B2 and B4 print.
```

```
CLUSTER CHECK T4/4.4 C (the full run)
PURPOSE: the E1 result: all 663 scenarios, K=4, in 2 shards, judged by the rule of PLAN T4 4.4.
COMMAND:

# C1: submit. Add your --account and --partition to FLAGS. Note the job id it prints.
source scripts/hpc/env.sh
FLAGS="--gpus=1"
git rev-parse HEAD
F=$(sbatch --parsable $FLAGS --array=0-1 --export=ALL,RQ_ROOT=$RQ_ROOT,NSHARDS=2,N=all,TAG=e1_full scripts/hpc/rollout.sbatch)
echo "F=$F"

# C2: when both tasks have finished (in a new shell: source env.sh and set F again)
grep -E "^shard:|^variants in this shard:|^commit:|^uncommitted|^excluded |^checked |^OK|FAILED|Traceback" slurm-rq-roll-${F}_*.out
python scripts/check_logs.py $RQ_OUT/rollouts/e1_full | sed -n '/^checked /,$p'
python scripts/analyze_monitor.py $RQ_OUT/rollouts/e1_full > $RQ_OUT/e1_full_monitor.txt; echo "analyze_monitor exit $?"
cat $RQ_OUT/e1_full_monitor.txt
python scripts/analyze_time.py $RQ_OUT/rollouts/e1_full > $RQ_OUT/e1_full_time.txt; echo "analyze_time exit $?"
cat $RQ_OUT/e1_full_time.txt

RUN LENGTH: 663 episodes; about 2.9 h per shard plus loading (PLAN 4.4, 12 h limit). Analysis: about a minute.
PASS IF (the run is sound; what the VERDICT says is the result, whatever it is):
  - the two slurm outputs show 332 and 331 variants, B1's kind of "commit:" line equal to C1's git rev-parse, "none"
    uncommitted changes and four "excluded libero_10/" lines each;
  - check_logs: "checked 663 of 663 episodes in 2 episodes.jsonl", both shards "1000" for eval_seed, one
    control_freq of 20 and "OK: logs carry chunks, features and state";
  - both analyses exit 0; analyze_monitor's valid and invalid counts add to 663;
  - in the headline table, timestep and family read 0.500 with p 1.00000, and time-matched AUROC of timestep is
    0.500 at every step shown, in both cases wherever not "--";
  - the VERDICT block follows the counts above it: fewer than 597 valid gives "pipeline check"; else fewer than 60
    successes or fewer than 6 tasks with one gives "too few to judge"; else one line per score (or, if no step
    qualifies as matched time, "no verdict" and why).
EXPECTED (not a pass condition): the matched time is step 150. This assumes that E1's successes end when T1's and
  T3's did (step 162 or later), with more than a tenth of them ended by step 200. Another step is not a failure of
  the run: paste it.
FAIL IF: an analysis ends in a traceback, prints "nan" or stops on a row or a file; counts do not add up; a
  baseline named above reads a number other than 0.500; or check_logs reports a problem that is not a crashed episode.
  A shard that stopped (a simulator crash ends it) keeps its finished episodes: paste its output and do not
  resubmit into e1_full before we have looked. With 597 or more valid episodes the run is still judged.
PASTE BACK: C1's commit and job id and everything C2 prints.
```

Replayed 2026-12-24 on the laptop: the three COMMAND blocks verbatim with bash against the job fakes (`sbatch` a
shell function, `sha256sum` -> `shasum`, fake chunks padded to horizon 50). A: T1- and T3-like logs print the
"later" lines and "Elapsed time: REFUSED". B: 8 + 8 ids per run, both K verdicts, "same ids in both runs: True",
analyze_monitor exit 0 with "pipeline check", exit 1 on K=1, the resubmission refused, empty diff. C: 332 + 331,
663 checked, both analyses exit 0, "no verdict" because the fake episodes are 12 steps long. The fetch/switch lines
and the greps of installed source cannot be replayed.

### Review retry (step 4.3)

Two blockers and four nits; no computed number, threshold, gate or order changed.

- Test added: `test_the_gates_count_every_success_and_the_verdict_counts_only_tasks_with_pairs` (663 episodes, 62
  successes in 6 tasks, 6 ending at step 100; matched time 150 with 56 running; 4 contributing tasks: task 5 has no
  failure, task 4 has no success running). Written after the code. In a scratch copy, three mutants survive the old
  file and are caught now: the gate counts only successes still running; the gate's tasks are the tasks with pairs
  (whenever a matched time exists); the verdict's contributing tasks are the tasks with a success.
- `monitor.time_matched_auroc` deleted (the script had been its only caller). The two clock-leak tests in
  `test_core.py` now call `values_at` + `auroc`, what the script runs; IMPLEMENTATION updated. Mutants caught:
  `values_at` not cut at t (both core tests); the script's table reading the final maximum (the golden table).
  `monitor.episode_auroc` has no non-test caller either, but had none at b10ded2; left alone.
- CLUSTER CHECK: A marked PASS (user, b10ded2); C's baselines "wherever not --"; C's step 150 moved from PASS IF to
  EXPECTED.
- Suite speed: both slow T4 tests left as they are. Their time is mostly one torch import per fake job (the
  `run_eval.py` subprocess). Running the two shards side by side would no longer test a shard that starts after the
  other has finished, and dropping a step of either job would lose coverage.

Verify: import check -> worktree; `pytest -q` 472 passed, 54 s at load average 4 to 6 (69 s at 11); ruff gate and
py_compile clean. `analyze_monitor.py` and `analyze_time.py` print byte-identical output before and after this
retry on a synthetic 663-episode log (661 valid, full verdict).

### Third try (step 4.3, the user said yes): every input of the verdict is pinned

One BLOCKER: with `head["scores"]` taking the family-only value in place of the headline, all 472 tests passed.
Tests and docs only; `scripts/` and `redqueen/` are byte-identical to what the second review saw (diff hash and
per-file hashes compared before and after).

- New test `test_each_verdict_line_reports_its_own_score_and_its_own_counts` (E below). It runs `main()` on episodes
  held in memory (only `load_run` and `tasks_and_families` replaced), so the call site of the verdict is covered too.
  597 valid, 60 successes, 6 tasks with a success: all three gates at their edge. Valid at step 150: 551; successes
  there: 54, in 5 tasks; tasks with pairs: 4; tasks running: 9 of 10; strata with pairs: 8.
- One score per branch, family-only on the other side of 0.5 from the headline for all three. Expected headline by
  pair counting in the test, expected p exact (rank-sum counting per stratum, convolved; checked once against
  `exact_p`'s enumeration on 20 random draws): 0.00156, 0.00937, 0.02105, none at the shuffle floor, and the third
  would pass as "predicts" if p were one-sided. Each verdict line's "headline X, p = Y" equals its table row.
- `ok_steps=50` case: the whole no-matched-time sentence, with its success count (177) by hand. It was a survivor.
- Written after the code, so each is shown by the mutants below. Added time: 0.4 s. IMPLEMENTATION "Tests" updated.

Verify: import check -> worktree; `pytest -q` 473 passed in 55 to 58 s; ruff gate and py_compile clean on the test
file; no shell or job script changed.

Mutants (scratch copy, `test_t4_headline.py`): 45 run, 45 caught now, 13 of them survived the file as it was before
this try. Tests: E = the new one; V = verdicts on 663; G = gates count every success; N = cannot be judged;
H = hand-made log headline; S = small log pipeline check; P = proving run with nothing to compare; F = p against
enumeration; M = matched time at 90%.

| mutant | caught by | before this try |
|---|---|---|
| value=family-only (BLOCKER) | E | survived |
| value=interval low | E | survived |
| value=interval high | E | survived |
| value=p | V E G | caught |
| value=naive AUROC | E | survived |
| value=pooled time-matched AUROC | E | survived |
| value=next score's | V E G | caught |
| value=action_norm row | V E G | caught |
| value=step 100 | E | survived |
| value=step 200 | V E G | caught |
| headline strata=task only | E H | caught |
| p=next score's | V E G | caught |
| p=timestep row | V E G | caught |
| p=interval low | V E G | caught |
| p=interval high | V E G | caught |
| p=step 100 | E | survived |
| p=one-sided | E F H | caught |
| p shuffled within family only | E H | caught |
| p shuffled across everything | P E H | caught |
| interval=next score's | E | survived |
| interval=family-only value twice | E | survived |
| interval high/low swapped | E | survived |
| contributing=tasks with a success | E G | caught |
| contributing=tasks with a success running | E G | caught |
| contributing=all tasks | V E G | caught |
| contributing=strata with pairs | V E G | caught |
| total=tasks running at t | E | survived |
| total=tasks with a success | V E G | caught |
| contributing and total swapped | V E G | caught |
| valid=running at matched time | E S | caught |
| valid=failures | N V E S | caught |
| successes=running at matched time | E G | caught |
| successes=failures | N | caught |
| success tasks=running at matched time | E G | caught |
| success tasks=tasks with pairs | N E G | caught |
| success tasks=all tasks | N | caught |
| main passes families as tasks | E | survived |
| main counts invalid as valid | P | caught |
| matched time=earliest | V E M G | caught |
| matched time=all episodes | P M | caught |
| line=next score's numbers | V E G | caught |
| results keyed in reverse order | V E G H | caught |
| baseline judged instead of a score | V E G | caught |
| no-verdict line counts all episodes as successes | N | survived |
| no-verdict line reason replaced | N | caught |
