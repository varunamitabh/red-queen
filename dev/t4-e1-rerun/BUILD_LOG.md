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
