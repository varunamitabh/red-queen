# T3 build log

## Step 3.1: the search leaves out the defective ids and fixes the rollout seed (base 607f8bd)

### Micro-plan
Files and functions:
- `redqueen/splits.py`: `DEFECTIVE` (keyed by `Scenario.key`, "suite/task id") and `drop_defective(pool, suite, split)`.
- `scripts/hpc/search.py`: call it on the suite's unfiltered pool (before `--levels`/`--families`), print each dropped
  scenario with the reason; `--eval-seed` (default 1000) passed as `--seed=` to every `lerobot-eval` call; `eval_seed` in
  meta; the round's `lerobot_args` in the arm recorder's `run_meta`.
- `scripts/hpc/search.sbatch`: `EVAL_SEED` (default 1000); extend the `grep` that copies lines into the job log.
- `scripts/language_ids.py`: use `DEFECTIVE`; output unchanged.
- tests: new `tests/test_t3_search.py`; the search stand-in in `tests/test_t0_search_checks.py` also records argv.

Invariants / patterns at risk: I1 (manifest and load_split unchanged), I5, I6 (eval seed on every row), I7 (guard
unchanged); P7 (1-based id vs registry index), P8 (missing excluded id raises), P9 (sbatch env list, docs).
Edge cases: exhausted pool; budget one above the reduced pool; same id in another suite; filters that leave the ids out;
validation split (ids are loop-pool only, splits are disjoint: checked against the manifest); seed in every round.

Worked example: task id 1401 -> key libero_10/1401 -> registry index 1400, never in --env.task_ids. Task id 1292 ->
registry index 1291, never. Neighbours in the loop pool stay: task ids 1399, 1291, 1290 -> indices 1398, 1290, 1289.
(Task ids 1400 and 1293 are validation scenarios.) LIBERO-10 loop pool 665 -> 663.

Section 7: BREAKS COMPARABILITY with earlier E2 runs (pool and rollout seed); BREAKS LOG FORMAT, additive: search rows
gain `eval_seed` and `lerobot_args`.

Pre-change `language_ids.py` sha256[:16] (n, seed): (10,1) 32d90e65e7163d45, (60,1) b406d552a9c23a35,
(60,7) aee398f4c09ff952, (70,3) fd06212229c1ef3d.

### Test first
New `tests/test_t3_search.py`. First run failed only on import, so it was rerun against do-nothing stubs (`DEFECTIVE`
with placeholder reasons, `drop_defective` returning `(pool, [])`; removed afterwards). Key failures:
`assert [] == [1292, 1401]`; `DID NOT RAISE ValueError`; `Extra items in the left set: 1400`;
`assert [[], [], [], []] == [['--seed=1000'], ...]`. Passing against the stubs, as they should: the four
`language_ids.py` digests, the other-suite and validation cases, and the `--levels`/`--split`/`--families` runs
(guards; see mutants). `--families "Camera Viewpoints"` in the first draft was wrong (a sealed family, empty pool) and
is now "Light Conditions".
The stand-in in `tests/test_t0_search_checks.py` now records argv (`ARGV_LOG`), and `run_search` takes `flags`, `env`.

### Verification (all from the worktree root with PYTHONPATH="$PWD")
- import check: `.../.worktrees/t3-e2-rerun/redqueen/__init__.py`
- `python -m pytest -q`: 254 passed (234 before, 20 new)
- `py_compile` (5 changed Python files): ok; `bash -n scripts/hpc/search.sbatch`: ok; ruff gate: All checks passed
- `git status`: 6 modified, `tests/test_t3_search.py` and `dev/t3-e2-rerun/` new

Mutants (scratch copy, `test_t3_search.py` plus T2's defective-draw test), 13 of 13 caught (failures in brackets):
ids read as registry indices (12); id not keyed on suite (1); missing id not raised (2); missing check also on
validation (2); exclusion after the filters (2); only the adversary's pool excluded (1); sampler seed passed as eval
seed (3); eval seed only in round 0 (3); sbatch drops `--eval-seed` (1); sbatch passes `SEED` as eval seed (2); sbatch
grep not extended (2); `lerobot_args` not updated per round (1); `language_ids.py` stops excluding (4).

### Decisions
- `DEFECTIVE` and `drop_defective` live in `redqueen/splits.py`, keyed by `Scenario.key`. `load_split` is unchanged, so
  other scripts still load both ids (PLAN "Not in T3").
- The missing-id raise applies to `--split loop_pool` only: validation legitimately holds neither.
- `scripts/check_logs.py` (changed after review, see "FAIL retry 1"): ENGINEERING section 7 requires it in the same step.
- The default `TAG` does not include `EVAL_SEED`; a second run under the same tag gets the existing timestamp suffix.

### CLUSTER CHECK T3/3.3 (draft, 3.1 part only; 3.2 and the verdict rule are added later)
```
CLUSTER CHECK T3/3.3 (proving run)
PURPOSE: the real job drops the two ids and real lerobot-eval accepts the eval seed in the search loop.
COMMAND: repo root on the cluster, branch rq-t3-e2-rerun:
  sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=2,BATCH=4 scripts/hpc/search.sbatch
  (EVAL_SEED not set: default 1000. Full run: ROUNDS=10,BATCH=20,SEED=1.)
RUN LENGTH: 16 episodes, about 11 min (PLAN 3.3).
PASS IF: the job ends COMPLETED with exit code 0:0 (sacct), and for each of the two arms check_logs prints
  "checked 8 of 8 episodes in 1 episodes.jsonl", "eval_seed in episodes.jsonl: 1000 8" and
  "OK: logs carry chunks, features and state" (200 of 200 and "1000 200" in the full run);
  the job output has "excluded libero_10/1292 (registry index 1291): ..." and
  "excluded libero_10/1401 (registry index 1400): ...", "pool: 663 scenarios, 14 cells" and
  "seeds: samplers 0, lerobot-eval 1000" (samplers 1 in the full run); meta.json has "eval_seed": 1000 and
  "pool_size": 663; the --seed count below is 16 --seed=1000 (400 in the full run); the defective-index count is 0.
FAIL IF: the job fails or exits non-zero, check_logs prints FAILED or a row count other than the one above for either
  arm, lerobot-eval rejects --seed, any line or field above is missing or differs, or either count is off.
PASTE BACK (D = the directory in the job's first "E2: ... -> DIR" line):
  the job output;  cat $D/meta.json
  sacct -j <jobid> --format=JobID,State,ExitCode
  grep -ho -- '--seed=[0-9]*' $D/*/episodes.jsonl | sort | uniq -c
  cat $D/*/episodes.jsonl | grep -cE '"task_index": (1400|1291),'
```
Unverified: what LeRobot does with `--seed` inside the loop (the stand-in ignores it).

## Step 3.1, FAIL retry 1 (same base 607f8bd)

Blockers: (1) no test showed which seed the samplers get; (2) new row fields without a `check_logs.py` check. Nits: the
CLUSTER CHECK PASS IF (updated above) and the untested `--eval-seed` default.

Micro-plan: tests in `tests/test_t3_search.py`; `scripts/check_logs.py` gains `eval_seed_setting` (and `setting_line`,
shared with `language_setting`, whose output is unchanged). Patterns: P8 (a missing field must not pass silently), P9.
Section 7: no further impact; the RESULTS entry names the checker.

How the checker tells the rows apart: a search log is one with a row whose `experiment` is E2 (only `search.py` writes
it; `run_eval.py` rows have none). Rows written before this step have neither `eval_seed` nor `lerobot_args`
(`git log -G lerobot_args -- scripts/hpc/search.py` is empty), and no field or version tells them from a new row that
lost both. So: neither field on any row passes and prints `not recorded`; either field on any row requires, on every
row, one common `eval_seed` and exactly the token `--seed=<eval_seed>` in `lerobot_args`.
Not caught: a new log that lost both fields on every row (the printed line and the PASS IF expose it); two arms with
different seeds (each file is judged alone, and the job checks one arm at a time).

Tests first: with `check_logs.py` unchanged, 13 failed, 24 passed (`assert 'FAILED' in '... OK: logs carry chunks,
features and state'`). The two sampler and default tests passed then, the code being right; see mutants.

Mutants (scratch copy, `test_t3_search.py` and `test_t0_check_logs.py`, unmutated 47 passed), 16 of 16 caught: sampler
seeded from eval_seed; sampler seed ignored; uniform arm ignores the seed; `--eval-seed` default 0; substring match of
`--seed`; extra `--seed` allowed; `lerobot_args` not checked; only the first row checked; two values not reported;
missing eval_seed not reported; old log decided by eval_seed only; decided by the first row; no exemption for old logs;
every log treated as a search log; seed check never called; line not printed.


Verification: import from the worktree; full suite 271 passed (254 before); `py_compile` (6 files) ok; `bash -n
scripts/hpc/search.sbatch` ok; ruff gate passed; `git status` adds only `scripts/check_logs.py` to the earlier list.
