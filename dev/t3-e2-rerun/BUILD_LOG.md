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

### CLUSTER CHECK T3/3.3
The full block is under step 3.2 at the end of this file.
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

## Step 3.2: the analysis shows where the lift comes from and prints the verdict (base 433aa0e)

### Micro-plan
Files: `scripts/analyze_search.py` (new sections printed after all existing output; one guard around the bootstrap),
`tests/test_t3_analyze.py` (new), `docs/IMPLEMENTATION.md`. `search.sbatch`, `search.py`, `stats.py` unchanged: every
verdict exits 0 and `set -e` already fails the job if the analysis fails.
Invariants / patterns at risk: I3 (invalid counted with reasons), I5 and P7 (family by suite and 0-based index), I8 (n and
Wilson interval on every rate), P2 (saturated, undefined), P8 (unmatched and reasonless rows counted), P15 (diagnostic
labelled).
Edge cases: family with no episode in an arm; zero uniform failures; all invalid in one or both arms; empty log; one arm;
extra arm; rule boundaries.
Worked example: index 1101 -> task id 1102, Language Instructions (index 1100 is Camera Viewpoints). Adversary 9 episodes,
8 valid, 5 of them Language: Language budget share 5/9 = 55.6% (over all episodes), not 5/8. Uniform 190 failures of 200
valid = 0.950 -> saturated; 189 -> not. Ceiling for 120/200 = 1.67x.

Section 7: none. No existing number changes; the new ones are additional. No log field changes. No RESULTS entry.

### Test first
38 tests; with the script unchanged, 36 failed, 2 passed (fixture indices; sbatch already propagates a failed analysis).
Key failures: no `VERDICT:` line; missing table rows; `IndexError: index -1 is out of bounds` (uniform arm all invalid).
`BASE_MIXED` and `BASE_SATURATED` in the test are the stdout of the base script (`git show 433aa0e:...`) on those runs.

### Verification (worktree root, PYTHONPATH="$PWD")
- import check: `.../.worktrees/t3-e2-rerun/redqueen/__init__.py`
- `python -m pytest -q`: 309 passed (271 before, 38 new); `py_compile`: ok; `bash -n search.sbatch`: ok; ruff: passed
- Differential, 120 random runs against the base script: base stdout is an exact prefix of the new stdout in all 116 where
  base did not crash; the 4 base crashes were a uniform arm with no valid episode. Shares summed to each arm's episodes.
- Mutants (scratch copy, `test_t3_analyze.py`), 27 of 27 caught: `<=` 180; threshold on episodes; `max` for `min`; `> 95%`;
  saturation from the adversary; saturation over all episodes; `lo >= 1`; `hi <= 1`; point lift for `lo`; saturation
  after the interval; saturation before size; Language claim at equal share; claim always; no undefined-lift branch;
  ceiling from adversary; share over valid; rate over all episodes; index +1; index -1; no unmatched group; first reason
  only; reasonless row skipped; outside includes unmatched; includes invalid; no empty-uniform guard; bootstrap seed
  changed; `search.sbatch` swallowing a failed analysis.

### Decisions
- Zero uniform failures with enough episodes and no saturation prints "inconclusive: the lift is undefined".
- A uniform arm with no valid episode no longer crashes: the lift prints as nan and the verdict is pipeline check.
- The verdict's share list includes the `unmatched` group. Outside-Language leaves unmatched rows out and says so.
- With other arms beside `adversary` and `uniform`, they are tabulated and the verdict compares the pair.
- PLAN's follow-up says the docstring was wrong that `raw hits` was called "touched" in RESULTS 2026-12-02. The script at
  fd91602 did print that number under `touched`, so the statement looks right; the sentence was removed anyway, as history.
- The verdict is printed to the job log only, not to a file; `source scripts/hpc/env.sh && python scripts/analyze_search.py <dir>` reprints it.

### CLUSTER CHECK T3/3.3
```
CLUSTER CHECK T3/3.3
PURPOSE: (A) the real job drops the two ids, real lerobot-eval accepts the eval seed in the search loop, and the
  analysis runs on real logs. (B) the E2 result, judged by the rule of PLAN 3.3 as the code prints it.
BEFORE: cluster checkout on branch rq-t3-e2-rerun at the step 3.2 commit (git rev-parse --short HEAD); RQ_ROOT set.
COMMAND A (proving run, from the repo root):
  sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=2,BATCH=4,TAG=t3_prove scripts/hpc/search.sbatch
COMMAND B (full run, only after A passes):
  sbatch <account/partition/GPU flags> --export=ALL,RQ_ROOT=$RQ_ROOT,ROUNDS=10,BATCH=20,SEED=1,TAG=t3_full scripts/hpc/search.sbatch
  (Do not set EVAL_SEED, NAS or K: the defaults 1000, 10 and 4 are the protocol.)
RUN LENGTH: A 16 episodes, about 11 min. B 400 episodes, about 3.7 h.
PASS IF (A / B):
  - sacct: COMPLETED, 0:0.
  - job output has "excluded libero_10/1292 (registry index 1291): ..." and "excluded libero_10/1401 (registry index
    1400): ...", "pool: 663 scenarios, 14 cells", and "seeds: samplers 0, lerobot-eval 1000" / "samplers 1".
  - check_logs, for each of the two arms: "checked 8 of 8 episodes in 1 episodes.jsonl" / "200 of 200",
    "eval_seed in episodes.jsonl: 1000 8" / "1000 200", "OK: logs carry chunks, features and state".
  - meta.json: "eval_seed": 1000, "pool_size": 663, "n_action_steps": 10, "k_samples": 4, "stable_steps": 10,
    "clean_language": true, "seed": 0 / 1.
  - "by family" table: rows only for Objects Layout, Robot Initial States, Language Instructions, Light Conditions and
    unmatched; unmatched episodes 0 in both arms; each arm's episodes column adds to 8 / 200.
  - A: invalid is expected to be "0 invalid" per arm, and the last line starts
    "VERDICT: fewer than 180 valid episodes in an arm (" ... "a pipeline check, not a verdict.".
  - B: exactly one "VERDICT:" line, not the "fewer than 180" one. Which of the others it is, is the result:
    "the adversary finds failures faster than uniform sampling" (with the shares), "inconclusive",
    "saturated, no verdict" (find out why), or "unexpected" (stop and investigate). None of these fails the job.
  - --seed count 16 --seed=1000 / 400; defective-index count 0.
FAIL IF: the job fails or exits non-zero; check_logs prints FAILED or another row count; lerobot-eval rejects --seed;
  a sealed family (Camera Viewpoints, Background Textures) or any unmatched episode appears; a line or field above is
  missing or differs; either count is off; any invalid episode in A whose reason starts "crashed" (explain before B);
  B prints the "fewer than 180" verdict (explain the invalid reasons; it is not a result).
  Do not rerun B with a new SEED to get a different verdict.
PASTE BACK, for each run (D = the directory in the job's first "E2: ... -> DIR" line):
  the whole job output (slurm-rq-search-<jobid>.out);  cat $D/meta.json;  git rev-parse --short HEAD
  sacct -j <jobid> --format=JobID,State,ExitCode
  grep -ho -- '--seed=[0-9]*' $D/*/episodes.jsonl | sort | uniq -c
  cat $D/*/episodes.jsonl | grep -cE '"task_index": (1400|1291),'
IF B CRASHES OR TIMES OUT: the analysis is skipped. From the repo root, with RQ_ROOT set (env.sh activates the conda env),
  run  source scripts/hpc/env.sh && python scripts/analyze_search.py $D  and paste that too.
```
Unverified until run: what LeRobot does with `--seed` inside the loop; the 14 cells and the run lengths.

## Step 3.2, FAIL retry 1 (same base 433aa0e)

Blocker: `episode(suite=)` was never used and no row came from another suite. Nits: rounded saturation and three Language
claim variants passed; the crash-recovery command; IMPLEMENTATION omitted a failed `search.py`.

Micro-plan: tests and docs only; `scripts/analyze_search.py` unchanged (no new test exposed a defect). Patterns: P7
(suite in the key), P2 (saturation boundary), P15 (what the claim compares). Section 7: none.

Tests (13 new): a libero_goal row at registry index 2500 (libero_goal has 2470 tasks; libero_10 has Light Conditions
there) lands in `unmatched`; 180 of 190 (94.7%) is not saturated; 11 claim cases where only the budget shares decide.

Mutants (scratch copy, `test_t3_analyze.py`, unmutated 51 passed), 17 of 17 caught, each by a failed assertion:
`round(rate, 2) >= 0.95`; every row looked up as libero_10 (new suite test only); suite ignored; claim on valid-episode
share; `>=`; counts; valid counts; both counts over uniform's total; share of failures; Language failure rate; share
rounded to 2 places; to 1 place; adversary share > 0.3; > 0.5; adversary all-episode vs uniform valid share; the
reverse; unmatched rows left out of the total.

Verification: import from the worktree; full suite 322 passed (309 before); `py_compile` ok; ruff gate passed;
`bash -n scripts/hpc/search.sbatch` ok.

## Merge support: main (070f218) into rq-t3-e2-rerun (830d260), 2026-12-24

- `docs/RESULTS.md`: conflict resolved, both entries kept (run result of 2026-12-24 first, then the code change of
  2026-12-23, both above the T2 entries). Main's lines are unchanged. In the code-change entry only "No run has used
  this code yet." was replaced by a pointer to the run entry. All `!!` labels kept.
- `docs/IMPLEMENTATION.md`: test count 271 -> 322, suite time "about 25 s" -> "about 45 s".
- Import check: inside the worktree. `pytest -q`: 322 passed, twice (62 s, then 44 s; load average about 5.7 at the
  second). ENGINEERING 3.2 asks for under a minute. ruff gate on the 8 changed Python files, compile, `bash -n` on
  `search.sbatch`, `git diff --check`: clean. No conflict markers. No code, test or job script changed.
- Nothing staged or committed; `docs/RESULTS.md` still shows `UU` until the orchestrator adds it.
