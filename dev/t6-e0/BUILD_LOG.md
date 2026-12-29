# T6 (E0) build log

## Step 6.2: run the original tasks through the existing launcher (base 319ea3d)

### Micro-plan

Files and functions:
- `redqueen/originals.py` (new): `ORIGINAL_TASKS` (4 suites x 10, stock order), `register_original_tasks(suite)`
  (file check, replace `task_maps[suite]` and `task_order_dict[suite]`, verify through the benchmark class),
  `refuse_original_tasks(rows, where)` (the one shared refusal).
- `scripts/hpc/run_eval.py`: `--original-tasks`; rows get `original_tasks` and `n_action_steps`.
- `scripts/hpc/search.py`: meta gets `original_tasks: False` (the other writer of rows).
- `redqueen/lerobot_hooks.py` `reset`: `init_state_id` = the counter read before LeRobot's reset, modulo the number
  of stored states (today: counter after reset minus 1, no modulo). Recorder unchanged.
- `scripts/check_logs.py`: original-tasks logs: exactly (10 tasks) x (start states 0..n-1) once each; task name at
  each index; no mix with variant rows; `n_action_steps` equals the argument; a policy call every n steps.
- Refusals: `pairing.logged_rows` (compare_hooks, compare_language), `search_checks.match_round_rows` (search),
  `analyze_monitor.read_rows` (monitor, time, lead, object map), `analyze_search.py`, `summarize_rollouts.py`.
- `scripts/hpc/e0.sbatch` (new); tests `tests/test_t6_originals.py`; `_fake_libero_env` gets the start-state counter.

Invariants at risk: I1 (originals must not be exam scenarios), I5/P7 (index 0 of originals is not variant 0),
I6 (n_action_steps, original_tasks recorded), I7 (fresh directory), I9 (in-process envs).
Patterns: P1/P13 (registration that does not take effect), P8, P9, P12, P13.
Edge cases: flag absent; unknown/two suites; missing .bddl or .pruned_init; several episodes per task; start states
that skip or repeat; wrap past the stored states; old rows without the new fields; mixed logs.

§7 impact: BREAKS LOG FORMAT (new fields `original_tasks`, `n_action_steps` on run_eval rows). No number changes
meaning: every earlier run used one episode per task, where the old and new `init_state_id` are both 0.

Worked examples:
- (libero_spatial, 0): originals = "..._between_the_plate_and_the_ramekin_..."; variants = classification id 1.
- Stock index 5 of libero_spatial = "..._on_the_ramekin_..." (one of the four MuJoCo-affected tasks).
- Start state: counter 3 with 50 states -> row 3, counter then 4. Counter 3 with 3 states -> row 0 (a repeat).
- Policy calls: n_action_steps 10, 25 steps -> chunk_step [0, 10, 20]; n_action_steps 1, 3 steps -> [0, 1, 2].
- e0 array tasks: 0 = arm P spatial (n=1, 10 eps), 3 = P libero_10, 4 = R spatial (n=10, 30 eps), 7 = R libero_10.

Source facts used by the fakes: the orchestrator's read of 2026-12-27 of LIBERO-plus 4976dc3
(`libero/libero/benchmark/__init__.py`), LeRobot e581c1d (`sim/integrations/libero.py`, `lerobot_eval.py`) and stock
LIBERO's `libero_suite_task_map.py` (master). Not listed there = UNVERIFIED.

### Test-first record

Skeleton `originals.py` (empty names, no-op functions), tests written, then `pytest tests/test_t6_originals.py`:
63 failed, 2 passed. Key lines: `assert [('libero_spa...able_5'), ...] == [('pick_up_th... plate'), ...]` (variants
still registered); `assert [0, 1, 2, 3, 4] == [0, 1, 2, 0, 1]` (start state not taken modulo the count);
`summarize_rollouts.py` printed `rate 1.000` for an original row labelled as a variant. The 2 that passed at that
point are behaviour the old code already had (an extra reset shows as a skip; several episodes of one task get
their own file, counters and hold).
Added after the code (shown by mutants): the duplicate-row case and the refusal-past-the-first-row test.

### Mutants (scratch copy outside the worktree; all 12 caught)

1. `init_state_id` = counter after reset minus 1 (the old code). 2. `task_order_dict` not replaced. 3. Originals
registered in sorted order. 4. Start states compared as sets in check_logs. 5. Call spacing replaced by "first call
at step 0". 6. No refusal in `read_rows`. 7. Refusal reads only the first row. 8. `logged_rows` does not refuse.
9. e0 arm R with 10 episodes. 10. `N` does not change the TAG. 11. check_logs accepts a mixed log (`any` for `all`).
12. Registration checks only the .bddl files.

### Commands and results

- Import check (from `/`, PYTHONPATH=worktree): `.../.worktrees/t6-e0/redqueen/__init__.py`.
- `PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q`: 649 passed (582 at the base commit), 122 s.
- `ruff check --isolated --target-version py310 --select E9,F,B,BLE,S110 <changed .py>`: All checks passed.
- `py_compile` on changed Python: ok. `bash -n scripts/hpc/e0.sbatch`: ok.
- Both snippets of the CLUSTER CHECK run locally on a fake `libero.libero` and hand-made logs (syntax and logic only).

### Files

New: `redqueen/originals.py`, `scripts/hpc/e0.sbatch`, `tests/test_t6_originals.py`. Changed:
`redqueen/{lerobot_hooks,pairing,search_checks}.py`, `scripts/{check_logs,analyze_monitor,analyze_search,summarize_rollouts}.py`,
`scripts/hpc/{run_eval,search}.py`, `tests/test_core.py` (fake start-state counter), IMPLEMENTATION, RESULTS.

### Decisions a later builder (6.3) must know

- Rows: `original_tasks` true, `task_index` 0..9 in stock order, `init_state_id` = stored start state used,
  `n_action_steps` 1 (arm P) or 10 (arm R), `experiment` E0. Pair the arms on (suite, task_index, init_state_id).
- Layout: `$RQ_OUT/e0/<TAG>/<P|R>/<suite>/episodes.jsonl`; TAG `e0` (full) or `e0_n2` (trial).
- `analyze_monitor.read_rows` and `pairing.logged_rows` refuse these rows on purpose: analyze_e0.py needs its own
  reader.
- First-frame success is `first_success_step is not None`; hooked episodes run on past it for the hold, which changes
  nothing before it.
- check_logs expects all 10 tasks of the suite, so a hand run on fewer `--env.task_ids` fails it.
- e0.sbatch does not run summarize_rollouts.py (it refuses these rows).

### Fix run after review 1 (FAIL: three weak tests; the code was found right)

Tests only, plus IMPLEMENTATION and the cluster block below; no change to the code under test (no new test found a
defect). These tests were written after the code, so the evidence is the mutants.

- `write_originals` now takes per-episode (steps, call steps) and a chunk horizon of 50, so a log with too few calls
  fails for the replanning check alone, not for "steps over calls exceeds the horizon".
- Added: a call every 4 steps with one call only, the last call missing, the calls stopping early, the first call
  late (two ways), each in one episode of 20 with the exact problem list; a passing log with episodes of 1, 3, 4, 5,
  8 and 10 steps (calls [0], [0], [0], [0,4], [0,4], [0,4,8]); exact "N of 20 rows do not record n_action_steps 4"
  lines (20 of 20, and 1 of 20 where only that check can see it); two different `lerobot_args` in one log; a missing
  `--policy.n_action_steps`.

Mutants of `scripts/check_logs.py` in a scratch copy, `pytest tests/test_t6_originals.py -k check_logs` (baseline:
25 passed). All 8 caught: the reviewer's three (`np.all(np.diff(calls) == every)`: 5 failed; `wrong = 0`: 3 failed;
`if False:` on the lerobot_args check: 1 failed); single call accepted: 1 failed; truncated calls accepted: 3 failed;
late start accepted: 2 failed; `arange(0, n_steps + 1, every)`: 3 failed; `arange(0, n_steps - 1, every)`: 18 failed.

Checkpoint: import check from `/` prints the worktree; full suite 658 passed, 98 s; ruff gate, `py_compile`,
`bash -n scripts/hpc/e0.sbatch` and `bash -n` on the cluster block's commands: clean.

Suite time: T6's slow tests are subprocesses that import torch (the end-to-end job about 4 to 7 s, the two
`run_eval.py` runs about 1.5 to 3 s each) or start a script (about 0.2 s each). The `check_logs` tests already run
in-process, and no two tests share a run, so neither change the brief allowed would remove most of it. Left as is.

### CLUSTER CHECK T6/6.4 (the trial: 160 episodes, both arms)

PURPOSE: the real LIBERO-plus and LeRobot take the registration; the original tasks load with clean instructions;
start states 0 and 1 are really used and differ; the policy is asked again every `n_action_steps` steps; the step
limits hold; the time per episode. Success rates of this trial are NOT a result.

Before: the branch `rq-t6-e0` (with this step committed) must be in the cluster clone; that needs a push, which only
happens at the user's request. `MUJOCO_GL=osmesa` does not work there: leave it unset.

COMMAND (from the repo root of the cluster clone):

```bash
git fetch origin && git checkout rq-t6-e0 && git log --oneline -1
export RQ_ROOT=<as before>
source scripts/hpc/env.sh
echo "expected: $(pwd -P)/redqueen/__init__.py"
(cd / && python -c "import redqueen; print(redqueen.__file__)")   # from / so the local folder cannot answer

# A. stored start states per original task (login node, no GPU)
python - <<'PY'
from pathlib import Path
import torch
from libero.libero import get_libero_path
from redqueen.originals import ORIGINAL_TASKS
for suite, names in ORIGINAL_TASKS.items():
    folder = Path(get_libero_path("init_states")) / suite
    print(suite, "start states per task:", [len(torch.load(folder / f"{x}.pruned_init", weights_only=False)) for x in names])
PY

# B. the trial: 8 array tasks, 20 episodes each
sbatch <account/partition/GPU flags> --array=0-7 --export=ALL,RQ_ROOT=$RQ_ROOT,N=2 scripts/hpc/e0.sbatch

# C. after all 8 have finished
grep -hE "^(run dir|commit|uncommitted changes|lerobot commit|libero-plus commit|original-tasks|clean-language|wall=|checked |original_tasks|n_action_steps|OK|FAILED|job OK)" \
  slurm-rq-e0-<jobid>_*.out
python - "$RQ_OUT/e0/e0_n2" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np, torch
from libero.libero import get_libero_path
LIMIT = {"libero_spatial": 280, "libero_object": 280, "libero_goal": 300, "libero_10": 520}
root = Path(sys.argv[1])
for log in sorted(root.glob("*/*/episodes.jsonl")):
    rows = [json.loads(x) for x in open(log)]
    suite = rows[0]["suite"]
    stored, apart, wrong = {}, {}, []
    for r in rows:
        i = r["task_index"]
        first = np.load(log.parent / r["file"])["state"][0]
        q = slice(1, 1 + (len(first) - 1) // 2)  # the state is time, qpos, qvel: these columns are all qpos
        if i not in stored:
            f = Path(get_libero_path("init_states")) / suite / f"{r['task_name']}.pruned_init"
            stored[i] = np.asarray(torch.load(f, weights_only=False))
            assert stored[i].shape[1] == len(first), ("state width", i, stored[i].shape[1], len(first))
            apart[i] = round(float(np.abs(stored[i][0, q] - stored[i][1, q]).max()), 3)
        nearest = int(np.abs(stored[i][:, q] - first[q]).sum(axis=1).argmin())
        if nearest != r["init_state_id"]:
            wrong.append((i, r["init_state_id"], nearest))
    bad = [r["invalid_reasons"] for r in rows if not r["valid"]]
    print(f"\n{log.parent.relative_to(root)}: {len(rows)} episodes, invalid {len(bad)} {bad}, "
          f"start states {dict(sorted(Counter(r['init_state_id'] for r in rows).items()))}")
    print(f"  nearest stored state differs from the recorded one (task, recorded, nearest): {wrong or 'none'}")
    print(f"  stored states 0 and 1, largest qpos difference per task: {[apart[i] for i in sorted(apart)]}")
    print(f"  max steps {max(r['steps'] for r in rows)}, limit {LIMIT[suite]}; steps of episodes without stable "
          f"success: {sorted({r['steps'] for r in rows if not r['success']})}")
    print(f"  seconds per episode: median {np.median([r['wall_s'] for r in rows]):.0f}")
    for i, text in sorted({(r['task_index'], r['instruction']) for r in rows}):
        print(f"  {i}: {text}")
PY
```

RUN LENGTH: 160 episodes. Estimate from PLAN's figures: about 3 GPU-hours in all if every episode fails; the longest
task (arm P, libero_10) about 1 h.

PASS IF, all of:
- Code: the printed redqueen path is the `expected:` file of this clone (the jobs import that install, not the folder
  they are submitted from); every job shows `uncommitted changes to tracked files: none`, a `lerobot commit:`
  starting `e581c1d` and a `libero-plus commit:` starting `4976dc3`.
- A: every one of the 40 counts is at least 30.
- B: 8 jobs end with `job OK:`; each has `original-tasks: <suite> holds ...`, `checked 20 of 20 episodes`,
  `original_tasks in episodes.jsonl: True 20`, `n_action_steps in episodes.jsonl: 1 20` (tasks 0 to 3) or `10 20`
  (4 to 7), and `OK: logs carry chunks, features and state`.
- C: 8 blocks, each 20 episodes, invalid 0, start states `{0: 10, 1: 10}`, nearest stored state `none` differing,
  all ten 0-to-1 differences above 0.01, max steps at most the limit, episodes without stable success all at exactly
  the limit (or an empty list), and ten instructions in plain words: no `SCENE` prefix, no underscores, no suffix.
- Time: `wall=` of each job times 5 (arm P) or 15 (arm R) is under 43200 s, the full job's time limit.

FAIL IF any of: redqueen imports from another path, a job ran with changed tracked files or at another LeRobot or
LIBERO-plus commit; a job fails (paste the end of its output); a missing-file error before the first rollout; a count
under 30 in A (arm R would repeat starts); a task listed in the nearest-state line (if only Spatial 5 or LIBERO-10
0, 1 or 7, whose states settle differently on MuJoCo 3.8.1, report it: it is not by itself a wrong start number);
a difference of 0 between states 0 and 1; an invalid episode; an unsuccessful episode shorter than its limit; the
time product over 43200 s.

PASTE BACK: the `expected:` line and the path printed under it, the output of A, of the `grep` and of the Python check in C, and the `git log --oneline -1` line.

**Note, 2026-12-28, after the trial (job 57276604, code `099e7e7`; PROGRESS).** The nearest-stored-state rule in the
block above (part C, its PASS IF and FAIL IF) failed as written and was replaced after its output was seen. It
counted the arm and gripper joints, after the first action: 21 of 160 episodes were nearest to another stored state,
none of them in Spatial 5 or LIBERO-10 0, 1 or 7. On the object columns (a second check of the same logs, its reading
fixed before its output) the recorded state was nearest in 160 of 160 episodes. Do not reuse the first rule.

## Step 6.3: the analysis (base 099e7e7)

### Micro-plan

Files and functions:
- `scripts/analyze_e0.py` (new): own reader of `<tag dir>/<P|R>/<suite>/episodes.jsonl`; `log_problems` (rule 1);
  `suite_counts`, `equal_weight_mean` (Fraction), `verdict_rule`, `crosses`; report sections; `main`.
- `redqueen/stats.py`: `suite_mean_task_ci` (resamples whole tasks within each suite; `task_bootstrap_ci` gives the
  interval of one pooled rate and no draws, so it cannot average four suites).
- Reused, not rewritten: `originals.ORIGINAL_TASKS`, `language.clean_instruction`, `pairing.rate` (Wilson) and
  `pairing.paired_lines` (exact McNemar). `read_rows`, `logged_rows` and `refuse_original_tasks` are untouched.
- `tests/test_t6_analysis.py` (new; no existing test file edited), IMPLEMENTATION, RESULTS.

Invariants: I3 (invalid counted with reasons; the judged mean includes them by D-13, the mean without them is
printed beside it), I5/P7 (rows must be originals with the original name at their index), I6 (every setting read
from the row), I8 (Wilson and n on every rate, McNemar on pairs). Patterns: P2 (zero-width interval warned), P4,
P7, P8 (other logs under the directory are named), P12, P15. §5: a trial directory, missing suite or arm, repeated
and extra start states, truncated line, first_success_step 0, exact 77.3 / 62.5 / 20 points, all invalid pairs.

§7 impact: a new quantity (E0's report). No earlier number changes; no log-format change.

Worked examples:
- 310 of 400 first-frame successes = 77.50% (rule 2); 309 = 77.25% (rule 3); 250 = 62.50% (rule 3); 249 (rule 4).
- Suites 817, 856, 821, 598 of 1000: exactly 77.3% (rule 2); the float mean is 0.7729999999999999 (rule 3).
- Spatial 53 of 100 is exactly 20 under 73 (not named); 52 is named.
- Arm R replans every 10: an episode of 280 steps has 28 calls, one of 10 steps has 1, one of 11 has 2.
- Pair key (libero_spatial, 1, 4): task_index 1, stored start state 4; arm R states 10 to 29 are in no pair.

### Test-first record

Skeleton `analyze_e0.py` (stubs returning 0 / None / "not written") and `suite_mean_task_ci`, tests written, then
`pytest tests/test_t6_analysis.py`: 80 failed, 1 passed, all on assertions (the job-arguments test reached its last
line: `Left contains one more item: 'not written'`). The 1 that passed asserts that no "without invalid" line is
printed. Found by the tests during the build: a suite with no valid episode divided by zero.
Added after the code, shown by mutants: the empty log, the script's exit status, the two "end rounded a hair under
the line" cases of `crosses`, the per-task "without invalid" line.

### Mutants (scratch copy outside the worktree; 26 run, 26 caught)

Judge stable success (17 fail); step 0 read as false (12); float mean (1); pooled mean (2); `>` for `>=` at 77.3 (2)
and at 62.5 (2); verdict without invalid episodes (2); pairs by position (1); coverage compared as sets (2); rule 1
on arm P only (8); exit 0 on no verdict (40); `main()` without `sys.exit` (1); settings read from the first row only
(7); extra lerobot_args allowed (1); no step-limit check (1); no call-count check (1); `crosses` strict above (1);
`crosses` without the rounding tolerance (first run survived; two cases added, 2 fail); exactly 20 points named (3);
invalid pairs kept (2); difference R - P (2); interval pooling the 40 tasks (2); interval resampling episodes (3);
affected tasks off by one (1); variant rows accepted (2).

### Commands and results

- Import check (from `/`, PYTHONPATH=worktree): `.../.worktrees/t6-e0/redqueen/__init__.py`.
- `PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q`: 743 passed (658 before), 128 s on a shared laptop
  (the other builder was running). `tests/test_t6_analysis.py` alone: 85 passed, about 10 s.
- `ruff check --isolated --target-version py310 --select E9,F,B,BLE,S110 <3 files>`: All checks passed.
  `py_compile`: ok. No shell or SLURM script changed.

### Files

New: `scripts/analyze_e0.py`, `tests/test_t6_analysis.py`. Changed: `redqueen/stats.py` (one function),
IMPLEMENTATION, RESULTS, this log. No existing test file was edited.

### Judgement calls

- **Arm R missing or wrong stops the verdict too** (no rate printed at all, exit 1). Rule 1 as frozen says "an
  episode is missing, or a check of 6.4 fails" and names no arm; 6.4 is both arms. Withholding can be undone by
  finishing arm R and rerunning the script; a verdict printed against the rule cannot. Arm R's numbers never enter
  the verdict (tested).
- **No rate under rule 1**, so a trial or partial directory cannot be read as a result.
- Per arm, suite and task, rates are over all episodes (what is judged, D-13), with a second "without invalid" line
  wherever one is invalid (I3). Arm P against R drops a pair with an invalid side, as compare_hooks does, and counts
  them by reason.
- Rule 1 also reads from the rows: `lerobot_args` equal to e0.sbatch's set (a changed job script needs
  `protocol_args` changed with it; the job-arguments test fails otherwise), the step limits, and
  `n_calls == ceil(steps / n_action_steps)` for valid episodes. A crashed episode stops the verdict (changed in the
  fix after review 2; this said before that it counted as a failure in the judged mean).
- "The interval crosses a line" means it holds values below the line and values at or above it.
- A source read is not a run: that the real stack's unsuccessful episodes all end at the step limit is UNVERIFIED
  until the trial (its PASS IF already asks for it).

### CLUSTER CHECK T6/6.4 (the full run: 1600 episodes), only after the trial above has passed

PURPOSE: the E0 run itself: whether our setup reproduces the published numbers, by PLAN T6's rules. Tier L proved
only the arithmetic and the refusals, on hand-made rows.

Before: the branch `rq-t6-e0`, at the commit the orchestrator names (it holds step 6.3b), must be on `origin`
(pushed only at the user's request). `MUJOCO_GL` stays unset.

**Run all 8 jobs on one GPU type. B200 is recommended, because E1 ran on it.**

COMMAND (from the repo root of the cluster clone; each part is for a new shell):

```bash
# 1. before submitting (login node)
export RQ_ROOT=<as before>
source scripts/hpc/env.sh
git fetch origin && git checkout rq-t6-e0 && git pull --ff-only && git log --oneline -1
git status --porcelain --untracked-files=no
echo "expected: $(pwd -P)/redqueen/__init__.py"
(cd / && python -c "import redqueen; print(redqueen.__file__)")
find "$RQ_ROOT/hf" -path '*smolvla_libero*' -name model.safetensors -exec sha256sum {} +
ls "$RQ_OUT/e0"                      # must not list "e0" (the trial is e0_n2)
```

```bash
# 2. submit: 8 array tasks. N and TAG left over from the trial would be exported into the jobs.
#    Use GPU flags that give one type to all 8 (B200 recommended)
export RQ_ROOT=<as before>
source scripts/hpc/env.sh
unset N TAG
sbatch <account/partition/GPU flags> --array=0-7 --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/e0.sbatch
```

```bash
# 3. after all 8 have finished. check_logs reads every .npz: use a CPU session if the login node limits that.
#    Replace <jobid> with the number sbatch printed
export RQ_ROOT=<as before>
source scripts/hpc/env.sh
grep -hE "^(run dir|commit|uncommitted changes|lerobot commit|libero-plus commit|original-tasks|wall=|job OK)" \
  slurm-rq-e0-<jobid>_*.out
passed=0; failed=""
for arm in P R; do for suite in libero_spatial libero_object libero_goal libero_10; do
  out="$RQ_OUT/e0/check_${arm}_${suite}.txt"
  python scripts/check_logs.py "$RQ_OUT/e0/e0/$arm/$suite" > "$out"; code=$?
  echo "== $arm $suite: exit $code"
  sed -n '/^checked /,$p' "$out"
  if [ "$code" -eq 0 ]; then passed=$((passed + 1)); else failed="$failed $arm/$suite"; fi
done; done
python - "$RQ_OUT/e0/e0" <<'PY'
import json, sys
from pathlib import Path
import numpy as np
# first-frame success again, from the predicate logged at every step, without the rows' own summary
for log in sorted(Path(sys.argv[1]).glob("*/*/episodes.jsonl")):
    rows = [json.loads(x) for x in open(log)]
    seen = [bool(np.load(log.parent / r["file"])["raw_success"].any()) for r in rows]
    differ = sum(a != (r["first_success_step"] is not None) for a, r in zip(seen, rows))
    print(f"{log.parent.parent.name} {log.parent.name}: {sum(seen)}/{len(rows)} from the .npz, rows that differ {differ}")
PY
# the verdict holds only for logs that passed, so it is not computed unless all 8 did
if [ "$passed" -eq 8 ]; then
  python scripts/analyze_e0.py "$RQ_OUT/e0/e0" > "$RQ_OUT/e0/analyze_e0.txt"; echo "exit $?"
  cat "$RQ_OUT/e0/analyze_e0.txt"
else
  echo "analyze_e0 NOT run: $passed of 8 check_logs passed; failed:$failed"
fi
```

RUN LENGTH: arm P 400 episodes, at most about 13 GPU-hours; arm R 1200, about 7 (PLAN's estimate, if every episode
fails). The longest job about 5 h; the 12 h limit is per job.

PASS IF, all of:
- the two redqueen paths are equal; `git status` prints nothing; the model's sha256 starts `71d9563c`;
- 8 `job OK:` lines; `git log` in part 1 and every job's `commit:` show the commit the orchestrator names; every
  job shows `uncommitted changes to tracked files: none`, `lerobot commit:` `e581c1d...` and `libero-plus commit:` `4976dc3...`;
- 8 `exit 0` from check_logs, with `checked 100 of 100` and `n_action_steps ... 1 100` for arm P, `checked 300 of
  300` and `10 300` for arm R, and the `OK:` line;
- 8 lines with `rows that differ 0`, and each count equal to that suite's first-frame count in the report;
- analyze_e0 exits 0 (so no episode crashed, in either arm) with `episodes: arm P 400, arm R 1200; none missing or
  extra` and a `VERDICT, rule 2`, `3` or `4` line. Which rule applies is the result, not part of the check: rule 4 is a valid outcome.

FAIL IF any of: a job ends without `job OK:`; `analyze_e0 NOT run` (paste the named directory's
`$RQ_OUT/e0/check_<arm>_<suite>.txt`, and anything printed just above its `== <arm> <suite>: exit` line); `NO VERDICT` (paste its
reasons); a check_logs fails; another commit, checkpoint or import path; a row that differs from its .npz or a count
that differs from the report. Invalid episodes are not a failure by themselves: paste their reasons.

A crashed episode is different: there is no verdict until its job is rerun. It shows as a failed job (the traceback
is in `eval.log` in the run directory, and its last 60 lines are in the slurm file) with a partial log, and then as
`analyze_e0 NOT run` or as `NO VERDICT`. `analyze_e0 NOT run` is the usual one: check_logs.py exits 1 on the missing
episodes, and on the crashed row itself in arm P, and in arm R when the crash step is a multiple of 10. Either way,
paste the end of the slurm file and run that array task again.

GPU types: a `WARNING:` under the report's GPU list is not a FAIL IF and changes no number or rule. Paste it.

To run a failed array task again (also one that failed for another reason), with the same commit and GPU type. Its
old directory has to be moved away, since e0.sbatch refuses an existing one; if it was never made, skip the `mv`:

```bash
export RQ_ROOT=<as before>
source scripts/hpc/env.sh
unset N TAG
git log --oneline -1      # still the commit the orchestrator names
# tasks 0-3 are arm P and 4-7 arm R, each in the order libero_spatial libero_object libero_goal libero_10
mv "$RQ_OUT/e0/e0/<P or R>/<suite>" "$RQ_OUT/e0/failed_<P or R>_<suite>_$(date +%s)"
sbatch <the same account/partition/GPU flags> --array=<i> --export=ALL,RQ_ROOT=$RQ_ROOT scripts/hpc/e0.sbatch
```

Then run part 3 again. In its `grep`, list the rerun's `slurm-rq-e0-<newjobid>_<i>.out` in place of the failed
task's file.

PASTE BACK: the flags used in part 2, and everything parts 1 and 3 print (part 3 ends with the whole report). Check
that the report holds the GPU lines: `GPU type per arm and suite (the gpu field of each row):`, one line per arm and
suite, and any `WARNING:` lines under them.

## Step 6.3 fix, after review 1 (FAIL); base still 099e7e7

Blockers: (1) rates holding invalid episodes did not say so; (2) rule 1's "ended early without stable success" had no
test that tells it from "never touched success"; (3) no test told arm R's interval from arm P's.

Micro-plan: `analyze_e0.py` `rate_lines`, `published_lines`, `mean_and_interval`, new `mean_line` and `has_invalid`,
`verdict_lines` (label only), `SUITE_MAX_STEPS` for `STEP_LIMIT`; tests only in `tests/test_t6_analysis.py`.
Invariants I3, I8; patterns P2, P15. Verdict rules, thresholds and "incomplete arm R gives no verdict": unchanged.
§7: none (no earlier number, no log field).

Worked example (new test): arm P per task 6/10 with states 0 and 1 invalid in three suites, Goal 5 tasks 10/10 and
5 at 0/10: with all, 57.5% (50 to 65); without invalid 4/8, 50% (42.5 to 57.5); Spatial 13 vs 23 under 73.

Test first: `pytest tests/test_t6_analysis.py`: 3 failed, 86 passed (missing label, missing interval line). The arm-R
and first-frame-ending tests passed on the unchanged code (test-strength blockers); the mutants below show they bite.

Fixed:
- `all episodes, invalid included` on every suite/task rate line, "ours" table row and under-the-user-report line that
  holds an invalid episode; absent otherwise. The under-list label goes beyond the two lines the review named.
- "without invalid" means have an interval by the same method (with the zero-width warning), or
  `(no interval: a task has no valid episode)`.
- `STEP_LIMIT` removed: plain `from analyze_monitor import SUITE_MAX_STEPS`, as analyze_time and analyze_lead import
  from it. The test loader adds `scripts/` to `sys.path`; the exit-status test now runs the script as a subprocess.
- IMPLEMENTATION: how reasons are summed up, and the two row checks it did not name.
- CLUSTER CHECK T6/6.4 full run, part 3: analyze_e0 runs only if all 8 check_logs exit 0, else names the failed
  directories; no `exit` or `set -e`. Run under bash with a stubbed `python`: both branches, shell stays open.

Mutants (scratch copy, 14 run, 14 caught): reviewer's `first_success_step is None` (1 fail); VERDICT interval from
arm R (2); judged mean from R (11); under list from R (6); rate lines unlabelled (2); table row unlabelled (1),
always labelled (3); under list unlabelled (1); second interval over all rows (1); no second interval (1); no guard
for a task without a valid episode (2); table without invalid (2); under list without invalid (2); shared Goal limit
280 (24).

Results: import from the worktree; full suite 747 passed (199 s, shared laptop); ruff and py_compile clean;
`tests/test_t6_analysis.py` 89 passed. No other test file edited.

## Step 6.3 fix, after review 2 (FAIL), third try approved by the user 2026-12-28; base still 099e7e7

Blockers: (1) a 90% interval printed as "95%" passed every test; (2) a crashed episode still got a verdict. User's
decision (D-13, PLAN rule 1): a crash in either arm means no verdict. Nits: line 118's `row["valid"] and` unseen by
tests; `n_boot` without a caller beside a hard-coded "10000 draws"; "without invalid" interval untested with unequal
task sizes; RESULTS date.

Micro-plan: `analyze_e0.py` new `crash_problems` and `named` (shared with `coverage_problems`), `log_problems`, the
NO VERDICT text, docstring; `stats.py` `SUITE_MEAN_DRAWS` in place of `n_boot`; tests only in
`tests/test_t6_analysis.py`. Invariants I3, I8; patterns P8, P15. §7: none beyond the RESULTS entry of this step
(no log field, no earlier number).

The crashed row (recorder.py, lerobot_hooks.py:128): `finish(crashed=type(e).__name__)` after the chunk of the step
that raised was added, so `steps` = steps completed (0 possible), `n_calls` can be one more than
`ceil(steps / n_action_steps)`, `valid` false, reason `crashed: <Name>` first. Worked example: arm P, crash after 5
steps: 6 calls; arm R, after 10 steps: 2 calls (ceil is 1). Tests write it with the real `EpisodeRecorder`.
Goal interval case: Binomial(10, 0.2) / 10, so 95% is (0.375, 0.50) and 90% is (0.375, 0.475).

Line 118's condition is not redundant and stays: D-13 keeps in the mean an episode invalid for another reason, so one
that ended early must not stop the verdict; a crashed row must be named as a crash only. Same for line 120.
Tests that used `crashed: X` as a generic invalid reason now use the recorder's other reasons.

Test first: `pytest tests/test_t6_analysis.py` with the new tests and the old code: 5 failed, 94 passed; the 5 are
the crash tests, each failing because a verdict was printed. The interval, pooling, other-reason and draw-count tests
pass on the old code (test-strength items); the mutants show they bite.

Mutants (scratch copy, 10 run, 10 caught): 90% interval (1 fail); 99% (5); no crash rule (5); crash rule on arm P
only (3); reason must equal `crashed` (5); any invalid reason is a crash (10); early-end check on invalid rows (5);
call-count check on invalid rows (3); interval averaging the tasks' own rates (1); 1000 draws (1).

## Step 6.3b: name the GPUs (base d32067f)

### Micro-plan

Files and functions:
- `scripts/analyze_e0.py`: new `gpu_of(row)` and `gpu_lines(logs)`, one call in `report` after the invalid counts.
  `gpu` is not added to `FIELDS`: a row without it must not trigger rule 1 (the step: warning only).
- `tests/test_t6_analysis.py`: `make_row` gets `gpu` (the recorder writes it); new tests.
- IMPLEMENTATION (analyze_e0 paragraph). This log: the T6/6.4 full-run block, and a dated note under the trial block.

What the field holds: `lerobot_hooks.reset` writes `_gpu_name()`, which is `torch.cuda.get_device_name()`, or the
string "cpu" when torch sees no CUDA device; the recorder copies it to the row (crashed rows too, since it is set
at reset). So "cpu" means no GPU was found and counts as not recorded, like missing, empty or a non-string.

Invariants: I6 (setting read from the row), I3 untouched (no row dropped). Patterns: P8 (a row without a GPU is
counted and named, not skipped), P12 (mixed hardware). §5: missing / empty / "cpu" / non-string value, a whole log
without one, the whole run without one, two types across jobs and within one job. §7: none (no number, no field).

Worked example: arm P libero_goal (100 rows) with 60 on A and 40 on B, all else on A: its line says
`A (60 rows), B (40 rows)`; the warning lists arm P libero_goal under A and under B. With 40 rows lacking the field
instead of on B: one type, so no types warning; `not recorded (40 rows)` and the no-GPU warning.

The report is the only place that prints these lines: under `NO VERDICT` nothing else is printed, as before.

## Step 6.3b record (2026-12-28; base d32067f)

Files: `scripts/analyze_e0.py` (`gpu_of`, `gpu_lines`, one call in `report`), `tests/test_t6_analysis.py`,
IMPLEMENTATION, this log. No RESULTS entry: no number and no log field changes.

Test first, with stubs (`gpu_of` returning the raw field, `gpu_lines` only the header): 13 failed, 100 passed, all on
assertions (the GPU block is empty). The passing new case is "GPU found", which the stub already did.

Mutants of `analyze_e0.py` (scratch copy, `tests/test_t6_analysis.py`; 14 run, 14 caught): "cpu" a type (3 fail);
empty a type (1); non-string a type (1); first row of each log only (9); unrecorded rows dropped silently (7);
unrecorded counted as the log's type (7); warns with one type (6); warns only within one job (2); unrecorded as a
second type (5); warning names the last log only (2); arm P only (10); `gpu` added to FIELDS (2); exit 1 on mixed
types (10); a second warning beside the verdict (3).

Commands: import check from `/` prints the worktree; full suite 771 passed (757 at the base), 170 s; ruff gate and
`py_compile` clean; `tests/test_t6_analysis.py` 113 passed. No shell or SLURM script changed.

Full-run block: crash wording, the orchestrator-named commit, one GPU type, the GPU lines in PASTE BACK, a rerun
command, and part 1 now fetches and checks out `rq-t6-e0` before pulling (a clone left on another branch would have
pulled that one). The other commands were read against e0.sbatch, env.sh, check_logs.py and analyze_e0.py and left
as they were. None of it has run on the cluster. UNVERIFIED: that a crash in `env.step` on the real stack makes
`lerobot-eval` exit non-zero (the block accepts either way it can show).

Checked locally: `bash -n` on the full-run block's four shell parts (placeholders filled in); the crash wording against
the real `EpisodeRecorder` and `check_logs.py` (replanning fault with n_action_steps 1 after 0 and 5 steps, and with
10 after 0 and 10 steps; none after 5 or 11).

## Merge of main into rq-t6-e0 (2026-12-28; HEAD 1c4c85f, main 0bdd97c, merge base 319ea3d)

Merged: `git merge --no-commit --no-ff main`. From main: CLAUDE.md, PROGRESS.md, DECISIONS, ENGINEERING, PLAN and
RESULTS. The only conflict was `docs/RESULTS.md`.

Resolution (by script): main's one new entry (E0, 66.0%), then this branch's two ("E0 can be judged", "the original
tasks can be run"), then the shared entries from the two T5 ones on, in their order. "The original tasks" moved
above the T5 lead-time entry, so that the branch's own line order is the one thing not preserved. Line multiset
against both parents minus the base: 0 missing, 0 extra (422 lines); 28 entries, none repeated; no markers.

Updated after the E0 cluster checks: two statements and the test count in IMPLEMENTATION, one docstring line in
`tests/test_t6_originals.py` (comment only). Trial job 57276604 at 099e7e7, full run job 57365482 at 1c4c85f.
A real crash did not happen, so what a crash does on the real stack stays unverified.

Checks: import from the worktree; full suite 771 passed; ruff gate and `py_compile` clean on the changed test file.
