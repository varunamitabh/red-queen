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
