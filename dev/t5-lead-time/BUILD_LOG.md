# T5 build log

## 5.2 A script maps object names to state columns (base 30903a6)

### Micro-plan

Files: new `scripts/hpc/map_objects.py` (`goal_objects`, `check_steps`, `load_episode`, `build_env`, `map_scene`,
`replay`, `main`); new `tests/test_t5_map.py`; `docs/IMPLEMENTATION.md` (cluster scripts table, run flow, tests).
No existing code changes. Row reading is reused from `scripts/analyze_monitor.py::valid_rows` (duplicate scenario
and missing .npz stop there).

Invariants / patterns at risk: I5/P7 (0-based index, task looked up by index, name checked), I7 (map is a new file,
log read only, written only after every check), I3 (invalid rows left out, counted with reasons), P8 (no skip
without a count, no broad except), P13 (every LIBERO behaviour the fake encodes is sourced or UNVERIFIED), I1 (only
scenarios in the given log; no split or manifest is loaded). P10 not touched: no score reads the map.

Edge cases (§5): no valid row; one-step episode; state rows != raw_success rows; extra object shifting columns;
two goal objects; fixture-only goal; unresolved goal argument; goal object without a free joint; start height at the
5 cm boundary; a later fall (must not stop, must not be printed); goal agreement exactly 99% and below; output
exists; failure part way (no map left).

§7 impact: none (no hook, log-format or metric change).

Worked example: log task_index 438 (task id 439) -> suite.get_task(438). State = [time] + qpos + qvel. Robot 9
hinges at qpos 0..8, moka_pot_1 free at qpos 9..15 -> column 10, moka_pot_2 qpos 16..22 -> column 17, knob qpos 23:
nq 24, nv 22, width 47. An extra bowl_1 before the pots: moka_pot_1 column 17, moka_pot_2 column 24, width 60.
Checked steps for T=101 without flips: 0 11 22 33 44 56 67 78 89 100; raw true from step 50 adds 49 and 50.

### Done (5.2)

Files: `scripts/hpc/map_objects.py` (new), `tests/test_t5_map.py` (new), `docs/IMPLEMENTATION.md`. No RESULTS entry:
no existing number or log field changes (PLAN: result impact none).

- Failing first: with a skeleton script (empty returns), `pytest tests/test_t5_map.py` gave `21 failed` (no map
  written, no stop raised, empty lists).
- `pytest -q`: 494 passed in 50 s; `tests/test_t5_map.py` 21 passed. Import check printed the worktree's redqueen.
- py_compile OK; ruff gate: one B023 in the new test, fixed, then clean.
- The fakes of `tests/test_core.py` stand in for LeRobot's `LiberoEnv`; this script builds LIBERO's `ControlEnv`
  directly, so the test file has its own fake, with sources and UNVERIFIED items in its docstring.

Mutants (scratch copy), all caught: column without the +1 for time; 1-based task lookup; no width check; flips not
checked; only the step after a flip; 99% boundary `<=`; no agreement gate; table height hard-coded 0.9; start height
from the last state; start margin 10 cm; position tolerance 1 mm; bddl file from the task name; no task-name check;
only the first goal argument; fixtures mapped as objects; rows written as they go; map written before the agreement
gate; existing output overwritten; no state/raw_success length check; goal not re-evaluated; only state 0 loaded.

Decisions a later step needs:
- Map rows are keyed by `suite` and the log's 0-based `task_index`; only valid episodes are mapped (invalid ones are
  counted and printed, as in E1). 5.4 should join on `(suite, task_index)`.
- The map holds movable goal objects only; a goal of fixtures only gives `objects: []` and is counted.
- The start check catches a table height that is too high, not one that is too low. If `workspace_offset` were below a
  real table surface (living room 0.41 is unconfirmed), it would pass and D-12's line would sit lower than meant.
  Nothing printed can show this, by design (no heights).
- Fixtures are not in the state (inferred from LIBERO's reset, from memory, not read), so a replayed goal on a
  stove, cabinet, microwave or caddy region uses this build's fixture placement. This could lower goal agreement.

### 5.2 FAIL retry 1 (reviewer blockers)

Files: `tests/test_t5_map.py`, `docs/IMPLEMENTATION.md`, one comment in `scripts/hpc/map_objects.py` (the seed line,
now labelled UNVERIFIED). Nothing the script does or prints changed, so the CLUSTER CHECK below is unchanged.

- Blockers: a/b asserted as 0/1 and 0/2, plus one test for a disagreement logged false; fake's labels split into
  read and UNVERIFIED (docstring and IMPLEMENTATION); unused `tmp_path` and `tasks` removed; nan z at step 0 and nan x
  at step 2 tested. Nits: failed write leaves no map; seed 0 before each build; `__new__` detour and `scene_file` gone.
- The new tests were written after the code, so each was shown failing against a mutant (scratch copy, all caught):
  `true_agreed += raw[steps].sum()` (0/1 and 0/2 tests); `... - len(wrong)` (logged-false test); `start < ...`
  (nan z: got "position mismatch" instead); `error > POSITION_TOL_M` (nan x: did not raise); direct write of the map
  (failed write: file left); no seed, and seed 1 (seed test).
- The seed is kept: map rows do not depend on it, but fixtures are not in the state, so the goal agreement count can
  (if placement uses numpy's global generator, from memory).
- A real log with a non-finite state has `valid: false` from the recorder's gate, so the script leaves that episode
  out and counts it. The two nan guards only matter for a `.npz` damaged after its row was written; the tests do that.
- `pytest -q`: 499 passed; `tests/test_t5_map.py` 26 passed. Import check printed the worktree's redqueen. py_compile
  and ruff gate clean.

### 5.2 FAIL retry 2 (reviewer blocker: an unlabelled fake behaviour)

Labels and instructions only. `map_objects.py` got two comments; no behaviour change.

- Blocker: that the logged `task_name` equals `get_task(i).name` is now UNVERIFIED in the test header, the
  IMPLEMENTATION Tests item and the CLUSTER CHECK.
- Went through every behaviour the fakes rely on. Also newly labelled: the import places of `get_libero_path` and
  `ControlEnv`; the table being among the fixtures and `obj_body_id` using the instance names; the region-name prefix;
  body position = free joint's first three values; numpy joint addresses; fixtures outside the state; same joint order
  as the logging environment; `check_success()` from the loaded state alone. Newly sourced: how `state` and
  `raw_success` are read (own hooks) and the `libero.libero.benchmark` import.
- Finding for 5.3 and later: the position check is consistent within one build, so it cannot see that the logging
  environment ordered its joints differently. Only the goal agreement can, through states logged true.
- Nits: CLUSTER CHECK part 2 pastes back the invalid line and the distinct `objects:` lines (command run here on the
  script's output against the fakes); `low` removed from the 5 cm test.
- For PROGRESS "Unverified assumptions" (orchestrator): the `map_objects.py` row should name the items above.

### CLUSTER CHECK T5/5.3

```
CLUSTER CHECK T5/5.3
PURPOSE: map_objects.py runs against the real LIBERO-plus without a GPU: a no-render ControlEnv builds, the columns it
  maps hold the goal objects' positions, and the goal re-evaluated from a logged state agrees with raw_success.
  It closes what the test fakes only assume (all UNVERIFIED):
  - the calls get_benchmark_dict()[suite]() and get_task(i), the import places of get_libero_path and ControlEnv, and
    close();
  - get_task(i).name is exactly the string the log holds as task_name (otherwise the script stops, "in this install");
  - parsed_problem's objects and fixtures are {category: [instance names]}, the table among the fixtures, objects_dict
    and obj_body_id use those names, and a region's name starts with its owner's name and "_";
  - a free joint's first three values are its object's body_xpos; joint addresses are numpy integers;
  - this build orders the joints as the logging environment did, and check_success() judges a loaded state alone
    (only the goal agreement can show these two wrong, the position check cannot);
  - placement draws from numpy's global generator, and 0.41 is the living-room table's top (checked only for being too
    high).
  Not checked by it: that fixtures are outside the state (nothing the script maps depends on it).
  Open question it also answers: which MUJOCO_GL works on a node with no GPU (osmesa is tried first; UNVERIFIED).
BEFORE: the cluster clone must be at the T5/5.2 commit of rq-t5-lead-time (not pushed yet). Run from the repo root,
  with RQ_ROOT already exported. Add your account and CPU partition.
PART 1 (e1_prove, 16 scenarios), one line each:
  srun --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
  export RQ_OFFLINE=1; source scripts/hpc/env.sh
  MUJOCO_GL=osmesa python scripts/hpc/map_objects.py "$RQ_OUT/rollouts/e1_prove" --out "$RQ_OUT/maps/e1_prove_objects.jsonl" 2>&1 | tee map_e1_prove.log; echo "exit=${PIPESTATUS[0]}"
  wc -l "$RQ_OUT/maps/e1_prove_objects.jsonl"
  Only if it fails while importing or building for an OpenGL/OSMesa/EGL reason, try in turn and report which worked:
  MUJOCO_GL=disabled (same command), then MUJOCO_GL=egl (same command).
PART 2 (e1_full, 663 scenarios), only after part 1 passes; use the MUJOCO_GL that worked. Set --time to at least twice
  663 x part 1's "s per scenario":
  sbatch --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=12:00:00 --job-name=rq-map --output=map-e1_full-%j.out --wrap='bash -c "export RQ_OFFLINE=1; source scripts/hpc/env.sh && MUJOCO_GL=osmesa python scripts/hpc/map_objects.py \$RQ_OUT/rollouts/e1_full --out \$RQ_OUT/maps/e1_full_objects.jsonl"'
  sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
  wc -l "$RQ_OUT/maps/e1_full_objects.jsonl"
RUN LENGTH: 16 then 663 environment builds, no policy, no GPU. Time per scenario is unknown; part 1 measures it.
PASS IF (both parts):
  - exit=0 (part 2: COMPLETED 0:0); "invalid episodes, excluded: 0"
  - last line "mapped 16 of 16 scenarios; ..." (part 2: "663 of 663"), and wc -l gives 16 (663)
  - "replayed N positions, all within 0.1 mm of the mapped columns", N > 0
  - "goal agrees with raw_success on k/n checked states (of those logged true: a/b)" with k/n >= 0.99; in part 2
    b > 0 and a > 0 (in part 1, b = 0 only means the goal check saw no success)
  - "scenarios whose goal names no movable object: 0"
  - "table tops read, m:" holds only 0.410, 0.867, 0.900
  - "objects:" names what the task moves or puts things into (moka pots, mugs, plates, basket, book, ...), and
    "fixtures in goal:" holds no such movable thing (stove, cabinet, microwave, table are expected; the caddy may be
    on either side)
FAIL IF:
  - any of: "position mismatch", "columns and this model's has", "has no free joint", "starts more than 5 cm below",
    "is no object or fixture", "in this install", "exists:", "appears twice", "FAIL: the goal agrees"
  - a traceback (an ImportError, AttributeError or KeyError means one of the unverified names is wrong; a camera or
    render error means the no-render build does not work)
  - an "in this install" stop may only mean that LeRobot logs another string than the task's name: paste both names
  - a "[i/n]" line with no "objects:" line after many minutes (ControlEnv.reset may retry for ever; from memory)
  - a map file present after a failed run
  A goal-agreement failure with every disagreement on stove, cabinet, microwave or caddy goals would point at fixture
  placement at reset, not at the columns: paste the lines, do not rerun.
PASTE BACK: part 1: all of map_e1_prove.log, the exit line, wc output, and the MUJOCO_GL used.
  Part 2: the sacct line, wc output, the last 10 lines of map-e1_full-<jobid>.out (on failure, the last 30), and the
  output of these three, run in the repo root (the third lists each distinct set of goal objects and fixtures once,
  with the number of scenarios that have it; column numbers are cut off; the counts add to 663):
    grep '^invalid episodes' map-e1_full-<jobid>.out
    grep 'goal disagrees' map-e1_full-<jobid>.out
    grep '^  objects: ' map-e1_full-<jobid>.out | sed -E 's/ \(column [0-9]+\)//g; s/; state width .*//' | sort | uniq -c
```
