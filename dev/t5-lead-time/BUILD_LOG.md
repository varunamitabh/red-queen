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
NOTE (5.6): this check is done (5.3 passed as job 57228895). As first written, its commands set MUJOCO_GL=osmesa,
  which fails on import on this cluster (job 57207694: PyOpenGL finds no OSMesa library). The command in PART 1 now
  chooses the setting by an import probe, egl then disabled, and has not run on the cluster in this form. Job
  57228895 worked with one of those two; which one was not reported.
BEFORE: the cluster clone must be at the T5/5.2 commit of rq-t5-lead-time (not pushed yet). Run from the repo root,
  with RQ_ROOT already exported. Add your account and CPU partition.
PART 1 (e1_prove, 16 scenarios): start a CPU shell, then paste the block (its lines start at the left margin).
  srun --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=02:00:00 --pty bash
export RQ_OFFLINE=1; source scripts/hpc/env.sh
bash <<'EOF'
set -o pipefail
{
GL=
for g in egl disabled; do
  if MUJOCO_GL=$g python -c "from libero.libero.envs.env_wrapper import ControlEnv"; then GL=$g; break; fi
  echo "MUJOCO_GL=$g: the simulator import failed (error above)"
done
if [ -z "$GL" ]; then echo "neither egl nor disabled can import the simulator: map script not run"; exit 1; fi
echo "MUJOCO_GL used: $GL"
MUJOCO_GL=$GL python scripts/hpc/map_objects.py "$RQ_OUT/rollouts/e1_prove" --out "$RQ_OUT/maps/e1_prove_objects.jsonl"
} 2>&1 | tee map_e1_prove.log
status=$?
echo "exit=$status"
wc -l "$RQ_OUT/maps/e1_prove_objects.jsonl"
exit "$status"
EOF
PART 2 (e1_full, 663 scenarios): the command is the one in CLUSTER CHECK T5/5.2b below. After its job:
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
  - "neither egl nor disabled can import the simulator"
  - a traceback after the "MUJOCO_GL used:" line (an ImportError, AttributeError or KeyError means one of the
    unverified names is wrong; a camera or render error means the no-render build does not work). A traceback
    before that line is from a setting the probe rejected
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

## 5.2b The map script lists objects that start off their table (base 89777ff)

### Micro-plan

Files: `scripts/hpc/map_objects.py` (`map_scene` loses the start stop; new `mark_off_at_start`, `print_off_counts`;
`main`; docstring), `tests/test_t5_map.py`, `docs/IMPLEMENTATION.md`, this log. Only caller of the script's functions
outside `main` is the test file (grep). No flag, env var, `.npz` array or `episodes.jsonl` field changes. The map gains
one field per object, `off_at_start`; nothing reads the map yet (5.4).

Invariants / patterns at risk: I5/P7 (counts use the row's own 0-based index and name), I7 (unchanged), P8 (a flagged
object is printed and counted; a non-finite height stops), P2 (count line also at 0), P13 (fake task names now follow
the real `SCENE..._level_sample` pattern, which `base_task` needs). No D-12 rule for lead time is decided or implied.
The script stays blind to drops: it reads only logged steps 0..9 of the goal objects' z.

Edge cases (§5): one-step and short episode; low at step 0 only, first at 9, first at 10; exactly 5 cm and just past;
one of two objects; object low early and back up; goal with no movable object (counted, never flagged); nan, +inf, -inf
in the window; no flag at all; flags in two base tasks and at two table heights; a task name `base_task` cannot read
(stops before anything is built); a leftover `.partial`.

§7 impact: none (no hook, log format or metric change).

Worked example: table top 0.900 -> line 0.850. moka_pot_2 is column 17, so its z is column 19; steps 0..9 are read.
task_index 1958: z 0.398 at step 0 -> off, first low step 0. z first 0.84 at step 9 -> off; first at step 10 -> not.

### Done (5.2b)

Files: `scripts/hpc/map_objects.py`, `tests/test_t5_map.py`, `docs/IMPLEMENTATION.md`, this log. No RESULTS entry:
no number, hook or log field changes (PLAN: result impact none). The map gains `off_at_start` per object.

- Failing first: the new and changed tests against the 89777ff script gave `21 failed, 21 passed`; key lines
  `KeyError: 'off_at_start'`, `SystemExit: ... moka_pot_2 starts more than 5 cm below`, `Failed: DID NOT RAISE`
  (non-finite at an unreplayed step, unreadable task name).
- `pytest -q`: 515 passed in 53 s; `tests/test_t5_map.py` 42 passed. Import check printed the worktree's redqueen.
  py_compile and the ruff gate clean.
- Mutants (scratch copy), 26 of 26 caught: above the line; line above the table; `<=`; margin 0.10 and 0.0; window 9,
  11 and 1; "all" instead of "any"; last low step reported; flag always false; flag not written; whole episode read;
  x instead of z; no finite check; only nan checked; table 0.9 hard-coded; heights at float16; objects counted instead
  of scenarios; counts not printed; counts only when something is flagged; zero groups dropped; stop on a flag;
  flagged scenario left out of the map; flag line not printed; flagged scenario not replayed.
- The fake's task names are now `KITCHEN_SCENE3_..._level1_sample<i>`: `base_task` cannot read `task_<i>`.

Decisions a later step needs:
- A scenario is flagged if any of its goal objects has `off_at_start`. What D-12 does with it is not decided.
- A non-finite height in steps 0 to 9 stops the run (it is not counted as low or as not low).
- A scenario whose goal names no movable object is counted in "out of all" and listed under table top
  "none (goal names no movable object)".
- The `e1_prove` map of 2026-12-27 has no `off_at_start`. The trial is not repeated: building, columns, replay and goal
  check are unchanged, and nothing reads that map. To remake it, give a new `--out` (the old path stops with "exists:").
- A leftover `<out>.partial` cannot block or confuse a rerun: only `--out` itself is checked, and `.partial` is
  rewritten whole and renamed onto it (tried in a scratch test with junk in `.partial`). The failed job 57198964
  stopped inside the loop, before anything is written, so it left neither file.

### CLUSTER CHECK T5/5.2b

```
CLUSTER CHECK T5/5.2b (replaces part 2 of CLUSTER CHECK T5/5.3)
PURPOSE: map_objects.py with the off-at-start flag maps all 663 scenarios of e1_full on the real LIBERO-plus, and
  counts the scenarios with a goal object off its table in logged steps 0 to 9. It also closes what 5.3 was for: every
  replayed position within 0.1 mm and the goal agreeing with raw_success on at least 99% of checked states.
BEFORE: the cluster clone must be at the T5/5.2b commit of rq-t5-lead-time (not committed or pushed when this was
  written). Run from the repo root, with RQ_ROOT already exported. Add your account and CPU partition.
NOTE (5.6): this check passed as job 57228895, so its map exists and map_objects.py refuses to write it again;
  a new run needs another --out. As first written, the command set MUJOCO_GL=osmesa, which fails on import on
  this cluster (job 57207694, stopped after 20 s). The command below chooses the setting by an import probe, egl
  then disabled, and has not run on the cluster in this form. Job 57228895 worked with one of those two; which one
  was not reported.
COMMAND (paste the whole block; its lines start at the left margin):
sbatch --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=02:00:00 --job-name=rq-map --output=map-e1_full-%j.out <<'EOF'
#!/bin/bash
export RQ_OFFLINE=1; source scripts/hpc/env.sh || exit 1
GL=
for g in egl disabled; do
  if MUJOCO_GL=$g python -c "from libero.libero.envs.env_wrapper import ControlEnv"; then GL=$g; break; fi
  echo "MUJOCO_GL=$g: the simulator import failed (error above)"
done
if [ -z "$GL" ]; then echo "neither egl nor disabled can import the simulator: map script not run"; exit 1; fi
echo "MUJOCO_GL used: $GL"
MUJOCO_GL=$GL python scripts/hpc/map_objects.py "$RQ_OUT/rollouts/e1_full" --out "$RQ_OUT/maps/e1_full_objects.jsonl"
EOF
  $RQ_OUT/maps/e1_full_objects.jsonl should not exist (the failed run wrote no map). A .partial beside it is harmless.
  The trial on e1_prove need not be repeated; its map has no off_at_start.
RUN LENGTH: 663 environment builds, no policy, no GPU. About 12 to 25 minutes (410 scenarios took 7 min; the trial
  measured 2.3 s each).
PASS IF:
  - sacct: COMPLETED 0:0; "invalid episodes, excluded: 0"
  - one line "MUJOCO_GL used: egl" or "MUJOCO_GL used: disabled"
  - last line "mapped 663 of 663 scenarios; ...", and wc -l of the map gives 663
  - "replayed N positions, all within 0.1 mm of the mapped columns", N > 0
  - "goal agrees with raw_success on k/n checked states (of those logged true: a/b)" with k/n >= 0.99, b > 0, a > 0
  - "scenarios whose goal names no movable object: 0"; "table tops read, m:" holds only 0.410, 0.867, 0.900
  - "objects:" names what the task moves or puts things into (moka pots, mugs, plates, basket, book, ...), and
    "fixtures in goal:" holds no such movable thing (stove, cabinet, microwave, table are expected; the caddy may be
    on either side)
  - "scenarios with a goal object off at the start (...): X of 663" with X >= 1; the "by base task" lines add to X of
    663, and so do the "by table top" lines
  - a flagged line for libero_10 task_index 1958: "moka_pot_1 first low at logged step 0", height within 0.001 of
    0.398 m, table top 0.900 m (your own read of that episode)
  - no flagged line with a task_index below 1958 says "logged step 0" (the old script stopped on those and passed all
    409 scenarios before 1958)
  - the flagged lines and the "off_at_start": true entries in the map are the same number
FAIL IF:
  - "starts more than 5 cm below": the clone still has the old script
  - any of: "position mismatch", "columns and this model's has", "has no free joint", "non-finite height",
    "is no object or fixture", "in this install", "cannot get a base", "exists:", "appears twice",
    "FAIL: the goal agrees", "neither egl nor disabled can import the simulator", or a traceback after the
    "MUJOCO_GL used:" line (one before it is from a setting the probe rejected); or a map file present after a
    failed run
  - more than half of the scenarios of one table top are flagged: that points at the table height or the body origin,
    not at broken scenes. Bring it back before using the flags.
  - any PASS IF line is missing or differs
PASTE BACK: the output of all the commands below (all the flagged lines, however many). Run them in the repo root, in a
  shell with RQ_ROOT exported; env.sh sets RQ_OUT. F is the job's output file. On a failed job use tail -n 30.
    export RQ_OFFLINE=1; source scripts/hpc/env.sh
    F=map-e1_full-<jobid>.out
    grep '^MUJOCO_GL' $F
    sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
    wc -l "$RQ_OUT/maps/e1_full_objects.jsonl"
    tail -n 10 $F
    grep -E '^(replayed |goal agrees|scenarios whose goal|table tops read)' $F
    grep '^invalid episodes' $F
    grep '^  off at start: ' $F
    grep -c '^  off at start: ' $F
    grep -o '"off_at_start": true' "$RQ_OUT/maps/e1_full_objects.jsonl" | wc -l
    grep '^  off at start: ' $F | awk '$6 < 1958' | grep 'logged step 0,'        # must print nothing
    grep -A20 '^scenarios with a goal object off at the start' $F
    grep 'goal disagrees' $F
    diff <(grep 'goal disagrees' map-e1_full-57198964.out) <(grep 'goal disagrees' $F | head -n 15)
    grep '^  objects: ' $F | sed -E 's/ \(column [0-9]+\)//g; s/; state width .*//' | sort | uniq -c
  The diff compares the 15 disagreements of the failed job with the same scenarios now. It should print nothing; a
  difference would mean the replay does not repeat from run to run, so report it (not a fault of the flag).
```

### 5.2b review blockers fixed (base 89777ff)

`scripts/hpc/map_objects.py` was not touched in this pass: what it does and prints is unchanged.

1. PASTE BACK now greps the four summary lines that sit above the last 10.
2. PASTE BACK now begins with `export RQ_OFFLINE=1; source scripts/hpc/env.sh` (it sets `RQ_OUT`), and `sacct`,
   `wc -l` and `tail` are written out as commands.
3. New `test_a_flagged_scenario_still_goes_through_the_replay_and_goal_checks`: flagged, 10 steps, raw_success wrong
   at step 4, stops with 9/10. Written after the code, so shown against mutants (scratch copies): `if off: steps,
   wrong = [], []`, `wrong = [] if off else wrong` and `steps = [0] if off else check_steps(raw)` each give
   `1 failed, 42 passed` (the new test only); the copied real code gives 43 passed.
4. IMPLEMENTATION: 253 -> 254 of the 663 never mapped (663 - 409). It was the only occurrence in the diff.
   WRONG, the 254 as well: it is what job 57198964 left unmapped, not what was never mapped (see the next section).
- Nits: PASS IF on the "objects:" and "fixtures in goal:" names restored; the test header now separates observed
  (2026-12-27) from still open, and its open list matches IMPLEMENTATION's, numpy integer addresses included.
- All 15 paste-back commands run as written (only `<jobid>` replaced) on output from the real script against the fake
  LIBERO, 24 scenarios, in a scratch directory; `sacct` was a stub, so its format string is untested. The awk filter
  and the diff, which print nothing when all is well, were each seen to print on a doctored file.
- `pytest -q`: 516 passed in 76 s (53 s at the first build; `tests/test_t5_map.py` alone takes 0.6 s). Ruff gate,
  py_compile and `git diff --check` clean.

### 5.2b third pass: last small fixes (base 89777ff, user's yes)

1. The count of scenarios never mapped is 246, not 254 and not 253. Job 57198964 mapped 409 and left 254 unmapped;
   the `e1_prove` trial had mapped 8 of those 254. The first build's 253 was wrong, and the first fix's 254 was itself
   wrong: it repeated the job's unmapped number as "never mapped". Corrected in IMPLEMENTATION.
2. `map_objects.py`: the two comments that still said UNVERIFIED (region-name rule, `task_name` match) now say what
   the runs of 2026-12-27 showed (16 trial scenarios, 409 of the 663). Comments only: the script's AST is identical to
   the one before this pass. The placement-generator UNVERIFIED stays.
3. Two new tests for mutants the review found surviving (the 26 of 26 above did not include them):
   `test_the_scenario_is_flagged_when_only_the_first_goal_object_is_off` and
   `test_a_flagged_scenario_is_in_the_count_of_states_logged_true`. Written after the code, so shown against mutants
   (scratch copy; unmutated copy 45 passed):
   - (a) the scenario's flag taken from the last goal object only: `1 failed, 44 passed` (the first new test);
   - (b) flagged scenarios left out of the logged-true a/b count: `1 failed, 44 passed` (the second new test).
- `pytest -q`: 518 passed in 92 s (over §3.2's minute; `tests/test_t5_map.py` alone takes 0.8 s). Ruff gate,
  py_compile and `git diff --check` clean. CLUSTER CHECK T5/5.2b: commands and criteria unchanged.

## 5.4 The analysis reports lead time and recovery time (base 8e2b6fa)

### Micro-plan

Governing text read from the main checkout: PLAN T5 (rules, 5.4, 5.5), D-10, D-11, D-12 (amended), PROGRESS T5.

Files: `redqueen/oracle.py` (`below_line`, `irrecoverable_step`, `back_above`, `lifts`, `recoveries`); new
`scripts/analyze_lead.py`; new `tests/test_t5_lead.py`; IMPLEMENTATION, README, RESULTS, this log. No existing
function changes. Reused from `analyze_monitor.py`: `load_run`, `valid_rows`, `held_out_results`,
`tasks_and_families`, `ALPHA`, `count_cell`, `invalid_line`; `conformal.lead_time`.

Invariants / patterns at risk: I5/P7 (join by (suite, 0-based index), task name checked), I3 (invalid and left-out
episodes counted and named; map rows without an episode counted), I4/P10 (state goes to the oracle only; alarms come
from `load_run`, which reads chunks, features and actions), P2 (no irrecoverable failure; no success), P5 (time
running out never fires the rule; timestep baseline in every table), P8 (nan height would read as "not low"), P14
(alarms held out, unchanged), P15 (30 and 10 limits; Wilson), I7 (both inputs only read; output is stdout).

Edge cases (§5): no valid episode; map row missing, duplicate, extra, shuffled; state width, state rows, non-finite
height; missing `off_at_start`; no movable goal object; fall at step 0; exactly 10 cm; two objects; alarm at the same
step; no alarm (nan); threshold not fitted (inf); 29 and 30 failures; 9 and 10 warned; lift of 9 and 10 steps, exactly
3 cm, still going at the end; no success; an off-at-start success that would break the validity rule.

§7 impact: none on existing numbers. New quantities (lead time, recovery time).

Worked example: 18 successes of 100 steps, disagreement 4 throughout; thresholds 4 and 100/520. A failure with a
level-5 call at step 40 and its moka pot at z 0.1 from step 150 (table top 0.9, line 0.8): disagreement alarms at 40,
lead 150 - 40 = 110; timestep (t+1)/520 > 100/520 first at t = 100, lead 50. Alarm at 150 gives lead 0: too late.
Recovery: lifts at steps 10..19 and 30..44: one recovery, steps 20..29, length 10. Scenario 1958 is the log's 0-based
task_index (task id 1959).

### Done (5.4)

Files: `redqueen/oracle.py`, `scripts/analyze_lead.py` (new), `tests/test_t5_lead.py` (new),
`scripts/analyze_monitor.py` (its closing line only: it said the rule does not exist), `docs/IMPLEMENTATION.md`,
`docs/RESULTS.md`, `README.md`, this log.

- Failing first: against stubs (functions returning None or [], a script that does nothing) the new tests failed on
  behaviour (`assert None == 2`, `assert [] == [(5, 14)]`, "no line starts with 'Lead time, unseen task'"). Only the
  import test passed on the stub. Test slips fixed afterwards: one wrong expected step (table top 0.96), a scenario
  pool too small for two fixtures, a family median (72 -> 73), and an assumed order of the left-out lines.
- Written after the code: the invalid-episode test, the two stops for a log without a held-out alarm, and the step-0
  fall test (strengthened after a mutant survived it).
- `pytest -q`: 567 passed (518 before, 49 new; the new tests alone take 3 s). Import check printed the
  worktree's redqueen. py_compile and the
  ruff gate clean on the four changed Python files.
- The fakes are not LIBERO's: the logs come from the real `EpisodeRecorder`, the map rows are hand-built in
  map_objects.py's format. A scratch test also fed map_objects.py's own output (against the fake of
  `tests/test_t5_map.py`) to analyze_lead.py, which accepted it.
- Mutants (scratch copies, `tests/test_t5_lead.py`), 53 applied, all caught after the step-0 test was strengthened:
  line sign (above; table top + 10 cm), `<=`, 5 / 3 / 0 cm, table 0.9 hard-coded, all objects, first object only, last
  step; return never seen or only strictly above; lift `>`, absolute height, 2 and 5 cm, 9, 11 and >10 steps, open
  lift dropped, gap with its ends; lead +1, -1, sign, 0 as warned; exclusion dropped; exclusion leaking into the fit;
  join by position; flag needs all objects; limits 29, 31, 9, 11; not judged as never; shares over judged only; false
  alarms with the left-out ones; success or return not breaking the rule; table printed although broken; left-out
  episodes checked for validity; seen row first; z read from y; overlapping recoveries summed; time to success without
  its step; step 0 as never; alpha 0.05; each stop removed; unused map rows not counted.

Choices made where PLAN 5.4 and 5.5 did not fix the detail (for the orchestrator and the reviewer):
1. Shares of warned / late / never / not judged are over all failures with an irrecoverable step, so they add to it.
2. "Comes back above": per goal object, any step after it went below that is not more than 10 cm below (the line
   itself counts as back). Checked on successes and failures alike; a success with the rule fired at any step breaks it.
3. Left-out scenarios are not checked for the validity rule.
4. When the rule is broken, nothing that rests on it is printed (counts, shares, leads, false alarms, family and task
   breakdown); recovery is still printed. Under 30 failures, the count and the breakdown are printed, no shares.
5. The median and the range of the lead both need 10 warned.
6. Recovery length = steps strictly between the two lifts. Share of time to success = pooled over successes (recovery
   steps / steps 0 to stable_step), a step inside two objects' recoveries counted once; no interval on it (steps are
   not independent trials). Recoveries per episode as mean and range.
7. Height at step 0 = the first logged state (the state at reset is not saved).
8. Map rows with no valid episode in the log: counted, named, not analysed; no stop (I3, as invalid rows).
9. Also stops on: another task name in the map than in the log, a log not all libero_10, a non-finite table_top, an
   off_at_start that is not true or false. A goal with no movable object is counted and can never meet the rule.
10. The alarms are fixed at analyze_monitor.py's alpha 0.1; no flag.

Not checked here: anything about `e1_full` itself (the real map, its heights, how long the run takes).

### CLUSTER CHECK T5/5.5

```
CLUSTER CHECK T5/5.5
PURPOSE: lead time and recovery time of e1_full, from its real log and map, judged by the rules of PLAN 5.5. Tier L
  ran the script only on hand-made logs.
  CPU only: no simulator, no GPU, no MUJOCO_GL. analyze_lead.py imports no libero, lerobot, mujoco, robosuite or
  torch (a test checks this); env.sh is sourced for RQ_OUT and the Python environment.
BEFORE: the cluster clone must be at the T5/5.4 commit of rq-t5-lead-time (not committed or pushed when this was
  written). Run in bash from the repo root, with RQ_ROOT exported, on a CPU node (add your account and partition:
  srun --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=01:00:00 --pty bash).
COMMAND (one block; everything goes to one report file):
    export RQ_OFFLINE=1; source scripts/hpc/env.sh
    {
      echo "== commit"; git log --oneline -1; git status --short
      echo "== map"; wc -l "$RQ_OUT/maps/e1_full_objects.jsonl"
      echo "== analyze_lead"
      python scripts/analyze_lead.py "$RQ_OUT/rollouts/e1_full" --map "$RQ_OUT/maps/e1_full_objects.jsonl"
      echo "analyze_lead exit=$?"
      echo "== analyze_monitor, pooled alarms"
      python scripts/analyze_monitor.py "$RQ_OUT/rollouts/e1_full" | sed -n '/^Pooled$/,/^By base task$/p'
      echo "analyze_monitor exit=${PIPESTATUS[0]}"
    } > "$RQ_OUT/lead_e1_full.txt" 2>&1
    cat "$RQ_OUT/lead_e1_full.txt"
RUN LENGTH: reads 663 .npz files (several times) and no more; no episodes are run. Wall time not measured.
PASS IF (the script and its inputs are right; which of 5.5's three cases applies is the result, not a pass mark):
  - the commit line (first line under "== commit") shows the head of origin/rq-t5-lead-time, message
    "T5/5.4: ...", and git status --short, printed under it, has no line under scripts/ or redqueen/
  - "analyze_lead exit=0" and "analyze_monitor exit=0"; wc -l of the map is 663
  - "663 valid episodes: 538 failed, 125 succeeded" and "invalid episodes, excluded: 0"
  - "map rows with no valid episode in this log, not analysed: 0"
  - "left out, a goal object off at the start (D-12): 1 of 663 valid episodes (1 failed, 0 succeeded)", followed by
    "left out: libero_10 task_index 1958 (failed) ...: moka_pot_1"
  - "analysed below: 662 episodes: 537 failed, 125 succeeded"
  - "goal names no movable object (they can never meet the rule or be lifted): 0"
  - a line "Validity of the rule (PLAN 5.5), ...: N", and then exactly one of:
      a) N > 0: N episodes' lines and "NO LEAD TIME IS REPORTED: the rule is wrong (PLAN 5.5)...". The check answered:
         bring those episodes to the user.
      b) N = 0 and "TOO FEW TO JUDGE (PLAN 5.5): fewer than 30 failures have an irrecoverable step (k)..."
      c) N = 0 and the tables "Lead time, unseen task" then "Lead time, seen task"
  - in b) and c): "Failures with an irrecoverable step: k/537" and "never shown irrecoverable, no lead time:
    (537-k)/537"; the family lines add to k of 537, and so do the base task lines
  - in c), for every score and both rows: warned before + warned too late + never warned + not judged = k; "not judged
    (no threshold): 0/k"; "successes not judged: 0"
  - in c), the false alarms are E1's (the only left-out episode is a failure). Unseen task, as in RESULTS 2026-12-26:
    disagreement 12/125, inconsistency 14/125, feature_drift 14/125, timestep 13/125. In both rows they equal the
    "false alarms" counts in the analyze_monitor part of the report
  - in c), against E1's catches in the unseen-task row (disagreement 163, inconsistency 115, feature_drift 45,
    timestep 538 of 538): for each score, warned before + warned too late is at most that number, and never warned
    at most 538 minus it (so 0 for timestep)
  - in c), unseen task, timestep, if it has a median: the largest lead is at most 133 (its first alarm is at step 386
    or later, RESULTS 2026-12-26, and the last step is 519)
  - "Recovery time, description only" with "successes, n=125" and "failures, n=537"
FAIL IF:
  - a traceback, either exit not 0, or a stop: "not in the map", "appears twice", "off_at_start", "columns and the
    map's row", "states for", "non-finite", "another task name", "LIBERO-10 only", "no .npz file"
  - any PASS IF line is missing or differs; in particular another commit or a changed file under scripts/ or
    redqueen/ means other code ran, false alarms or counts that differ from E1's mean the alarms are not E1's,
    and a warned or caught count above E1's means the join or the alarm is wrong
PASTE BACK: the whole of $RQ_OUT/lead_e1_full.txt.
```
The block was run as written (with a fake RQ_ROOT, the worktree on PYTHONPATH and the laptop's python) on a
hand-made log and map: it ran to "analyze_lead exit=0" and "analyze_monitor exit=0".

### 5.4 review findings closed (same base, uncommitted)

No computed or printed value changed. `scripts/analyze_lead.py`: `split()` renamed `outcome_counts()`, nothing else.
`redqueen/oracle.py`: the docstring now names the functions that read logged heights (StableSuccess is not one).
`tests/test_t5_lead.py`: 49 -> 55 tests. Above: `below_table` -> `below_line`, and the 3 s is the new tests alone.

- Reviewer's mutants: unseen-task alarms under "seen task" (new log where the rows differ whatever the folds: 15 of 30
  warned against 30 of 30); `broken()` on the first goal object only (a plate returns, on its own table top); lifts from
  the lowest height; int() of the median lead and of the median recovery length. All killed.
- The fifth, "goal names no movable object" counted over all records, is equivalent and no test can kill it: a
  record's `off` list is drawn from its own objects, so a record with none is always among the analysed. The nearby
  wrong counts (over map rows, over failures only) are now killed.
- Other gaps closed: the header and unused-row count with left-out scenarios; several broken episodes, several lines
  per episode and the episode count; every family and base-task group, with even-count step medians; the count in
  TOO FEW; recovery share pooled over successes of unequal length, the low end of the per-episode count range, "no
  failure to describe"; the first return of two; lifts from the median or running-minimum height; a nan table_top on
  the second object.
- Mutants (scratch copy, the worktree never edited for them), 62 on the final tree: 59 killed, 3 equivalent: the
  "all records" count above; successes among the lead failures (the table is printed only if no success fired); time
  to success taken as the episode length (the reviewer's: the same whenever an episode ends at its stable success).
- Output of `analyze_lead.py` before and after on five hand-made logs (the worked example; `hand_plan`; with the
  off-at-start pair; 29 irrecoverable failures; broken rule): byte-identical.
- CLUSTER CHECK T5/5.5: unchanged.

### 5.4 second review findings closed (same base, uncommitted)

No computed or printed value changed. Blocker: a false-alarm mask (or any other per-episode array) indexed by a
position among the kept episodes passed every test, because both left-out scenarios sorted last by index.

- Blocker: the exclusion test now runs with the left-out pair sorting first, in the middle and last (the test
  asserts where they sort), and the pair also has lifts, so a leak into recovery shows. New
  `mixed_plan` log: the left-out two first, then thresholds (none, 4, 25), alarm steps, fall steps, tasks and
  families that differ along the index order, hand-counted. It covers the warned / late / never / not judged counts,
  false alarms, successes not judged and both breakdowns.
- Hold 1 -> 3 in the fixtures; new test with a goal touched for 2 steps (a failure, also after the rule fired).
- New tests or cases: the rule firing at step 0 in a success; the two counts after a fall at step 0; an alarm at
  step 0 with a later fall (my addition, the same truthiness class); lifts from step 0 against step 1; a state
  wider than the map row says.
- `failed` is derived once, in `join`; `main` builds its array from the records. Lines wrapped to 110 in
  `analyze_lead.py`, `oracle.py` and the test file. IMPLEMENTATION says why the recovery share has no interval.
- CLUSTER CHECK T5/5.5 (above, edited in place): PASS IF and FAIL IF now check the commit line and that nothing
  under scripts/ or redqueen/ is changed. RUN LENGTH stays "not measured": no timing of this script or of the E1
  analysis on the cluster is recorded.
- `tests/test_t5_lead.py`: 55 -> 63 tests. `pytest -q`: 581 passed in 101 s. Import check printed the worktree's
  redqueen. py_compile, ruff gate and `git diff --check` clean.
- Mutants (scratch copies; unmutated 63 passed): 36 applied, 36 killed.
  - Named (7): false-alarm mask by position among kept; `failed = first_success_step is None`;
    `stable_step = first_success_step`; truthiness of a fired step 0 in `broken()` and in `n_hit`; lifts from
    step 1; state width checked with `<`.
  - Own (29): thr and first (together and each alone) by position among the kept, the hit and the kept failures;
    successes-not-judged and false alarms by position; arrays cut or shifted to the number kept; group by position;
    `kept` sliced by count; left-out names by position; .npz and map row by position; `i` in file order or counting
    kept only; outcomes reordered before the fit; recovery over all records or by position; step taken from a
    neighbour; step 0 truthiness in the other places; two more forms of hold ignored.
  - The first run had one survivor (successes not judged by position among kept: in `mixed_plan` the shift kept the
    count at 9). B's successes were moved to sort before A's, and the rerun killed all 36. With `failed` alone taken
    from `first_success_step` the kill is a TypeError in the recovery share, not an assertion.
- A sample of 13 mutants of earlier rounds (exclusion dropped, flag needs all, lead sign, 0 as warned, limits, rows
  swapped, first goal object only, table printed when broken, time to success, `<=`, 9-step lift, unused rows): all
  killed.
- Output of `analyze_lead.py` before and after, byte-identical: the seven example logs (worked example, `hand_plan`,
  off-at-start pair, too few, broken rule, not judged, rows differ; written with the old fixtures) and four new ones
  (`mixed_plan`, pair first, pair in the middle, rule fired at step 0).
- CLUSTER CHECK block run as written on a fake RQ_ROOT (54 episodes, laptop python): both exits 0. Its commit-line
  criteria cannot hold here, the work being uncommitted.

## 5.6 Two leftovers before the merge (base 586549e)

### Micro-plan

Governing text from the main checkout: PLAN T5 5.6, D-10, D-12; PROGRESS (jobs 57207694 and 57228895).

Files: this log (the commands of CLUSTER CHECK T5/5.3 and T5/5.2b); `tests/test_t5_lead.py` (one test, and
`fit_plan` takes another tenth episode). No code under `redqueen/` or `scripts/` changes. `grep -rniI 'osmesa'`
over the worktree: the only map_objects.py commands that set it are in this log. The other hits are
`smoke.sbatch` and the `env.sh` comment (the smoke test's render fallback, not map_objects.py), DESIGN's risk
table (not editable by a builder) and PLAN. README and IMPLEMENTATION give the command without a setting.

Invariants / patterns at risk: P8 (a fallback that hides a failed map run: the setting is chosen by an import
probe, and the map script is run once), P9 (stale command in a doc), P13 (which setting worked in job 57228895
is not known: no text may say), I1/I2 untouched. For the test: P14/I4 (who the threshold is fitted on).

§5 edge cases: neither setting imports (non-zero, map script not run); env.sh fails; the map script fails after
a good probe (non-zero, no retry); a MUJOCO_GL already set in the shell; a touched-only episode (predicate
true for 2 steps, hold 3).

§7 impact: none.

Worked example for the test: A's 9 successes and B's 9 all peak at 4 (disagreement) and 100/520 (timestep).
A's tenth episode peaks at 36 at step 5, touches the goal at steps 50 and 51 and is never stable: a failure.
Unseen task: A is fitted on B's 9, B on A's 9, so both thresholds are 4 from 9 successes. B's 30 failures
alarm at step 20 (25 > 4) and fall at step 150: lead 130; timestep alarms at step 100: lead 50. Were the tenth
a success, B's threshold would be 36 from 10 and its failures never warned.

### Done (5.6)

Files: this log, `tests/test_t5_lead.py` (one new test; `fit_plan` takes another tenth episode, its two old
calls unchanged). No file under `redqueen/`, `scripts/` or `docs/` changed. No RESULTS entry.

Cluster commands. CLUSTER CHECK T5/5.3 part 1 and T5/5.2b now choose MUJOCO_GL by importing
`libero.libero.envs.env_wrapper.ControlEnv` (the import `map_objects.py` makes) under egl, then disabled. The map
script runs once, under the first that imports, and is never retried; neither importing exits 1 without running
it. The 5.2b job is a here-document given to `sbatch` in place of `--wrap`; part 1 runs in a child `bash`, so its
`exit` does not end the `srun` shell. Part 2 of 5.3 now points to 5.2b. Both checks have a NOTE with what was
run before. NOT RUN ON THE CLUSTER. UNVERIFIED: that the import fails whenever a setting cannot work; if egl
imports and the run then fails on GL, the block exits non-zero and does not try disabled.

Shell test (scratch, stub `python` and `sbatch`, the real `env.sh` with a fake RQ_ROOT, the blocks cut out of
this log): `bash -n` clean on both and on the job script. Both blocks gave: egl works -> exit 0, run under egl;
only disabled -> exit 0, run under disabled; neither -> exit 1, map script not run; map script fails -> exit 1,
run once; MUJOCO_GL=osmesa already set -> probe still tries egl then disabled; RQ_ROOT unset -> exit 1, nothing
run. `srun` and the real imports were not exercised.

The test `test_a_touched_only_failure_is_not_among_the_successes_the_threshold_is_fitted_on` was WRITTEN AFTER
THE CODE; it passed on first run. Mutants in scratch copies (redqueen imported from the copy; unmutated
64 passed):
- the alarm fit's outcomes taken from "touched" (`main`: `failed` = `first_success_step is None`):
  1 failed, 63 passed, the new test only, on `assert set(n_cal) == {9} and set(thr) == {4.0}` (`{9, 10}`).
  With that line removed it still fails, on `warned before it: 0/30` against `30/30`. So before this step the
  mutant passed the file.
- the record's outcome taken from "touched" (`join`): 2 failed, 62 passed, but by a TypeError in the recovery
  share (`stable_step` is None), not an assertion (as noted under 5.4).

Verify: import check printed the worktree's `redqueen`; `pytest -q`: 582 passed in 45 s (581 before);
py_compile, the ruff gate and `git diff --check` clean.

Noticed, not changed (not map_objects commands with osmesa): README's map command sets no MUJOCO_GL, so
`env.sh`'s egl applies, and on a node where egl does not import it would fail; `smoke.sbatch` still falls back
to osmesa, which fails to import on this cluster (also on `main`).

## Merge preparation: `main` (efc4c01) into `rq-t5-lead-time` (dd7d150), ENGINEERING §11.2 item 7

Conflict resolution only, so no test-first phases. `git merge --no-ff --no-commit main` was in progress;
nothing staged or committed here.

- `docs/RESULTS.md` (the only unmerged file): both entries kept word for word, newest first: the T5 result
  from `main`, then the branch's code-change entry, then E1 of 2026-12-26. Entries not reworded.
- `docs/IMPLEMENTATION.md`, row `map_objects.py`: "The version with the flag has not run there. That job left
  254 of the 663 unmapped; the trial on `e1_prove` had mapped 8 of them, so 246 have never been mapped:
  CLUSTER CHECK T5/5.2b." was made false by job 57228895 (PROGRESS, T5). Replaced by "The version with the flag
  then mapped all 663 scenarios of `e1_full`, 0 invalid, and flagged one of them, task index 1958 (CLUSTER
  CHECK T5/5.2b, job 57228895, user, 2026-12-27)."
- `README.md`: unchanged; no sentence about the map, lead time or recovery time is false.
- Left as they are because they stay open: 0.41 as the living-room table top, fixtures outside the logged
  state, the 8 unexplained goal disagreements (so the joint order and `check_success()` items stay
  "unverified"), and which of egl or disabled worked. The tests item's "`e1_full` up to scenario 410" is a true
  account of those earlier runs and is also unchanged.
