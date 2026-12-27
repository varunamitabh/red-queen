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
  MUJOCO_GL: the value job 57198964 used (osmesa below).
COMMAND (one line):
  sbatch --account=<acct> --partition=<cpu partition> --cpus-per-task=4 --mem=16G --time=02:00:00 --job-name=rq-map --output=map-e1_full-%j.out --wrap='bash -c "export RQ_OFFLINE=1; source scripts/hpc/env.sh && MUJOCO_GL=osmesa python scripts/hpc/map_objects.py \$RQ_OUT/rollouts/e1_full --out \$RQ_OUT/maps/e1_full_objects.jsonl"'
  $RQ_OUT/maps/e1_full_objects.jsonl should not exist (the failed run wrote no map). A .partial beside it is harmless.
  The trial on e1_prove need not be repeated; its map has no off_at_start.
RUN LENGTH: 663 environment builds, no policy, no GPU. About 12 to 25 minutes (410 scenarios took 7 min; the trial
  measured 2.3 s each).
PASS IF:
  - sacct: COMPLETED 0:0; "invalid episodes, excluded: 0"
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
    "FAIL: the goal agrees", or a traceback; or a map file present after a failed run
  - more than half of the scenarios of one table top are flagged: that points at the table height or the body origin,
    not at broken scenes. Bring it back before using the flags.
  - any PASS IF line is missing or differs
PASTE BACK: the output of all the commands below (all the flagged lines, however many). Run them in the repo root, in a
  shell with RQ_ROOT exported; env.sh sets RQ_OUT. F is the job's output file. On a failed job use tail -n 30.
    export RQ_OFFLINE=1; source scripts/hpc/env.sh
    F=map-e1_full-<jobid>.out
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
