# T10 build log (start-scene check)

## Step 10.1: a script records every scene's start (base d329e1a)

### Micro-plan

Files and functions:

- New `scripts/hpc/map_starts.py`: `lerobot_init_states`, `arm_joints`, `movable_objects`, `arm_angles`,
  `check_arm`, `record_scene`, `main`. Imports `map_objects` (sibling) for `build_env`, `load_episode`,
  `map_scene` (reset, width check, goal objects, parsed problem), `check_steps`, `replay`, `free_column`,
  `write_rows`; `valid_rows` and `invalid_line` from `analyze_monitor.py`, as map_objects does.
- `scripts/hpc/map_objects.py`: two helpers moved out to be shared, `free_column` (the column lookup inside
  `map_scene`) and `write_rows` (the partial-then-rename write inside `main`). Output must stay byte-identical;
  a test pins the bytes before the change.
- `tests/test_t10_map_starts.py` (new), one line in `tests/test_t6_originals.py` (the refusal list).
- `docs/IMPLEMENTATION.md`: Scripts entry, a "Start map" format section, Tests item, the refusal list.
- No change to `redqueen/`, job scripts, `configs/`.

Order per scenario (LeRobot clone HEAD `sim/integrations/libero.py`: `_ensure_env` builds and resets once;
`reset` does `seed`, `reset`, `set_init_state`): build from `task.bddl_file` (as LeRobot and map_objects), reset
(`map_scene`), `env.seed(row eval_seed)`, `env.reset()`, read the arm, `set_init_state(stored)`, read the arm.
ControlEnv cuts `_view_..._initstate_N` back to the base file itself and swaps the robot name (user's read,
PROGRESS T5/5.1), so building it from the variant's `bddl_file` keeps the perturbation; reading before the load
keeps it visible.

Invariants and patterns at risk: I5 (join by suite and index; init_state_id picks the state), I7 (never
overwrite; written whole), P7 (0-based index, 0-based init_state_id), P8 (objects without a free joint are listed
and counted, invalid rows counted), P13 (robot attribute, reset noise, raw sim load: UNVERIFIED), P1 (each proof
has a test that it fires). I1, I2, I4, I9 untouched (nothing chooses scenarios or scores anything).

§5 edge cases: no valid episode; output exists; missing .npz, duplicate, original tasks (read_rows); scene with no
movable object; non-goal object without a free joint; goal object without one (map_scene stops); init_state_id
out of range or negative; row without eval_seed; stored state of another width; non-finite stored state, pose or
logged arm angle; arm joint count other than 7; arm joint with a free address; LeRobot loader not importable.
Not applicable: statistics (the script computes none), hooks, cleaning.

§7 impact: none (a new file format written by a new script; no logged or reported number changes).

Worked example (fake with the robot not first): qpos = moka_pot_1 (free, 7), robot0_joint1..7 (7 hinges),
2 gripper hinges, ketchup_1 (free, 7), stove knob (1). Addresses 0, 7..13, 14, 15, 16, 23. State = time, qpos,
qvel, so columns: moka 1, arm 8..14, ketchup 17; nq 24, nv 22, width 47. Row (libero_10, task_index 438 0-based,
init_state_id 2): stored state = states[2] (the third), not states[0]. Stored ketchup position =
states[2][17:20]. Arm after reset = the pose ControlEnv took from `initstate_N` in the file name (plus reset
noise under seed 1000); arm after load = states[2][8:15].

Decisions within the step:

- The arm column proof sets the simulator with `env.sim.set_state_from_flattened` + `forward`, not
  `set_init_state`: if a build re-posed the arm after loading (which is the question T10 asks), the wrapper's load
  could not prove columns. Object columns are proven by `map_objects.replay` (`set_init_state`), as in T5.
  (The proof itself was replaced in retry 1, below.)
- The goal-agreement gate of T5 (99%) is kept: it is part of "as T5 did" and the only check that can see another
  joint order.
- The reset is seeded with the row's `eval_seed`; a row without one stops the run.

### Test-first record

1. `tests/test_t5_map.py::test_the_map_file_is_byte_for_byte_what_it_was` was written first and passed on the
   unchanged `map_objects.py` (46 passed), then again after `free_column` and `write_rows` were moved out.
2. `tests/test_t10_map_starts.py` against a stub `map_starts.py` (writes an empty file, proves nothing):
   assertion failures such as `assert [] == [100, 438]`, `Failed: DID NOT RAISE SystemExit` (25 of them) and
   `assert 0.0 == 5e-05`. One test changed after the code: the "nothing is printed" test matched pose values near
   0 against the printed "0.0000" differences, so it now ignores values within 0.05 of 0.

### Verification (laptop, Tier L)

- Import check from `/`: `.../.worktrees/t10-start-scenes/redqueen/__init__.py`.
- `PYTHONPATH="$PWD" /opt/anaconda3/bin/python -m pytest -q`: 813 passed in 92 s.
- `ruff check --isolated --target-version py310 --select E9,F,B,BLE,S110` on the five Python files: clean.
  `py_compile`: ok. No `.sh` or `.sbatch` changed. The CLUSTER CHECK's shell blocks pass `bash -n`, and its two
  Python snippets ran here on made-up rows.

### Mutants (scratch copy outside the worktree; all 13 caught by `tests/test_t10_map_starts.py`, M13 by T5's)

M1 after-reset pose read after the load. M2 arm taken to be the first joints (addresses 0..6, columns 1..7,
self-consistent, so the column proof cannot see it; the row tests do). M3 columns 1..7 with looked-up addresses.
M4 `init_state_id` ignored. M5 reset seeded with 0. M6 no second, seeded reset. M7 after-load pose copied from
the stored state. M8 only the goal's objects. M9 arm proof through `set_init_state`. M10 arm proof on the first
step only. M11 no arm proof. M12 stored-state width not checked. M13 `map_objects` writes other bytes.

### Retry 1 (reviewer FAIL: four blockers and two label nits)

1. Arm proof was circular (set qpos from the state, compared qpos[a] with state[1+a]: any address passed). Replaced
   by `check_arm(env, key, columns, state) -> columns tried`: on the first logged state, add 0.1 to every state
   column in turn and require the grip site's position or rotation matrix (`robots[0].eef_site_id`,
   `sim.data.site_xpos/site_xmat`) to change with exactly the seven claimed columns. Nudging every column, not
   only the claimed seven, also catches another joint that moves the gripper (an eighth column); set equality
   with seven movers gives distinctness. Orientation is included because the wrist roll may not move the site.
   It proves the set, not the order; D-14's distance is order-free. The simulator is restored, and nothing is
   read from it afterwards. `ARM_TOL_RAD` and the angle comparison are gone; `arm_joints` returns (names, columns).
   PLAN 10.1 words the arm proof as "angles likewise"; an angle comparison cannot prove anything here.
2. Alike groups in the instrument check are now a FINDING, not a FAIL; a reset check (ControlEnv against
   OffScreenRenderEnv) and a grep tell the two causes apart.
3. CLUSTER CHECK part 2 is written out.
4. `map_objects.replay` now also returns the number of positions it compared (its printed output is unchanged;
   one unpacking line in `tests/test_t5_map.py`); both printed counts come from it.
Nits: the two "robosuite raises" claims are labelled UNVERIFIED; the reset noise and `objects_dict` items now
have CLUSTER CHECK lines (RESET CHECK, FREE-JOINT CHECK).

Test-first: the new tests on the unchanged script gave 24 failed, 78 passed (with test_t5_map), among them
`Failed: DID NOT RAISE SystemExit` for the 4 wrong-address cases, the 3 wrong-name cases and the eighth joint, and
`ValueError: not enough values to unpack (expected 3, got 2)` for `replay`. The stored-state test passed on the
unchanged script (the check was there) and fails with `DID NOT RAISE` once that call is replaced by
`set_init_state` in a scratch copy.

Mutants (scratch copy, all 11 caught by `tests/test_t10_map_starts.py`): arm columns 1..7; arm columns 15..21
(fingers and ketchup); addresses without the +1; arm check not called; position without orientation; only the
claimed columns nudged; claimed columns a subset of the movers passes; simulator not restored; no non-finite pose
stop; stored-state proof removed; the same with the count still taken from the objects. M9 to M11 above concern
the replaced proof.

Verification: import check from `/` prints the worktree's `redqueen`; `pytest -q` 831 passed; ruff §11.6 and
`py_compile` clean; no `.sh` or `.sbatch` changed. The CLUSTER CHECK's shell blocks pass `bash -n`, and its four
Python snippets ran here against the test fakes on a file the script wrote.

### UNVERIFIED (the laptop cannot show these)

- LeRobot e581c1d has `get_task_init_states(task_suite, i, is_libero_plus)` and resets in the order read in the
  clone at c52d6050; and the episode's own reset was seeded with exactly the row's `eval_seed`.
- `env.env.robots[0].robot_joints` names the seven arm joints, `robots[0].eef_site_id` is the grip site,
  `env.sim.set_state_from_flattened` sets the state, and `sim.data.site_xpos/site_xmat` give the site's pose (from
  memory of robosuite 1.4). That a joint name the model lacks makes `get_joint_qpos_addr` raise (from memory).
- Exactly the seven arm joints move the grip site (if not, the script stops).
- `env.env.objects_dict` holds every movable object (FREE-JOINT CHECK).
- Built without rendering from the task's `bddl_file`, a Robot Initial States variant gets its perturbed arm pose
  at reset, as LeRobot's OffScreenRenderEnv does (RESET CHECK). The user's read says ControlEnv handles the
  `_view_..._initstate_N` name itself; nothing has run.
- Seeding with `eval_seed` repeats the episode's reset noise, if the reset adds any (RESET CHECK).
- `env.sim.model.nq` and `.nv`, `robots[0].robot_model`, and `OffScreenRenderEnv` living in `env_wrapper` (from
  memory; used by the checks below, not the script).

### Decisions a later builder (10.2) must know

- File: one row per scenario, fields in IMPLEMENTATION "Start map". `arm_after_reset` / `arm_after_load` are the
  two poses of D-14, in radians, in the order of `arm_columns`; row 0 of the log is `state[0, arm_columns]`.
- Every free-joint object is listed, with `in_goal`; objects without a free joint are in `not_free`.
- In the loop pool's `libero_10` names, `_initstate_N` with N > 0 is exactly the Robot Initial States family
  (393 of 393 in `configs/task_classification.json`); Camera, Language and Sensor Noise end in `initstate_0`.
- No RESULTS entry: no logged or reported number changes meaning.

### CLUSTER CHECK T10/10.1 (the map part of step 10.3; not run)

```
CLUSTER CHECK T10/10.1
PURPOSE: map_starts.py runs on the real LeRobot and LIBERO-plus: LeRobot's loader gives the stored states, the
  object columns are right in the simulator, the columns of the arm joints found by name are exactly those that
  move the gripper, and the build used here gives each variant the reset pose the rollouts' build gives it. No
  start result is read: nothing below compares a logged row with a pose or a stored position.
BEFORE: the cluster clone must be on branch rq-t10-start-scenes at the T10/10.1 commit (not committed or pushed
  when this was written). Run everything from the repo root, with RQ_ROOT exported. Put your account for <acct>.
    git fetch origin && git checkout rq-t10-start-scenes && git log --oneline -1

COMMAND, PART 1 (trial, the 16 scenarios of e1_prove). Paste the whole block; lines start at the left margin.
sbatch --account=<acct> --partition=hpg-default --cpus-per-task=4 --mem=16G --time=01:00:00 --job-name=rq-starts --output=starts-e1_prove-%j.out <<'EOF'
#!/bin/bash
unset PYTHONPATH   # no MuJoCo from the T9 folders; env.sh sets what is needed
export RQ_OFFLINE=1; source scripts/hpc/env.sh || exit 1
echo "repo $(git rev-parse --short HEAD) lerobot $(git -C "$RQ_SRC/lerobot" rev-parse --short HEAD) libero-plus $(git -C "$RQ_SRC/LIBERO-plus" rev-parse --short HEAD)"
GL=
for g in egl disabled; do
  if MUJOCO_GL=$g python -c "from libero.libero.envs.env_wrapper import ControlEnv"; then GL=$g; break; fi
  echo "MUJOCO_GL=$g: the simulator import failed (error above)"
done
if [ -z "$GL" ]; then echo "neither egl nor disabled can import the simulator: map script not run"; exit 1; fi
echo "MUJOCO_GL used: $GL"
MUJOCO_GL=$GL python scripts/hpc/map_starts.py "$RQ_OUT/rollouts/e1_prove" --out "$RQ_OUT/maps/e1_prove_starts.jsonl"
EOF

COMMAND, PART 2 (all 663 of e1_full): only after part 1 passes. Paste the whole block.
sbatch --account=<acct> --partition=hpg-default --cpus-per-task=4 --mem=16G --time=03:00:00 --job-name=rq-starts --output=starts-e1_full-%j.out <<'EOF'
#!/bin/bash
unset PYTHONPATH   # no MuJoCo from the T9 folders; env.sh sets what is needed
export RQ_OFFLINE=1; source scripts/hpc/env.sh || exit 1
echo "repo $(git rev-parse --short HEAD) lerobot $(git -C "$RQ_SRC/lerobot" rev-parse --short HEAD) libero-plus $(git -C "$RQ_SRC/LIBERO-plus" rev-parse --short HEAD)"
GL=
for g in egl disabled; do
  if MUJOCO_GL=$g python -c "from libero.libero.envs.env_wrapper import ControlEnv"; then GL=$g; break; fi
  echo "MUJOCO_GL=$g: the simulator import failed (error above)"
done
if [ -z "$GL" ]; then echo "neither egl nor disabled can import the simulator: map script not run"; exit 1; fi
echo "MUJOCO_GL used: $GL"
MUJOCO_GL=$GL python scripts/hpc/map_starts.py "$RQ_OUT/rollouts/e1_full" --out "$RQ_OUT/maps/e1_full_starts.jsonl"
EOF

RUN LENGTH: no policy. UNVERIFIED estimate: part 1 a few minutes; part 2 30 to 90 minutes (T5's map of the same
  scenes took 25 minutes; this builds each scene about twice and nudges each state column once).

CHECKS after each part (NAME is e1_prove or e1_full, F the job's output file):
unset PYTHONPATH; export RQ_OFFLINE=1; source scripts/hpc/env.sh
NAME=e1_prove; F=starts-$NAME-<jobid>.out; M="$RQ_OUT/maps/${NAME}_starts.jsonl"
sacct -j <jobid> --format=JobID,State,ExitCode,Elapsed,MaxRSS
grep -E '^(repo |MUJOCO_GL used|MuJoCo |invalid episodes)' $F
grep -E '^(replayed |arm columns proven|goal agrees|scenarios with no|objects without|mapped )' $F
grep -c 'goal disagrees' $F
wc -l "$M"
grep -o '"arm_joints": \[[^]]*\]' "$M" | sort | uniq -c
grep -o '"arm_columns": \[[^]]*\]' "$M" | sort | uniq -c
grep -c '"name": "ketchup_1"' "$M"
python - "$RQ_OUT/maps/${NAME}_objects.jsonl" "$M" <<'PY'
import json, sys
old, new = ({(r["suite"], r["task_index"]): r for r in map(json.loads, open(p))} for p in sys.argv[1:])
goal = lambda r, every: {o["name"]: (o["column"], o["table_top"]) for o in r["objects"] if every or o["in_goal"]}
diff = [k for k in new if k not in old or old[k]["state_width"] != new[k]["state_width"]
        or goal(old[k], True) != goal(new[k], False)]
print(f"T5 map {len(old)} scenarios, start map {len(new)}; goal objects, columns, table tops or widths that "
      f"differ: {len(diff)}", diff[:10])
PY

AFTER PART 2 ONLY, three more. Run the CHECKS lines first (they set the environment and M).

(a) INSTRUMENT CHECK (reads the new file alone, not the log):
python - "$M" <<'PY'
import json, re, sys
import numpy as np
rows = [json.loads(line) for line in open(sys.argv[1])]
posed = lambda r: re.search(r"_initstate_[1-9]", r["task_name"]) is not None
scene = lambda r: re.match(r"[A-Z_]+SCENE\d+", r["task_name"]).group()
usual = {s: np.median([r["arm_after_reset"] for r in rows if scene(r) == s and not posed(r)], axis=0)
         for s in {scene(r) for r in rows}}
for label, want in (("Robot Initial States", True), ("all other families", False)):
    d = [np.linalg.norm(np.subtract(r["arm_after_reset"], usual[scene(r)])) for r in rows if posed(r) == want]
    print(f"{label}: {len(d)} rows; reset pose from the scene's usual one, rad: min {min(d):.3f}, "
          f"median {np.median(d):.3f}, max {max(d):.3f}")
PY

(b) FREE-JOINT CHECK (does a scene hold a free object the file does not list; one scene per scene and object
count). Put the MUJOCO_GL the job printed:
MUJOCO_GL=<egl or disabled> python - "$M" <<'PY'
import json, re, sys
sys.path.insert(0, "scripts/hpc")
import map_objects
rows = {}
for r in map(json.loads, open(sys.argv[1])):
    rows.setdefault((re.match(r"[A-Z_]+SCENE\d+", r["task_name"]).group(), len(r["objects"])), r)
differ = 0
for r in rows.values():
    env = map_objects.build_env(r)
    free = env.sim.model.nq - env.sim.model.nv
    if free != len(r["objects"]):
        differ += 1
        print("DIFFER", r["task_index"], r["task_name"], "free joints", free, "listed", len(r["objects"]))
    env.close()
print(f"free joints against listed objects: {len(rows)} scenes built, {differ} differ")
PY

(c) RESET CHECK (the build used here against the rollouts' build, on three Robot variants and a plain variant of
the same scenes). It needs rendering. If it fails on the CPU node for lack of an OpenGL context, run it in a short
GPU session, after repeating the first two CHECKS lines there:
srun --account=<acct> --partition=<gpu partition> --gpus=1 --cpus-per-task=4 --mem=16G --time=00:15:00 --pty bash
The check:
MUJOCO_GL=egl python - "$M" <<'PY'
import json, os, re, sys
import numpy as np
from libero.libero import benchmark, get_libero_path
from libero.libero.envs.env_wrapper import ControlEnv, OffScreenRenderEnv
posed = lambda r: re.search(r"_initstate_[1-9]", r["task_name"]) is not None
scene = lambda r: re.match(r"[A-Z_]+SCENE\d+", r["task_name"]).group()
rows = [r for r in map(json.loads, open(sys.argv[1])) if r["suite"] == "libero_10"]
suite = benchmark.get_benchmark_dict()["libero_10"]()
for s in sorted({scene(r) for r in rows if posed(r)})[:3]:
    for r in [next(r for r in rows if scene(r) == s and posed(r) == p) for p in (False, True)]:
        task = suite.get_task(r["task_index"])
        path = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        print(s, "Robot variant" if posed(r) else "plain variant", r["task_index"], task.bddl_file)
        for build, more in ((ControlEnv, {"has_offscreen_renderer": False, "use_camera_obs": False}),
                            (OffScreenRenderEnv, {})):
            env = build(bddl_file_name=path, **more)
            env.reset()
            poses = []
            for seed in (r["reset_seed"], r["reset_seed"], r["reset_seed"] + 1):
                env.seed(seed)
                env.reset()
                poses.append(np.array(env.get_sim_state())[r["arm_columns"]])
            print(f"  {build.__name__}: {type(env.env.robots[0].robot_model).__name__}; pose "
                  f"{np.round(poses[0], 3).tolist()}; same seed again differs by "
                  f"{np.abs(poses[0] - poses[1]).max():.1e}, next seed by {np.abs(poses[0] - poses[2]).max():.1e}, "
                  f"the file's arm_after_reset by {np.abs(poses[0] - r['arm_after_reset']).max():.1e}")
            env.close()
PY
grep -n -i -E "initstate|robot" "$RQ_SRC/LIBERO-plus/libero/libero/envs/env_wrapper.py"

PASS IF (both parts):
  - sacct COMPLETED 0:0; "invalid episodes, excluded: 0"; repo at the 10.1 commit, lerobot e581c1d, libero-plus 4976dc3
  - "MUJOCO_GL used: egl" or "disabled"; "MuJoCo 3.8.1; stored start states from lerobot.<...>.get_task_init_states"
  - "replayed N positions of logged states and M of stored states, all within 0.1 mm", N > 0 and M > 0
  - "arm columns proven in K of K scenarios (...): in each, exactly the seven of the joints by name move the
    gripper", K the number mapped
  - "goal agrees with raw_success on k/n" with k/n >= 0.99
  - "scenarios with no movable object: 0"
  - "mapped 16 of 16" (part 1) or "mapped 663 of 663" (part 2), and wc -l gives the same number
  - one arm_joints line, naming robot0_joint1 to robot0_joint7; the arm_columns counts add to the number mapped
  - "goal objects, columns, table tops or widths that differ: 0" (against T5's proven object map)
  - part 2: the ketchup_1 count is at least 160 (the variants of libero_10 tasks 0, 1 and 7; T9 saw ketchup_1 in all
    three scenes), so objects no goal names are in the file
  - part 2: "Robot Initial States: 208 rows", "all other families: 455 rows"
  - part 2: "free joints against listed objects: <n> scenes built, 0 differ"
  - part 2, reset check, for both builds on every scenario: "same seed again differs by" under 1e-6 (the seed
    repeats the reset noise), "the file's arm_after_reset by" under 1e-6, and both builds name the same robot
  - "objects without a free joint, left out: 0". If it is not 0, paste the line: it passes only if every name is
    something a gripper could not pick up or knock over
FAIL IF:
  - any of: "position mismatch", "arm column mismatch", "non-finite", "columns and this model's has",
    "stored start state", "init_state_id", "arm joints", "single-angle joint", "no eval_seed",
    "cannot be imported", "has no free joint", "in this install", "FAIL: the goal agrees",
    "neither egl nor disabled", or a traceback after the "MUJOCO_GL used:" line (one before it is from a setting the
    probe rejected); or a map file after a failed job
  - reset check: ControlEnv and OffScreenRenderEnv give different poses or robots for the same scenario (the build
    used here is not the rollouts'; if OffScreenRenderEnv poses a Robot variant and ControlEnv does not, this build
    loses the pose). Do not go on to the analysis
  - reset check: "the file's arm_after_reset by" or "same seed again differs by" is 1e-6 or more
  - any PASS IF line is missing or differs
FINDING, NOT A FAIL (paste it back before the analysis):
  - the two groups of the instrument check look alike (Robot median not above the others' max), and in the reset
    check both builds agree and give each Robot variant the plain variant's pose (to within the reset noise, the
    size of "next seed by"): the rollouts' own environment applies no perturbed pose. That is a result about the
    Robot Initial States label, not a fault in the script. D-14 would then likely call those scenarios "cannot
    tell", so how to report it is a decision to take before step 10.3's analysis
  - "next seed by" is 0: the reset adds no noise, and the seed does not matter
PASTE BACK: the output of every CHECKS command, and after part 2 also of (a), (b), (c) and the grep. On a failed
  job, the last 30 lines of the job's output file.
```
