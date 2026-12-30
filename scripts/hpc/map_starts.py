"""T10: what every logged scenario starts from (PLAN T10, step 10.1).

  python scripts/hpc/map_starts.py <rollout dir> --out <file>

Runs on the cluster, without a policy, rendering or GPU (it needs LIBERO-plus and LeRobot). For every valid
episode under the rollout directory it builds the scenario's environment once, as map_objects.py does, and
writes one JSON row: the scenario, state width and MuJoCo version; every movable object (name, first
position column, table top, position in the stored start state, whether the goal names it); the state
columns of the seven arm joints, looked up by name; and the arm's angles after the environment's reset and
after the stored start state is loaded. The reset is made as LeRobot makes it (one reset after building,
then the row's eval_seed, reset, load), and the stored state is the one LeRobot's own loader gives for the
row's init_state_id. The log is only read.

It records and judges nothing: D-14's rules are applied by the analysis (step 10.2). No object position,
height or arm angle is printed.

It proves its columns before writing. The stored state and logged states (those map_objects.py replays) are
loaded into the simulator: each movable object's position there must match its columns to within 0.1 mm, and
the goal must agree with raw_success on at least 99% of the logged ones. For the arm, 0.1 is added to every
column of the first logged state in turn, and the gripper's position or orientation must change with exactly
the seven columns of the joints looked up by name. That proves which columns they are, not their order, which
D-14's distance does not depend on (its three poses are read from the same columns). The simulator's state is
set directly here, so that the proof does not rest on what LIBERO-plus's own loading does to the robot.

It stops, writing no file, on: an existing output file, no valid episode, a missing .npz, a scenario that
appears twice, a row without an eval_seed, LeRobot's loader not importable, a log without one state per
step, another task name at the logged index, a scenario that cannot be built, a logged or stored state whose
width differs from the model's, an init_state_id with no stored state, an arm that is not seven single-angle
joints found in the model, a non-finite stored state, arm angle or gripper pose, a goal object without a free
joint, a failed column check or goal agreement under 99%. An object without a free joint that no goal names is left
out, listed in its row and counted.
"""
import argparse
import importlib
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))  # scripts/hpc, for what map_objects.py already does
import map_objects
from analyze_monitor import invalid_line, valid_rows  # scripts/, which map_objects put on the path

N_ARM_JOINTS = 7
ARM_NUDGE = 0.1  # added to one state column at a time: radians for an arm joint
GRIPPER_STILL = 1e-6  # no change of the gripper's position (m) or rotation matrix is larger than this
# Where LiberoEnv and its loader live differs between LeRobot revisions (redqueen/lerobot_hooks.py tries both).
LEROBOT_MODULES = ("lerobot.envs.libero", "lerobot.sim.integrations.libero")


def lerobot_init_states():
    """LeRobot's loader of a task's stored start states, so that the file is chosen as the rollouts chose it."""
    failed = []
    for module in LEROBOT_MODULES:
        try:
            return importlib.import_module(module).get_task_init_states
        except (ImportError, AttributeError) as e:
            failed.append(f"{module}: {e}")
    raise SystemExit(f"LeRobot's get_task_init_states cannot be imported ({'; '.join(failed)})")


def stored_state(load_states, row: dict, key: str, width: int) -> np.ndarray:
    """The stored start state the episode was reset to."""
    from libero.libero import benchmark

    states = load_states(benchmark.get_benchmark_dict()[row["suite"]](), row["task_index"], is_libero_plus=True)
    i = row["init_state_id"]
    if not 0 <= i < len(states):
        raise SystemExit(f"{key}: init_state_id {i}, but the task has {len(states)} stored start states")
    state = np.asarray(states[i], np.float64)
    if state.shape != (width,):
        raise SystemExit(f"{key}: the stored start state has {state.size} values and this model's has {width}")
    if not np.isfinite(state).all():
        raise SystemExit(f"{key}: the stored start state has a non-finite value")
    return state


def arm_joints(env, key: str) -> tuple[list[str], list[int]]:
    """(names, state columns) of the arm's joints, by the names the robot gives them."""
    names = list(env.env.robots[0].robot_joints)
    if len(names) != N_ARM_JOINTS:
        raise SystemExit(f"{key}: the robot has {len(names)} arm joints ({', '.join(names)}), "
                         f"not {N_ARM_JOINTS}")
    columns = []
    for name in names:
        # That a name the model does not have raises is from memory (UNVERIFIED); check_arm judges the columns.
        address = env.sim.model.get_joint_qpos_addr(name)
        if isinstance(address, tuple):
            raise SystemExit(f"{key}: arm joint {name} is not a single-angle joint")
        columns.append(1 + int(address))  # the state is time, then qpos, then qvel
    return names, columns


def movable_objects(env, goal_names: set[str]) -> tuple[list[dict], list[str]]:
    """(every object with a free joint, names of the objects without one)."""
    table_top = float(env.env.workspace_offset[2])
    objects, not_free = [], []
    for name in env.env.objects_dict:
        column = map_objects.free_column(env, name)
        if column is None:
            not_free.append(name)
        else:
            objects.append({"name": name, "column": column, "table_top": table_top,
                            "in_goal": name in goal_names})
    return objects, not_free


def arm_angles(env, key: str, columns: list[int], when: str) -> list[float]:
    """The arm's angles now, read from the state as the log records it."""
    angles = np.asarray(env.get_sim_state(), np.float64)[columns]
    if not np.isfinite(angles).all():
        raise SystemExit(f"{key}: non-finite arm angle {when}")
    return angles.tolist()


def gripper_pose(env, key: str, state: np.ndarray) -> np.ndarray:
    """The gripper's position and rotation matrix in a state set directly on the simulator."""
    env.sim.set_state_from_flattened(state)
    env.sim.forward()
    site = env.env.robots[0].eef_site_id
    pose = np.concatenate([env.sim.data.site_xpos[site], np.ravel(env.sim.data.site_xmat[site])])
    if not np.isfinite(pose).all():
        raise SystemExit(f"{key}: non-finite gripper pose")
    return pose


def check_arm(env, key: str, columns: list[int], state: np.ndarray) -> int:
    """Stops unless the columns of `state` that move the gripper are exactly `columns`; returns how many columns
    were tried. The simulator is left in the state it was found in.
    """
    found = np.array(env.get_sim_state(), np.float64)
    still = gripper_pose(env, key, state)
    moving = []
    for column in range(len(state)):
        nudged = state.copy()
        nudged[column] += ARM_NUDGE
        if np.abs(gripper_pose(env, key, nudged) - still).max() > GRIPPER_STILL:
            moving.append(column)
    env.sim.set_state_from_flattened(found)
    env.sim.forward()
    if moving != sorted(columns):
        raise SystemExit(f"{key}: arm column mismatch: the gripper moves with state columns {moving}, and the arm "
                         f"joints by name are in columns {sorted(columns)}")
    return len(state)


def record_scene(row: dict, path: Path, load_states) -> tuple[dict, dict]:
    """(the scenario's record, what its column checks covered and found)."""
    key = f"{row['suite']} task_index {row['task_index']}"
    state, raw = map_objects.load_episode(path)
    env = map_objects.build_env(row)
    scene, _ = map_objects.map_scene(env, key, state)  # resets once, as LeRobot does after building
    stored = stored_state(load_states, row, key, scene["state_width"])

    env.seed(row["eval_seed"])
    env.reset()
    objects, not_free = movable_objects(env, {o["name"] for o in scene["objects"]})
    names, columns = arm_joints(env, key)
    after_reset = arm_angles(env, key, columns, "after the reset")  # before any state is loaded
    # replay loads with set_init_state, as LeRobot does, and proves the object columns on the stored state.
    _, _, stored_compared = map_objects.replay(env, f"{key} (stored state)", objects, stored[None],
                                               np.zeros(1, bool), [0])
    after_load = arm_angles(env, key, columns, "after the stored state was loaded")

    steps = map_objects.check_steps(raw)
    wrong, position_error, logged_compared = map_objects.replay(env, key, objects, state, raw, steps)
    nudged = check_arm(env, key, columns, state[0].astype(np.float64))
    env.close()

    record = {k: row[k] for k in ("suite", "task_index", "task_name", "init_state_id")}
    record |= {"reset_seed": row["eval_seed"], "state_width": scene["state_width"]}
    record["objects"] = [o | {"stored_position": stored[o["column"]:o["column"] + 3].tolist()} for o in objects]
    record |= {"not_free": not_free, "arm_joints": names, "arm_columns": columns,
               "arm_after_reset": after_reset, "arm_after_load": after_load}
    checks = {"steps": steps, "wrong": wrong, "raw": raw, "position_error": position_error,
              "logged_positions": logged_compared, "stored_positions": stored_compared, "nudged": nudged}
    return record, checks


def print_scene(key: str, record: dict, checks: dict, seconds: float) -> None:
    """One scenario's columns and checks. No position or angle: nothing here may show how a scene starts."""
    wrong, n = checks["wrong"], len(checks["steps"])
    for t in wrong:
        logged = bool(checks["raw"][t])
        print(f"  goal disagrees: {key} step {t}: logged {logged}, replayed {not logged}")
    found = ", ".join(f"{o['name']} (column {o['column']})" for o in record["objects"]) or "none"
    print(f"  movable objects: {found}; without a free joint: {', '.join(record['not_free']) or 'none'}; "
          f"arm columns {record['arm_columns']}; state width {record['state_width']}; "
          f"goal agrees {n - len(wrong)}/{n}; {seconds:.1f} s", flush=True)


def print_checks(results: list[tuple[dict, dict]]) -> tuple[int, int]:
    """What the column checks covered, and what was left out; returns (goal agreements, states checked for them).
    results: (record, checks) of each scenario.
    """
    checked = sum(len(c["steps"]) for _, c in results)
    agreed = checked - sum(len(c["wrong"]) for _, c in results)
    logged = sum(c["logged_positions"] for _, c in results)
    stored = sum(c["stored_positions"] for _, c in results)
    worst = max(c["position_error"] for _, c in results) * 1000
    proven = sum(c["nudged"] > 0 for _, c in results)
    nudged = sum(c["nudged"] for _, c in results)
    print(f"replayed {logged} positions of logged states and {stored} of stored states, all within 0.1 mm "
          f"of the mapped columns (largest difference in logged states {worst:.4f} mm)")
    print(f"arm columns proven in {proven} of {len(results)} scenarios ({nudged} state columns nudged): in each, "
          f"exactly the seven of the joints by name move the gripper")
    print(f"goal agrees with raw_success on {agreed}/{checked} checked states")
    print(f"scenarios with no movable object: {sum(not r['objects'] for r, _ in results)}")
    left_out = Counter(name for r, _ in results for name in r["not_free"])
    listed = ", ".join(f"{name} in {n} scenario{'s' * (n != 1)}" for name, n in sorted(left_out.items()))
    print(f"objects without a free joint, left out: {len(left_out)}"
          + (f" ({listed})" if listed else ""))
    return agreed, checked


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, help="a finished rollout directory; every episodes.jsonl under it is read")
    ap.add_argument("--out", type=Path, required=True, help="the file to write; must not exist")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: it is never overwritten; choose another --out")

    valid, reasons, n_invalid = valid_rows(args.logs)
    print(invalid_line(n_invalid, reasons))
    if not valid:
        raise SystemExit(f"no valid episode under {args.logs}: nothing to record")
    valid.sort(key=lambda v: (v[1]["suite"], v[1]["task_index"]))
    unseeded = [row["task_index"] for _, row, _ in valid if row.get("eval_seed") is None]
    if unseeded:
        raise SystemExit(f"{len(unseeded)} of {len(valid)} valid rows have no eval_seed (first: task_index "
                         f"{unseeded[0]}), so their reset cannot be made again")
    load_states = lerobot_init_states()  # before any build, so that a missing import stops at once
    import mujoco

    print(f"MuJoCo {mujoco.__version__}; stored start states from "
          f"{load_states.__module__}.get_task_init_states")

    results, seconds = [], []
    for i, (_, row, path) in enumerate(valid, 1):
        key = f"{row['suite']} task_index {row['task_index']}"
        print(f"[{i}/{len(valid)}] {key} {row['task_name']}", flush=True)  # names a traceback's scenario
        started = time.monotonic()
        record, checks = record_scene(row, path, load_states)
        seconds.append(time.monotonic() - started)
        results.append((record | {"mujoco_version": mujoco.__version__}, checks))
        print_scene(key, record, checks, seconds[-1])

    agreed, checked = print_checks(results)
    if 100 * agreed < map_objects.MIN_AGREEMENT_PERCENT * checked:
        raise SystemExit(f"FAIL: the goal agrees with raw_success on only {agreed}/{checked} checked "
                         f"states, under {map_objects.MIN_AGREEMENT_PERCENT}%: no file written")

    map_objects.write_rows([record for record, _ in results], args.out)
    print(f"mapped {len(results)} of {len(valid)} scenarios; {np.mean(seconds):.1f} s per scenario "
          f"(slowest {max(seconds):.1f} s); wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
