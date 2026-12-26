"""T5: which columns of the logged simulator state hold each scenario's goal objects (PLAN T5, step 5.2).

  python scripts/hpc/map_objects.py <rollout dir> --out <map file>

Runs on the cluster, without a policy or a GPU (it needs LIBERO-plus). For every valid episode under the rollout
directory it builds the scenario's environment once, without rendering, and writes one JSON row: suite, task_index,
task_name, state_width, goal, and for each movable object the goal names its name, first position column and table
top height. The log is only read.

It proves the map before writing it: logged states (first, last, evenly spaced ones and both sides of every
raw_success flip) are loaded into the simulator, each object's position there is compared with the mapped columns,
and the goal is evaluated again and compared with the logged raw_success.

It stops, writing no map, on: an existing output file, no valid episode, a missing .npz, a scenario that appears
twice, a log without one state per step, another task name at the logged index, a scenario that cannot be built, a
state width that differs from the model's, a goal argument that belongs to no object or fixture, a goal object
without a free joint, a goal object that starts more than 5 cm below its table top, or a position off by more than
0.1 mm. At the end it fails if the goal agrees with raw_success on under 99% of all checked states.

It prints no drop counts and, apart from a failed start check, no object heights: D-12's rule stays unseen.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # scripts/, for the row reading that E1 uses
from analyze_monitor import invalid_line, valid_rows

N_SPACED = 10  # evenly spaced checked states per episode, the first and last included
POSITION_TOL_M = 1e-4
START_BELOW_M = 0.05
MIN_AGREEMENT_PERCENT = 99


def goal_objects(problem: dict) -> tuple[list[str], list[str]]:
    """(movable objects, fixtures) the goal names, each once, in the order it names them."""
    objects = [n for names in problem["objects"].values() for n in names]
    fixtures = [n for names in problem["fixtures"].values() for n in names]
    movable, fixed = [], []
    for clause in problem["goal_state"]:
        for arg in clause[1:]:
            # A region is named after what it is on: basket_1_contain_region belongs to basket_1 (UNVERIFIED
            # as a rule, CLUSTER CHECK T5/5.3).
            owners = [n for n in objects + fixtures if arg == n or arg.startswith(n + "_")]
            if not owners:
                raise SystemExit(f"goal argument {arg!r} is no object or fixture, nor a region of one")
            owner = max(owners, key=len)
            found = movable if owner in objects else fixed
            if owner not in found:
                found.append(owner)
    return movable, fixed


def check_steps(raw: np.ndarray) -> list[int]:
    """The steps to replay: evenly spaced ones from first to last, and both sides of every raw_success flip."""
    spaced = np.linspace(0, len(raw) - 1, N_SPACED).round().astype(int)
    flips = np.flatnonzero(raw[1:] != raw[:-1])  # raw changes between steps i and i + 1
    return sorted({int(t) for t in (*spaced, *flips, *(flips + 1))})


def load_episode(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(state, raw_success). A state read that failed leaves no row, which would shift every later one."""
    with np.load(path) as z:
        state, raw = z["state"], z["raw_success"]
    if state.ndim != 2 or not len(raw) or len(state) != len(raw):
        raise SystemExit(f"{path}: {len(state)} states for {len(raw)} raw_success values; need one per step")
    return state, raw


def build_env(row: dict):
    """The scenario's environment, from the same task file LeRobot loaded, built without any rendering."""
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs.env_wrapper import ControlEnv

    task = benchmark.get_benchmark_dict()[row["suite"]]().get_task(row["task_index"])
    # That LeRobot logs exactly task.name is UNVERIFIED (CLUSTER CHECK T5/5.3).
    if task.name != row["task_name"]:
        raise SystemExit(f"{row['suite']} index {row['task_index']} is {task.name!r} in this install, but the "
                         f"log ran {row['task_name']!r} there: not the LIBERO-plus that wrote the log")
    np.random.seed(0)  # so a rerun places fixtures alike, if placement uses the global generator (UNVERIFIED)
    return ControlEnv(bddl_file_name=os.path.join(get_libero_path("bddl_files"), task.problem_folder,
                                                  task.bddl_file),
                      has_offscreen_renderer=False, use_camera_obs=False)


def map_scene(env, key: str, state: np.ndarray) -> tuple[dict, list[str]]:
    """(state width, goal and goal objects with their columns, fixtures in the goal) for one built scenario."""
    env.reset()
    width = len(env.get_sim_state())
    if state.shape[1] != width:
        raise SystemExit(f"{key}: the logged state has {state.shape[1]} columns and this model's has {width}")
    problem = env.env.parsed_problem
    movable, fixtures = goal_objects(problem)
    table_top = float(env.env.workspace_offset[2])
    objects = []
    for name in movable:
        joints = env.env.objects_dict[name].joints
        address = env.sim.model.get_joint_qpos_addr(joints[-1]) if joints else None
        if not (isinstance(address, tuple) and address[1] - address[0] == 7):
            raise SystemExit(f"{key}: goal object {name} has no free joint, and it is not a fixture")
        column = 1 + int(address[0])  # the state is time, then qpos, then qvel
        start = state[0, column + 2]
        if not start >= table_top - START_BELOW_M:
            raise SystemExit(f"{key}: goal object {name} starts more than 5 cm below its table top of "
                             f"{table_top:.3f} m (it is at {start:.3f} m after the first step): the table height "
                             "or the body origin is not what D-12 assumes")
        objects.append({"name": name, "column": column, "table_top": table_top})
    return {"state_width": width, "goal": problem["goal_state"], "objects": objects}, fixtures


def replay(env, key: str, objects: list[dict], state: np.ndarray, raw: np.ndarray,
           steps: list[int]) -> tuple[list[int], float]:
    """Loads logged states into the simulator. Stops on a position that differs from the mapped columns; returns
    (steps where the goal differs from raw_success, largest position error in metres).
    """
    wrong, worst = [], 0.0
    for t in steps:
        env.set_init_state(state[t].astype(np.float64))
        for o in objects:
            column = o["column"]
            position = env.sim.data.body_xpos[env.env.obj_body_id[o["name"]]]
            error = float(np.linalg.norm(position - state[t, column:column + 3]))
            if not error <= POSITION_TOL_M:  # also stops on nan
                raise SystemExit(f"{key} step {t}: position mismatch for {o['name']}: the simulator has it "
                                 f"{error * 1000:.3f} mm from columns {column} to {column + 2}")
            worst = max(worst, error)
        if bool(env.check_success()) != bool(raw[t]):
            wrong.append(t)
    return wrong, worst


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", type=Path, help="a finished rollout directory; every episodes.jsonl under it is read")
    ap.add_argument("--out", type=Path, required=True, help="the map file to write; must not exist")
    args = ap.parse_args(argv)
    if args.out.exists():
        raise SystemExit(f"{args.out} exists: a map is never overwritten; choose another --out")

    valid, reasons, n_invalid = valid_rows(args.logs)
    print(invalid_line(n_invalid, reasons))
    if not valid:
        raise SystemExit(f"no valid episode under {args.logs}: nothing to map")
    valid.sort(key=lambda v: (v[1]["suite"], v[1]["task_index"]))

    rows, seconds, tops = [], [], set()
    checked = agreed = true_checked = true_agreed = positions = no_object = 0
    worst = 0.0
    for i, (_, row, path) in enumerate(valid, 1):
        key = f"{row['suite']} task_index {row['task_index']}"
        print(f"[{i}/{len(valid)}] {key} {row['task_name']}", flush=True)  # names the scenario a traceback is from
        started = time.monotonic()
        state, raw = load_episode(path)
        env = build_env(row)
        scene, fixtures = map_scene(env, key, state)
        steps = check_steps(raw)
        wrong, error = replay(env, key, scene["objects"], state, raw, steps)
        env.close()
        seconds.append(time.monotonic() - started)

        rows.append({k: row[k] for k in ("suite", "task_index", "task_name")} | scene)
        tops.update(o["table_top"] for o in scene["objects"])
        no_object += not scene["objects"]
        positions += len(steps) * len(scene["objects"])
        worst = max(worst, error)
        checked += len(steps)
        agreed += len(steps) - len(wrong)
        true_checked += int(raw[steps].sum())
        true_agreed += int(raw[steps].sum()) - int(raw[wrong].sum())
        for t in wrong:
            print(f"  goal disagrees: {key} step {t}: logged {bool(raw[t])}, replayed {not raw[t]}")
        found = ", ".join(f"{o['name']} (column {o['column']})" for o in scene["objects"]) or "none"
        print(f"  objects: {found}; fixtures in goal: {', '.join(fixtures) or 'none'}; state width "
              f"{scene['state_width']}; goal agrees {len(steps) - len(wrong)}/{len(steps)}; {seconds[-1]:.1f} s",
              flush=True)

    print(f"replayed {positions} positions, all within 0.1 mm of the mapped columns "
          f"(largest difference {worst * 1000:.4f} mm)")
    print(f"goal agrees with raw_success on {agreed}/{checked} checked states "
          f"(of those logged true: {true_agreed}/{true_checked})")
    print(f"scenarios whose goal names no movable object: {no_object}")
    print(f"table tops read, m: {', '.join(f'{top:.3f}' for top in sorted(tops)) or 'none'}")
    if 100 * agreed < MIN_AGREEMENT_PERCENT * checked:
        raise SystemExit(f"FAIL: the goal agrees with raw_success on only {agreed}/{checked} checked states, under "
                         f"{MIN_AGREEMENT_PERCENT}%: no map written")

    # Written whole under another name first, so that the name asked for only ever holds a complete, passing map.
    args.out.parent.mkdir(parents=True, exist_ok=True)
    partial = args.out.with_name(args.out.name + ".partial")
    partial.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(partial, args.out)
    print(f"mapped {len(rows)} of {len(valid)} scenarios; {np.mean(seconds):.1f} s per scenario "
          f"(slowest {max(seconds):.1f} s); wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
