"""T10/10.1: scripts/hpc/map_starts.py records every logged scenario's movable objects, arm joint columns and
the arm pose after the environment's reset and after the stored state is loaded.

The fakes extend those of tests/test_t5_map.py (FakeSim, FakeControlEnv and their stated sources). What is
added:

* LeRobot: `get_task_init_states(task_suite, i, is_libero_plus)` and the reset order seed, reset,
  set_init_state, with one reset right after the env is built: read in the clone of LeRobot at c52d6050
  (`sim/integrations/libero.py`). That the cluster's e581c1d has the same is UNVERIFIED (its line numbers
  for the task file, the build and the load match the user's read of 2026-12-26).
* LIBERO-plus: ControlEnv takes a `_view_..._initstate_N` file name and builds the base file with another
  robot (user's read, PROGRESS T5/5.1); it sets the arm pose in reset() and loading a state overwrites it
  (LIBERO-plus issue 82). UNVERIFIED: that the pose follows from N, as here, and the file name of any real
  variant.
* robosuite, all UNVERIFIED (from memory): `env.env.robots[0].robot_joints` names the arm's joints alone;
  reset adds noise drawn from numpy's global generator; a hard reset builds a new sim object;
  `sim.set_state_from_flattened` sets time, qpos and qvel and `sim.forward` then places the bodies;
  `sim.data.qpos` is the joint positions; `env.env.robots[0].eef_site_id` is the gripper's grip site, whose pose
  is `sim.data.site_xpos[id]` and `sim.data.site_xmat[id]`.
* The fake's kinematics are invented. Only this matters: the grip site's pose depends on the angles of the joints
  between the base and the hand (the seven of the arm) and of no other, and the last one (the wrist roll) turns
  the site without moving it. That the real Panda is so is from memory and UNVERIFIED.
* `env.seed` as in T9's settle_check.py, which ran on the cluster; that it seeds numpy's global generator is
  UNVERIFIED.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder
from test_t5_map import FakeControlEnv, FakeSim, adr, libero, name_of, sizes, states  # noqa: F401 - a fixture

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "hpc" / "map_starts.py"
spec = importlib.util.spec_from_file_location("map_starts", SCRIPT)
map_starts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(map_starts)

ARM = [f"robot0_joint{i}" for i in range(1, 8)]
# The arm is deliberately not first: moka 0..6, arm 7..13, gripper 14 and 15, ketchup 16..22, knob 23.
JOINTS = ([("moka_pot_1_joint0", "free")] + [(j, "hinge") for j in ARM]
          + [(f"gripper0_finger_joint{i}", "hinge") for i in (1, 2)]
          + [("ketchup_1_joint0", "free"), ("flat_stove_1_knob", "hinge")])
GOAL = [["On", "moka_pot_1", "flat_stove_1_cook_region"], ["Turnon", "flat_stove_1"]]
MOKA_COL, ARM_COLS, KETCHUP_COL, WIDTH = 1, list(range(8, 15)), 17, 47
BASE_POSE = np.array([0.0, -0.16, 0.0, -2.4, 0.0, 2.2, 0.8])
NOISE = 0.02


def pose_for(initstate: int) -> np.ndarray:
    return BASE_POSE + 0.001 * initstate + 0.01 * np.arange(7)


def scene(**extra) -> dict:
    sc = {"joints": list(JOINTS), "objects": ["moka_pot_1", "ketchup_1"], "fixtures": ["flat_stove_1"],
          "goal": GOAL, "table": 0.9, "robot_joints": list(ARM)}
    return sc | extra


def turn(axis: int, angle: float) -> np.ndarray:
    k = np.eye(3)[axis]
    cross = np.array([[0.0, -k[2], k[1]], [k[2], 0.0, -k[0]], [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


class StartSim(FakeSim):
    def __init__(self, sc):
        super().__init__(sc)
        self.data.qpos = self.qpos  # the same array, which is only ever written in place
        self.data.site_xpos, self.data.site_xmat = np.zeros((2, 3)), np.zeros((2, 9))  # site 0 is not the gripper

    def forward(self):
        super().forward()
        rotation, position = np.eye(3), np.zeros(3)
        for i, joint in enumerate(ARM + self.sc.get("also_moves_gripper", [])):
            rotation = rotation @ turn((2, 1)[i % 2], self.qpos[adr(self.sc, joint)])
            position = position + rotation @ np.array([0.0, 0.0, 0.1])  # along joint 7's axis after joint 7
        self.data.site_xpos[1], self.data.site_xmat[1] = position, rotation.ravel()

    def set_state_from_flattened(self, state):
        nq, nv = sizes(self.sc)
        assert state.shape == (1 + nq + nv,)
        self.time, self.qpos[:], self.qvel[:] = state[0], state[1:1 + nq], state[1 + nq:]


class StartEnv(FakeControlEnv):
    calls: list = []

    def __init__(self, bddl_file_name, **kwargs):
        super().__init__(bddl_file_name, **kwargs)
        initstate = re.search(r"_initstate_(\d+)", bddl_file_name)
        self.pose = pose_for(int(initstate.group(1))) if initstate else BASE_POSE
        self.env.sim = StartSim(self.sc)
        self.env.robots = [types.SimpleNamespace(robot_joints=list(self.sc["robot_joints"]), eef_site_id=1)]
        self.calls.append("build")

    def seed(self, seed):
        self.calls.append(f"seed {seed}")
        np.random.seed(seed)

    def reset(self):
        self.calls.append("reset")
        self.env.sim = StartSim(self.sc)
        noisy = self.pose + np.random.normal(0.0, NOISE, 7)
        for joint, angle in zip(ARM, noisy, strict=True):
            self.sim.qpos[adr(self.sc, joint)] = angle

    def set_init_state(self, state):
        self.calls.append("set_init_state")
        kept = [self.sim.qpos[adr(self.sc, j)] for j in ARM]
        super().set_init_state(state)
        if self.sc.get("load_keeps_arm"):
            for joint, angle in zip(ARM, kept, strict=True):
                self.sim.qpos[adr(self.sc, joint)] = angle


def fake_module(monkeypatch, name, **attrs):
    m = types.ModuleType(name)
    m.__dict__.update(attrs)
    monkeypatch.setitem(sys.modules, name, m)


@pytest.fixture
def world(libero, monkeypatch):  # noqa: F811 - the imported fixture
    """Fake LIBERO-plus, LeRobot and MuJoCo. `add` puts one task in libero_10 with its stored start states."""
    stored, StartEnv.calls = {}, []
    wrapper = sys.modules["libero.libero.envs.env_wrapper"]
    monkeypatch.setattr(wrapper, "ControlEnv", StartEnv)
    bench = sys.modules["libero.libero.benchmark"]

    def get_task_init_states(task_suite, i, is_libero_plus=False):
        assert is_libero_plus and task_suite.get_task(i)
        return stored[i]

    monkeypatch.setitem(sys.modules, "lerobot.envs.libero", None)  # ImportError, as at LeRobot's HEAD
    fake_module(monkeypatch, "lerobot.sim.integrations.libero", get_task_init_states=get_task_init_states)
    fake_module(monkeypatch, "mujoco", __version__="3.8.1")

    def add(index, sc, n_states=3, name=None, bddl_file=None):
        libero.add(index, sc, name)
        if bddl_file:
            bench.get_benchmark_dict()["libero_10"]().get_task(index).bddl_file = bddl_file
            FakeControlEnv.scenes[f"/root/bddl_files/libero_10/{bddl_file}"] = sc
        stored[index] = states(sc, n_states, seed=100 + index).astype(np.float64)
        return stored[index]

    return types.SimpleNamespace(add=add, stored=stored, monkeypatch=monkeypatch)


def write_log(root, episodes):
    rec = EpisodeRecorder(root, {})
    for ep in episodes:
        meta = {"suite": "libero_10", "task_index": ep["index"], "task_name": ep.get("name", name_of(ep["index"])),
                "init_state_id": ep.get("init", 0)}
        if ep.get("eval_seed", 1000) is not None:
            meta["eval_seed"] = ep.get("eval_seed", 1000)
        rec.start(meta, success_at_reset=ep.get("solved_at_reset", False), state0=None)
        for t, flag in enumerate(ep["raw"]):
            rec.add_step(np.zeros(7), ep["state"][t], flag)
        rec.finish()
    return root


def episode(index, sc, n_steps=5, at_goal=(), **more):
    return {"index": index, "state": states(sc, n_steps, seed=index, at_goal=at_goal),
            "raw": [t in at_goal for t in range(n_steps)]} | more


def run(tmp_path, episodes, log_name="log", out_name="starts.jsonl"):
    log = write_log(tmp_path / log_name, episodes)
    out = tmp_path / "maps" / out_name
    before = {p: p.read_bytes() for p in log.rglob("*") if p.is_file()}
    try:
        assert map_starts.main([str(log), "--out", str(out)]) == 0
    finally:
        assert {p: p.read_bytes() for p in log.rglob("*") if p.is_file()} == before  # the log is only read
    return [json.loads(line) for line in out.read_text().splitlines()]


def stops(tmp_path, episodes, match, error=SystemExit):
    with pytest.raises(error, match=match):
        run(tmp_path, episodes)
    assert not (tmp_path / "maps" / "starts.jsonl").exists()


def seeded_noise(seed):
    return np.random.RandomState(seed).normal(0.0, NOISE, 7)


def test_a_row_holds_every_movable_object_and_the_arm_before_and_after_the_load(tmp_path, world):
    sc = scene()
    name = "KITCHEN_SCENE3_turn_on_the_stove_view_0_0_100_0_0_initstate_41"
    stored = world.add(438, sc, name=name, bddl_file="turn_on_the_stove_view_0_0_100_0_0_initstate_41.bddl")

    (row,) = run(tmp_path, [episode(438, sc, name=name, init=2)])

    after_reset, after_load = row.pop("arm_after_reset"), row.pop("arm_after_load")
    # The pose ControlEnv took from the file name, with the noise of a reset seeded with the row's eval_seed.
    assert after_reset == pytest.approx(pose_for(41) + seeded_noise(1000), abs=1e-12)
    assert after_load == pytest.approx(stored[2, 8:15], abs=1e-12)  # the third stored state: init_state_id 2
    assert row == {
        "suite": "libero_10", "task_index": 438, "task_name": name, "init_state_id": 2, "reset_seed": 1000,
        "state_width": WIDTH, "mujoco_version": "3.8.1",
        "objects": [{"name": "moka_pot_1", "column": MOKA_COL, "table_top": 0.9, "in_goal": True,
                     "stored_position": stored[2, 1:4].tolist()},
                    {"name": "ketchup_1", "column": KETCHUP_COL, "table_top": 0.9, "in_goal": False,
                     "stored_position": stored[2, 17:20].tolist()}],
        "not_free": [], "arm_joints": ARM, "arm_columns": ARM_COLS}


def test_the_reset_is_made_in_lerobots_order_before_any_load(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    run(tmp_path, [episode(7, sc, eval_seed=1234)])
    assert StartEnv.calls[:5] == ["build", "reset", "seed 1234", "reset", "set_init_state"]


@pytest.mark.parametrize("keeps", [False, True])
def test_the_pose_after_the_load_is_what_the_load_left(tmp_path, world, keeps):
    sc = scene(load_keeps_arm=keeps)
    stored = world.add(7, sc)

    (row,) = run(tmp_path, [episode(7, sc, init=1)])

    reset_pose = BASE_POSE + seeded_noise(1000)
    assert row["arm_after_reset"] == pytest.approx(reset_pose, abs=1e-12)
    assert row["arm_after_load"] == pytest.approx(reset_pose if keeps else stored[1, 8:15], abs=1e-12)
    assert not np.allclose(reset_pose, stored[1, 8:15], atol=0.1)  # so that the two cases differ


@pytest.mark.parametrize("init", [0, 1, 2])
def test_init_state_id_chooses_the_stored_state_of_that_scenario(tmp_path, world, init):
    sc = scene()
    first, second = world.add(100, sc), world.add(438, sc)

    rows = run(tmp_path, [episode(438, sc, init=init), episode(100, sc, init=2 - init)])

    assert [r["task_index"] for r in rows] == [100, 438]
    assert rows[1]["objects"][1]["stored_position"] == second[init, 17:20].tolist()
    assert rows[0]["objects"][1]["stored_position"] == first[2 - init, 17:20].tolist()


def test_an_older_lerobot_module_path_is_used_when_it_is_the_one(tmp_path, world):
    sc = scene()
    stored = world.add(7, sc)
    world.monkeypatch.setitem(sys.modules, "lerobot.envs.libero",
                              sys.modules["lerobot.sim.integrations.libero"])
    world.monkeypatch.setitem(sys.modules, "lerobot.sim.integrations.libero", None)
    (row,) = run(tmp_path, [episode(7, sc)])
    assert row["arm_after_load"] == pytest.approx(stored[0, 8:15], abs=1e-12)


def test_no_lerobot_loader_stops_before_anything_is_built(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    world.monkeypatch.setitem(sys.modules, "lerobot.sim.integrations.libero", None)
    stops(tmp_path, [episode(7, sc)], "get_task_init_states")
    assert StartEnv.calls == []


def shift_objects(world, shift):
    real = map_starts.map_objects.free_column

    def shifted(env, name):
        column = real(env, name)
        return column + shift if name == "ketchup_1" else column

    world.monkeypatch.setattr(map_starts.map_objects, "free_column", shifted)


@pytest.mark.parametrize("shift", [-1, 1])
def test_an_object_column_off_by_one_stops(tmp_path, world, shift):
    sc = scene()
    world.add(7, sc)
    shift_objects(world, shift)  # ketchup is in no goal, so only this script maps it
    stops(tmp_path, [episode(7, sc)], "position mismatch for ketchup_1")


def arm_env(sc):
    FakeControlEnv.scenes["f"] = sc
    env = StartEnv("f")
    env.reset()
    return env


def test_the_arm_check_nudges_every_state_column_and_finds_the_seven(world):
    sc = scene()
    logged = states(sc, 2, seed=1).astype(np.float64)
    assert map_starts.check_arm(arm_env(sc), "k", ARM_COLS, logged[0]) == WIDTH
    assert map_starts.check_arm(arm_env(sc), "k", ARM_COLS[::-1], logged[1]) == WIDTH  # the set, not the order


def test_the_fakes_wrist_roll_turns_the_gripper_without_moving_it(world):
    sc = scene()
    env = arm_env(sc)
    env.sim.forward()
    position, rotation = env.sim.data.site_xpos[1].copy(), env.sim.data.site_xmat[1].copy()
    env.sim.qpos[adr(sc, ARM[6])] += 0.1
    env.sim.forward()
    assert env.sim.data.site_xpos[1] == pytest.approx(position, abs=1e-12)  # so a check of position alone fails
    assert np.abs(env.sim.data.site_xmat[1] - rotation).max() > 0.01


@pytest.mark.parametrize("columns", [
    list(range(1, 8)),  # the moka pot's: the arm taken to be first
    list(range(15, 22)),  # the two gripper fingers and five of the ketchup's
    list(range(17, 24)),  # the ketchup's
    list(range(14, 21)),  # the last arm joint, the fingers, four of the ketchup's
    list(range(0, 7)),  # time and the moka pot's
    [c - 1 for c in ARM_COLS],
    [c + 1 for c in ARM_COLS],
    ARM_COLS[:5] + [15, 16],  # the gripper fingers for the last two arm joints
    ARM_COLS[:6] + [ARM_COLS[0]],  # one column twice
    ARM_COLS[:6],
    ARM_COLS + [15],
])
def test_columns_that_are_not_those_that_move_the_gripper_stop(world, columns):
    sc = scene()
    logged = states(sc, 1, seed=1).astype(np.float64)
    with pytest.raises(SystemExit, match="k: arm column mismatch"):
        map_starts.check_arm(arm_env(sc), "k", columns, logged[0])


@pytest.mark.parametrize("addresses", [
    [0, 1, 2, 3, 4, 5, 6],
    [14, 15, 16, 17, 18, 19, 20],  # the gripper fingers and the ketchup
    [7, 8, 9, 10, 11, 14, 15],
    [7, 8, 9, 10, 11, 12, 23],  # the stove knob
])
def test_a_model_that_gives_wrong_addresses_for_the_arm_joints_stops(tmp_path, world, addresses):
    sc = scene()
    world.add(7, sc)
    real = StartSim.get_joint_qpos_addr
    wrong = dict(zip(ARM, addresses, strict=True))
    world.monkeypatch.setattr(StartSim, "get_joint_qpos_addr",
                              lambda self, joint: wrong[joint] if joint in wrong else real(self, joint))
    stops(tmp_path, [episode(7, sc)], "arm column mismatch")


@pytest.mark.parametrize("joints", [
    ARM[:5] + ["gripper0_finger_joint1", "gripper0_finger_joint2"],
    ARM[:6] + ["flat_stove_1_knob"],
    ARM[:6] + [ARM[0]],
])
def test_seven_names_that_are_not_the_arm_stop(tmp_path, world, joints):
    sc = scene(robot_joints=joints)
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc)], "arm column mismatch")


def test_an_eighth_joint_that_moves_the_gripper_stops(tmp_path, world):
    sc = scene(also_moves_gripper=["flat_stove_1_knob"])
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc)], "arm column mismatch")


def test_a_load_that_does_not_move_the_arm_cannot_prove_it(world):
    sc = scene()
    env = arm_env(sc)

    class Stuck(StartSim):
        def set_state_from_flattened(self, state):
            pass

    env.env.sim = Stuck(sc)
    with pytest.raises(SystemExit, match=r"arm column mismatch.*columns \[\]"):
        map_starts.check_arm(env, "k", ARM_COLS, states(sc, 1, seed=1).astype(np.float64)[0])


def test_a_non_finite_gripper_pose_stops(world):
    sc = scene()
    env = arm_env(sc)

    class Lost(StartSim):
        def forward(self):
            super().forward()
            self.data.site_xpos[1] = np.nan

    env.env.sim = Lost(sc)
    with pytest.raises(SystemExit, match="k: non-finite gripper pose"):
        map_starts.check_arm(env, "k", ARM_COLS, states(sc, 1, seed=1).astype(np.float64)[0])


def test_the_arm_check_leaves_the_simulator_as_it_found_it(world):
    sc = scene()
    env = arm_env(sc)
    env.sim.forward()
    before, pose = env.get_sim_state().copy(), env.sim.data.site_xpos[1].copy()
    map_starts.check_arm(env, "k", ARM_COLS, states(sc, 1, seed=1).astype(np.float64)[0])
    assert np.array_equal(env.get_sim_state(), before) and np.array_equal(env.sim.data.site_xpos[1], pose)


def test_an_object_misplaced_only_on_the_stored_state_stops(tmp_path, world):
    sc = scene()
    stored = world.add(7, sc)
    nq, _ = sizes(sc)
    real = StartSim.forward

    def forward(self):
        real(self)
        if np.array_equal(self.qpos, stored[1, 1:1 + nq]):
            self.data.body_xpos[self.body_ids["ketchup_1"], 0] += 2e-4

    world.monkeypatch.setattr(StartSim, "forward", forward)
    stops(tmp_path, [episode(7, sc, init=1)], r"\(stored state\) step 0: position mismatch for ketchup_1")


@pytest.mark.parametrize("joints", [ARM[:6], ARM + ["gripper0_finger_joint1"]])
def test_an_arm_that_is_not_seven_joints_stops(tmp_path, world, joints):
    sc = scene(robot_joints=joints)
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc)], f"{len(joints)} arm joints")


def test_an_arm_joint_the_model_does_not_have_stops(tmp_path, world):
    sc = scene(robot_joints=ARM[:6] + ["robot0_joint9"])
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc)], "robot0_joint9", KeyError)  # the fake's lookup; that robosuite's raises is UNVERIFIED


def test_an_arm_joint_that_is_a_free_joint_stops(tmp_path, world):
    sc = scene(robot_joints=ARM[:6] + ["ketchup_1_joint0"])
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc)], "ketchup_1_joint0 is not a single-angle joint")


@pytest.mark.parametrize("init", [3, -1])
def test_an_init_state_id_with_no_stored_state_stops(tmp_path, world, init):
    sc = scene()
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc, init=init)], f"init_state_id {init}.*3 stored")


def test_a_stored_state_of_another_width_stops(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    world.stored[7] = world.stored[7][:, :-1]
    stops(tmp_path, [episode(7, sc)], f"stored start state has {WIDTH - 1} values.*{WIDTH}")


def test_a_logged_state_of_another_width_stops(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    ep = episode(7, sc)
    ep["state"] = ep["state"][:, :-1]
    stops(tmp_path, [ep], f"{WIDTH - 1} columns.*{WIDTH}")


@pytest.mark.parametrize("column", [8, KETCHUP_COL + 2, WIDTH - 1])
def test_a_non_finite_stored_value_stops(tmp_path, world, column):
    sc = scene()
    world.add(7, sc)
    world.stored[7][0, column] = np.nan
    stops(tmp_path, [episode(7, sc)], "non-finite")


def test_a_non_finite_pose_after_the_reset_stops(tmp_path, world):
    sc = scene()
    world.add(7, sc, name="x", bddl_file="x_view_initstate_1.bddl")
    world.monkeypatch.setattr(sys.modules[__name__], "pose_for", lambda n: np.full(7, np.inf))
    stops(tmp_path, [episode(7, sc, name="x")], "non-finite")


def test_a_row_without_an_eval_seed_stops(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc, eval_seed=None)], "no eval_seed")


def test_an_object_without_a_free_joint_that_no_goal_names_is_listed_and_counted(tmp_path, world, capsys):
    sc = scene()
    sc["joints"] = [("ketchup_1_joint0", "hinge") if n == "ketchup_1_joint0" else (n, k) for n, k in sc["joints"]]
    world.add(7, sc)

    (row,) = run(tmp_path, [episode(7, sc)])

    assert [o["name"] for o in row["objects"]] == ["moka_pot_1"] and row["not_free"] == ["ketchup_1"]
    out = capsys.readouterr().out
    assert "without a free joint, left out: 1 (ketchup_1 in 1 scenario)" in out


def test_a_scene_with_no_movable_object_has_a_row_and_is_counted(tmp_path, world, capsys):
    sc = scene(objects=[], goal=[["Turnon", "flat_stove_1"]])
    world.add(7, sc)

    (row,) = run(tmp_path, [episode(7, sc)])

    assert row["objects"] == [] and row["arm_columns"] == ARM_COLS
    assert "scenarios with no movable object: 1" in capsys.readouterr().out


def test_no_position_pose_or_start_rule_is_printed(tmp_path, world, capsys):
    sc = scene()
    stored = world.add(7, sc, n_states=1)
    logged = states(sc, 30, seed=7)
    logged[:, KETCHUP_COL + 2] = 1.7321  # in the air, to be recorded by nobody's eye
    logged[20:, KETCHUP_COL + 2] = 0.1234
    ep = {"index": 7, "state": logged, "raw": [False] * 30}

    (row,) = run(tmp_path, [ep])

    out = capsys.readouterr().out
    hidden = [1.7321, 0.1234, 0.9, *stored[0, 1:4], *stored[0, 17:20], *row["arm_after_reset"],
              *row["arm_after_load"]]
    printed = [float(x) for x in re.findall(r"-?\d+\.\d+", out)]
    telling = [v for v in hidden if abs(v) > 0.05]  # a value near 0 cannot be told from a printed difference of 0
    assert len(telling) > 12
    for value in telling:
        assert not any(abs(p - value) < 6e-4 for p in printed), f"{value} is printed:\n{out}"
    assert not re.search(r"drop|air|moved|off at|fell|off its table|nearest", out, re.IGNORECASE)
    assert "off_at_start" not in row["objects"][0]


def test_the_goal_must_agree_with_the_log_on_99_percent_of_the_replayed_states(tmp_path, world, capsys):
    sc = scene()
    world.add(7, sc)
    ep = episode(7, sc)
    ep["raw"] = [True] + ep["raw"][1:]  # step 0 logged true, though the state is not at the goal
    stops(tmp_path, [ep], "agrees with raw_success on only 4/5")
    assert "goal disagrees: libero_10 task_index 7 step 0" in capsys.readouterr().out


def test_counts_of_checked_states_invalid_rows_and_the_version(tmp_path, world, capsys):
    sc = scene()
    world.add(7, sc)
    world.add(8, sc)

    rows = run(tmp_path, [episode(7, sc), episode(8, sc, solved_at_reset=True)])

    out = capsys.readouterr().out
    assert [r["task_index"] for r in rows] == [7]
    assert "invalid episodes, excluded: 1" in out and "MuJoCo 3.8.1" in out
    assert "replayed 10 positions of logged states and 2 of stored states" in out  # 5 states and 1, 2 objects each
    assert (f"arm columns proven in 1 of 1 scenarios ({WIDTH} state columns nudged): in each, exactly the seven "
            "of the joints by name move the gripper") in out
    assert "mapped 1 of 1 scenarios" in out
    assert not (tmp_path / "maps" / "starts.jsonl.partial").exists()


def test_an_existing_output_stops_before_anything_is_built(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "starts.jsonl").write_text("kept")
    with pytest.raises(SystemExit, match="exists"):
        run(tmp_path, [episode(7, sc)])
    assert (tmp_path / "maps" / "starts.jsonl").read_text() == "kept" and StartEnv.calls == []


def test_no_valid_episode_stops(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    stops(tmp_path, [episode(7, sc, solved_at_reset=True)], "no valid episode")


def test_another_task_name_at_the_index_stops_and_leaves_no_map(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    world.add(8, sc)
    stops(tmp_path, [episode(7, sc), episode(8, sc, name="another_task")], "not the LIBERO-plus")


def test_a_scenario_that_cannot_be_built_leaves_no_map(tmp_path, world):
    sc = scene()
    world.add(7, sc)
    world.add(8, sc)
    del FakeControlEnv.scenes["/root/bddl_files/libero_10/file_of_8.bddl"]
    stops(tmp_path, [episode(7, sc), episode(8, sc)], "does not exist", AssertionError)
