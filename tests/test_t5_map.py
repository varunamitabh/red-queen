"""T5/5.2 and 5.2b: scripts/hpc/map_objects.py maps goal object names to state columns, proves the map by replay and
lists the goal objects that are off their table at the start.

The fake `libero` below is a stand-in for LIBERO-plus 4976dc3. Where each of its behaviours comes from:

* the real task names follow <SCENE>_<words>_<suffix> (redqueen/language.py, which analyze_monitor.py has applied to
  every valid episode of e1_full): base_task reads the fake's names the same way;
* user's source read, 2026-12-26 (T5/5.1): LeRobot builds the task file path from get_libero_path("bddl_files"),
  task.problem_folder and task.bddl_file of the suite's task at the 0-based index; ControlEnv takes
  bddl_file_name, has_offscreen_renderer and use_camera_obs, asserts the file exists, and has .env, .sim,
  reset(), check_success(), get_sim_state() (time, qpos, qvel) and set_init_state() (set state, forward);
  sim.model.get_joint_qpos_addr gives (start, end) for a free joint and an int for a hinge;
  env.parsed_problem has the keys goal_state, objects, fixtures, regions, obj_of_interest and problem_name,
  goal_state is iterated as lists of 2 or 3 items, and objects and fixtures were seen only as .items() with a list
  of values per key; env.obj_body_id and sim.data.body_xpos give an object's position; an object's free joint is
  obj.joints[-1]; env.workspace_offset exists, with third values 0.90, 0.867 and 0.41.
* our own code and reads: state[t] is get_sim_state() as redqueen/lerobot_hooks.py reads it right after LeRobot's
  step, in which raw_success[t] was judged (user's read of the installed step, 2026-12-22); the module
  libero.libero.benchmark imports on the cluster (redqueen/language.py has run there).
* observed: the user's runs of 2026-12-27 (T5/5.3, the script before 5.2b: all 16 scenarios of e1_prove, then
  e1_full up to its stop at scenario 410 of 663) got through these on the scenarios they reached:
  - the calls get_benchmark_dict()[suite]() and get_task(i), and the places get_libero_path (libero.libero) and
    ControlEnv (libero.libero.envs.env_wrapper) are imported from;
  - get_task(i).name is exactly the string the log holds as task_name;
  - a no-render ControlEnv can be built, and close() exists;
  - parsed_problem's objects and fixtures are {category: [instance names]}, a table that a goal's region is on being
    among the fixtures; env.objects_dict and env.obj_body_id are keyed by those names;
  - a region's name is the name of the object or fixture it is on, then "_", then more;
  - the body in obj_body_id is the one the object's free joint moves: every replayed position was within 0.1 mm of
    the joint's first three qpos values.
* UNVERIFIED, still open:
  - get_joint_qpos_addr returns numpy integers (from memory);
  - fixtures have no free joint, so where they stand is not in the state (from memory; nothing the script maps
    depends on it);
  - this build orders the joints as the environment that wrote the log did (the position check cannot see a
    difference; only the goal agreement can);
  - check_success() after set_init_state() judges the goal on the loaded state alone;
  - 0.41 is the top surface of the living room table (the read did not show that this offset is the surface);
  - placement draws from numpy's global generator (from memory).

The goal predicates themselves are invented: only that they are computed from the state matters here.
"""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder

SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "hpc" / "map_objects.py"
spec = importlib.util.spec_from_file_location("map_objects", SCRIPT)
map_objects = importlib.util.module_from_spec(spec)
spec.loader.exec_module(map_objects)

KITCHEN, LIVING = 0.9, 0.41
REGION = (0.3, -0.2)  # where the fake's regions are, in x and y
ROBOT = [(f"robot0_joint{i}", "hinge") for i in range(9)]
POTS_GOAL = [["On", "moka_pot_1", "flat_stove_1_cook_region"], ["On", "moka_pot_2", "flat_stove_1_cook_region"],
             ["Turnon", "flat_stove_1"]]


def scene(objects=("moka_pot_1", "moka_pot_2"), goal=None, table=KITCHEN, fixtures=("flat_stove_1",),
          hinged=()):
    """A scene: robot joints, one free joint per object in the order given, then the stove knob."""
    joints = ROBOT + [(f"{n}_joint0", "hinge" if n in hinged else "free") for n in objects]
    return {"joints": joints + [("flat_stove_1_knob", "hinge")], "objects": list(objects),
            "fixtures": list(fixtures), "goal": POTS_GOAL if goal is None else goal, "table": table}


def adr(sc, joint):
    """qpos address of a joint, counted the way MuJoCo lays joints out."""
    at = 0
    for name, kind in sc["joints"]:
        if name == joint:
            return at
        at += 7 if kind == "free" else 1
    raise KeyError(joint)


def sizes(sc):
    kinds = [kind for _, kind in sc["joints"]]
    return (sum(7 if k == "free" else 1 for k in kinds), sum(6 if k == "free" else 1 for k in kinds))


class FakeSim:
    def __init__(self, sc):
        self.sc = sc
        nq, nv = sizes(sc)
        self.time, self.qpos, self.qvel = 0.0, np.zeros(nq), np.zeros(nv)
        self.body_ids = {n: i + 1 for i, n in enumerate(sc["objects"])}  # body 0 is the world
        self.data = types.SimpleNamespace(body_xpos=np.zeros((len(sc["objects"]) + 1, 3)))
        self.model = types.SimpleNamespace(get_joint_qpos_addr=self.get_joint_qpos_addr)

    def get_joint_qpos_addr(self, joint):
        start = np.int32(adr(self.sc, joint))  # numpy integer: UNVERIFIED, see above
        return (start, start + 7) if dict(self.sc["joints"])[joint] == "free" else start

    def forward(self):
        for name, body in self.body_ids.items():
            if dict(self.sc["joints"])[f"{name}_joint0"] == "free":
                at = adr(self.sc, f"{name}_joint0")
                self.data.body_xpos[body] = self.qpos[at:at + 3]


class FakeControlEnv:
    scenes: dict = {}
    built: list = []

    def __init__(self, bddl_file_name, **kwargs):
        assert bddl_file_name in self.scenes, f"[error] {bddl_file_name} does not exist!"
        self.sc = self.scenes[bddl_file_name]
        self.path, self.kwargs, self.closed = bddl_file_name, kwargs, False
        self.drawn = [np.random.uniform()]  # placement, from the global generator (UNVERIFIED, see above)
        self.built.append(self)
        sim = FakeSim(self.sc)
        parsed = {"goal_state": self.sc["goal"], "objects": {"thing": list(self.sc["objects"])},
                  "fixtures": {"thing": list(self.sc["fixtures"])}}
        self.env = types.SimpleNamespace(
            sim=sim, parsed_problem=parsed, obj_body_id=dict(sim.body_ids),
            workspace_offset=(0.0, 0.0, self.sc["table"]),
            objects_dict={n: types.SimpleNamespace(joints=[f"{n}_joint0"]) for n in self.sc["objects"]})

    @property
    def sim(self):
        return self.env.sim

    def reset(self):
        self.drawn.append(np.random.uniform())
        self.sim.qpos[:] = 0.0

    def set_init_state(self, state):
        nq, nv = sizes(self.sc)
        assert state.shape == (1 + nq + nv,)
        self.sim.time, self.sim.qpos[:], self.sim.qvel[:] = state[0], state[1:1 + nq], state[1 + nq:]
        self.sim.forward()

    def get_sim_state(self):
        return np.concatenate([[self.sim.time], self.sim.qpos, self.sim.qvel])

    def check_success(self):
        def holds(predicate, *args):
            if predicate == "Turnon":
                return self.sim.qpos[adr(self.sc, "flat_stove_1_knob")] > 0.5
            xy = self.sim.data.body_xpos[self.env.obj_body_id[args[0]]][:2]
            return bool(np.linalg.norm(xy - REGION) < 0.05)

        return all(holds(*clause) for clause in self.sc["goal"])

    def close(self):
        self.closed = True


@pytest.fixture
def libero(monkeypatch):
    """The fake registry: `add(index, scene)` puts one task in the suite libero_10."""
    tasks, FakeControlEnv.scenes, FakeControlEnv.built = {}, {}, []

    def module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    suite = type("Suite", (), {"get_task": lambda self, i: tasks[i]})
    bench = module("libero.libero.benchmark", get_benchmark_dict=lambda: {"libero_10": suite})
    wrapper = module("libero.libero.envs.env_wrapper", ControlEnv=FakeControlEnv)
    envs = module("libero.libero.envs", env_wrapper=wrapper)
    inner = module("libero.libero", benchmark=bench, envs=envs, get_libero_path=lambda key: f"/root/{key}")
    module("libero", libero=inner)

    def add(index, sc, name=None):
        # The file is not named after the task, as for most of the 663 scenarios.
        tasks[index] = types.SimpleNamespace(name=name or name_of(index), problem_folder="libero_10",
                                             bddl_file=f"file_of_{index}.bddl")
        FakeControlEnv.scenes[f"/root/bddl_files/libero_10/file_of_{index}.bddl"] = sc

    return types.SimpleNamespace(add=add)


def name_of(index, base="turn_on_the_stove_and_put_the_moka_pot_on_it"):
    return f"KITCHEN_SCENE3_{base}_level1_sample{index}"


def states(sc, n_steps, seed=0, at_goal=(), place=None):
    """(n_steps, width) float32 states with distinct values everywhere; objects sit on the table, away from the
    regions except at the steps in at_goal. place(t, name) may give an object's z.
    """
    rng = np.random.default_rng(seed)
    nq, nv = sizes(sc)
    out = rng.uniform(-0.9, 0.9, (n_steps, 1 + nq + nv))
    for t in range(n_steps):
        out[t, 0] = 0.05 * t
        out[t, 1 + adr(sc, "flat_stove_1_knob")] = 1.0 if t in at_goal else 0.0
        for i, name in enumerate(sc["objects"]):
            col = 1 + adr(sc, f"{name}_joint0")
            xy = REGION if t in at_goal else (-0.3 - 0.01 * i, 0.1 + 0.001 * t + 0.001 * seed)
            z = sc["table"] + 0.02 + 0.001 * i if place is None else place(t, name)
            out[t, col:col + 3] = (*xy, z)
    return out.astype(np.float32)


def write_log(root, episodes):
    """episodes: (task_index, states, raw_success, kwargs). Written by the real recorder."""
    rec = EpisodeRecorder(root, {})
    for index, st, raw, *extra in episodes:
        more = extra[0] if extra else {}
        rec.start({"suite": "libero_10", "task_index": index,
                   "task_name": more.get("task_name", name_of(index))},
                  success_at_reset=more.get("solved_at_reset", False), state0=None)
        for t, flag in enumerate(raw):
            rec.add_step(np.zeros(7), st[t] if t < len(st) else None, flag)
        rec.finish()
    return root


def run(tmp_path, episodes):
    log = write_log(tmp_path / "log", episodes)
    out = tmp_path / "maps" / "map.jsonl"
    before = {p: p.read_bytes() for p in log.rglob("*") if p.is_file()}
    try:
        assert map_objects.main([str(log), "--out", str(out)]) == 0
    finally:
        assert {p: p.read_bytes() for p in log.rglob("*") if p.is_file()} == before  # the log is only read
    return [json.loads(line) for line in out.read_text().splitlines()]


def stops(tmp_path, episodes, match):
    """The run exits with a message matching `match` and leaves nothing that looks like a map."""
    with pytest.raises(SystemExit, match=match):
        run(tmp_path, episodes)
    assert not (tmp_path / "maps" / "map.jsonl").exists()


def episode(index, sc, n_steps=5, **kwargs):
    return index, states(sc, n_steps, seed=index, **kwargs), [t in kwargs.get("at_goal", ()) for t in range(n_steps)]


def columns(row):
    return {o["name"]: o["column"] for o in row["objects"]}


def test_two_variants_of_one_base_task_get_their_own_columns(tmp_path, libero, capsys):
    plain = scene()
    # Objects Layout: one more object first. A lower table, so that the height has to come from each built scene.
    extra = scene(objects=("bowl_1", "moka_pot_1", "moka_pot_2"), table=LIVING)
    libero.add(438, plain)
    libero.add(100, extra)

    rows = run(tmp_path, [episode(438, plain, at_goal=(3, 4)), episode(100, extra)])

    assert [r["task_index"] for r in rows] == [100, 438]
    assert columns(rows[1]) == {"moka_pot_1": 10, "moka_pot_2": 17}  # 1 (time) + 9 robot joints, then 7 each
    assert columns(rows[0]) == {"moka_pot_1": 17, "moka_pot_2": 24}
    assert [r["state_width"] for r in rows] == [60, 47]
    assert [o["table_top"] for o in rows[0]["objects"]] == [0.41, 0.41]
    assert rows[1] == {"suite": "libero_10", "task_index": 438, "task_name": name_of(438), "state_width": 47,
                       "goal": POTS_GOAL,
                       "objects": [{"name": "moka_pot_1", "column": 10, "table_top": 0.9, "off_at_start": False},
                                   {"name": "moka_pot_2", "column": 17, "table_top": 0.9, "off_at_start": False}]}
    # Built from the suite's task file at the log's 0-based index, without rendering, once each, then closed.
    assert [e.path for e in FakeControlEnv.built] == [
        "/root/bddl_files/libero_10/file_of_100.bddl", "/root/bddl_files/libero_10/file_of_438.bddl"]
    assert all(e.kwargs == {"has_offscreen_renderer": False, "use_camera_obs": False} and e.closed
               for e in FakeControlEnv.built)
    out = capsys.readouterr().out
    assert "mapped 2 of 2 scenarios" in out and "s per scenario" in out
    # 5 steps each, all checked; the flip at step 3 adds none. Two of the ten have raw_success true.
    assert "goal agrees with raw_success on 10/10 checked states" in out and "logged true: 2/2" in out
    assert "20 positions" in out and "fixtures in goal: flat_stove_1" in out
    assert "table tops read, m: 0.410, 0.900" in out


@pytest.mark.parametrize("shift", [-1, 1])
def test_a_map_off_by_one_column_fails_the_position_check(libero, shift):
    sc = scene()
    FakeControlEnv.scenes["f"] = sc
    env = FakeControlEnv("f")
    st = states(sc, 3, seed=1)
    good = [{"name": "moka_pot_1", "column": 10, "table_top": 0.9},
            {"name": "moka_pot_2", "column": 17, "table_top": 0.9}]
    disagreements, worst, compared = map_objects.replay(env, "k", good, st, np.zeros(3, bool), [0, 1, 2])
    assert disagreements == [] and worst < 1e-4 and compared == 6  # 3 states, 2 objects

    bad = [good[0], {**good[1], "column": 17 + shift}]
    with pytest.raises(SystemExit, match="position mismatch.*moka_pot_2"):
        map_objects.replay(env, "k", bad, st, np.zeros(3, bool), [0, 1, 2])


def test_the_position_check_allows_a_tenth_of_a_millimetre_and_no_more(libero):
    sc = scene()
    FakeControlEnv.scenes["f"] = sc
    env = FakeControlEnv("f")
    st = states(sc, 2, seed=1)
    objects = [{"name": "moka_pot_1", "column": 10, "table_top": 0.9}]
    forward = env.sim.forward
    for off, ok in ((0.00009, True), (0.00011, False)):
        def shifted(off=off):
            forward()
            env.sim.data.body_xpos[1, 2] += off

        env.sim.forward = shifted
        if ok:
            map_objects.replay(env, "k", objects, st, np.zeros(2, bool), [0, 1])
        else:
            with pytest.raises(SystemExit, match="position mismatch"):
                map_objects.replay(env, "k", objects, st, np.zeros(2, bool), [0, 1])


@pytest.mark.parametrize("extra", [-1, 1])
def test_a_state_width_that_differs_from_the_model_stops(tmp_path, libero, extra):
    sc = scene()
    libero.add(7, sc)
    index, st, raw = episode(7, sc)
    st = st[:, :extra] if extra < 0 else np.hstack([st, st[:, :extra]])
    stops(tmp_path, [(index, st, raw)], f"{47 + extra} columns.*47")


def test_goal_objects_are_the_movable_owners_of_the_goal_arguments():
    problem = {"goal_state": [["In", "soup_1", "basket_1_contain_region"],
                              ["On", "pudding_1", "living_room_table_plate_right_region"],
                              ["On", "mug_1", "plate_1"], ["In", "soup_1", "basket_1_contain_region"],
                              ["Turnon", "flat_stove_1"]],
               "objects": {"soup": ["soup_1"], "basket": ["basket_1"], "misc": ["pudding_1", "mug_1", "plate_1"]},
               "fixtures": {"table": ["living_room_table"], "flat_stove": ["flat_stove_1"]}}
    assert map_objects.goal_objects(problem) == (
        ["soup_1", "basket_1", "pudding_1", "mug_1", "plate_1"], ["living_room_table", "flat_stove_1"])
    problem["goal_state"].append(["In", "soup_1", "drawer_2_region"])
    with pytest.raises(SystemExit, match="drawer_2_region"):
        map_objects.goal_objects(problem)


def test_a_goal_naming_only_a_fixture_maps_no_object_and_is_counted(tmp_path, libero, capsys):
    sc = scene(goal=[["Turnon", "flat_stove_1"]])
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc)])
    assert row["objects"] == []
    assert "scenarios whose goal names no movable object: 1" in capsys.readouterr().out


def test_a_goal_object_without_a_free_joint_stops(tmp_path, libero):
    sc = scene(hinged=("moka_pot_2",))
    libero.add(7, sc)
    stops(tmp_path, [episode(7, sc)], "moka_pot_2.*no free joint")


def fallen(objects=("moka_pot_2",), steps=range(100), z=0.066):
    """A `place` with the named objects at height z in the given steps, every other height on the kitchen table."""
    return lambda t, name: z if name in objects and t in steps else KITCHEN + 0.02


def flags(row):
    return {o["name"]: o["off_at_start"] for o in row["objects"]}


def flagged_lines(out):
    return [line.strip() for line in out.splitlines() if line.startswith("  off at start: ")]


HEADLINE = "scenarios with a goal object off at the start (low at any of the first 10 logged steps): "


def test_a_fallen_object_is_flagged_and_printed_and_the_run_goes_on(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    libero.add(8, sc)
    # As in the real case: still above the floor at step 0, on it later. The second height must not be printed.
    place = lambda t, name: ({0: 0.398, 1: 0.22}.get(t, 0.066) if name == "moka_pot_2" else KITCHEN + 0.02)
    rows = run(tmp_path, [episode(7, sc, n_steps=20, place=place), episode(8, sc)])

    assert [flags(r) for r in rows] == [{"moka_pot_1": False, "moka_pot_2": True},
                                        {"moka_pot_1": False, "moka_pot_2": False}]
    assert columns(rows[0]) == {"moka_pot_1": 10, "moka_pot_2": 17}
    out = capsys.readouterr().out
    assert flagged_lines(out) == [f"off at start: libero_10 task_index 7 {name_of(7)}: moka_pot_2 first low at "
                                  "logged step 0, height 0.3980 m, table top 0.900 m"]
    assert HEADLINE + "1 of 2" in out and "mapped 2 of 2 scenarios" in out


@pytest.mark.parametrize("first_low, off", [(1, True), (9, True), (10, False)])
def test_the_window_is_the_first_10_logged_steps(tmp_path, libero, capsys, first_low, off):
    sc = scene()
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc, n_steps=20, place=fallen(steps=range(first_low, 20)))])
    assert flags(row) == {"moka_pot_1": False, "moka_pot_2": off}
    out = capsys.readouterr().out
    assert HEADLINE + f"{int(off)} of 1" in out
    if off:
        assert f"first low at logged step {first_low}, height 0.0660 m" in out
    else:  # a later drop leaves no trace: the rule stays blind to it
        assert flagged_lines(out) == [] and "0.066" not in out and "step 10" not in out


def test_an_object_low_at_one_early_step_and_back_up_is_flagged(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc, n_steps=20, place=fallen(steps=[4]))])
    assert flags(row) == {"moka_pot_1": False, "moka_pot_2": True}
    assert "first low at logged step 4" in capsys.readouterr().out


@pytest.mark.parametrize("past", [False, True])
def test_exactly_5_cm_below_is_not_off_and_just_past_it_is(tmp_path, libero, past):
    # The log holds float32. This table top puts the line exactly on a float32 value.
    edge = np.float32(0.85)
    table = float(edge) + 0.05
    assert table - 0.05 == float(edge)
    z = np.nextafter(edge, np.float32(0)) if past else edge
    sc = scene(table=table)
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc, place=lambda t, name: z)])
    assert flags(row) == {"moka_pot_1": past, "moka_pot_2": past}


@pytest.mark.parametrize("table", [KITCHEN, LIVING])
def test_the_line_is_5_cm_under_the_table_top_of_the_scene(tmp_path, libero, table):
    sc = scene(table=table)
    libero.add(7, sc)
    place = lambda t, name: table - (0.051 if name == "moka_pot_2" else 0.049)
    (row,) = run(tmp_path, [episode(7, sc, place=place)])
    assert flags(row) == {"moka_pot_1": False, "moka_pot_2": True}


def test_two_objects_off_give_two_lines_and_one_flagged_scenario(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    place = lambda t, name: (0.5 if name == "moka_pot_1" and t >= 3 else 0.6 if name == "moka_pot_2" else 0.92)
    (row,) = run(tmp_path, [episode(7, sc, place=place)])
    assert flags(row) == {"moka_pot_1": True, "moka_pot_2": True}
    out = capsys.readouterr().out
    assert [line.split(": ", 2)[2] for line in flagged_lines(out)] == [
        "moka_pot_1 first low at logged step 3, height 0.5000 m, table top 0.900 m",
        "moka_pot_2 first low at logged step 0, height 0.6000 m, table top 0.900 m"]
    assert HEADLINE + "1 of 1" in out


def test_the_scenario_is_flagged_when_only_the_first_goal_object_is_off(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc, place=fallen(objects=("moka_pot_1",)))])
    assert flags(row) == {"moka_pot_1": True, "moka_pot_2": False}
    out = capsys.readouterr().out
    assert len(flagged_lines(out)) == 1 and ": moka_pot_1 first low at logged step 0," in out
    assert HEADLINE + "1 of 1" in out and "by table top, 0.900 m: 1 of 1" in out


@pytest.mark.parametrize("n_steps, low_at", [(1, 0), (4, 3)])
def test_an_episode_shorter_than_the_window_is_checked_over_what_it_has(tmp_path, libero, capsys, n_steps, low_at):
    sc = scene()
    libero.add(7, sc)
    (row,) = run(tmp_path, [episode(7, sc, n_steps=n_steps, place=fallen(steps=[low_at]))])
    assert flags(row) == {"moka_pot_1": False, "moka_pot_2": True}
    assert f"first low at logged step {low_at}," in capsys.readouterr().out


def test_the_count_is_printed_when_nothing_is_off_and_no_height_is(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    drop = fallen(steps=range(10, 20), z=0.1234)
    (row,) = run(tmp_path, [episode(7, sc, n_steps=20, place=drop)])
    assert flags(row) == {"moka_pot_1": False, "moka_pot_2": False}
    out = capsys.readouterr().out
    assert HEADLINE + "0 of 1" in out and flagged_lines(out) == []
    assert "by base task, turn on the stove and put the moka pot on it: 0 of 1" in out
    assert "by table top, 0.900 m: 0 of 1" in out
    assert "0.123" not in out and "0.920" not in out and "drop" not in out.lower() and "fell" not in out.lower()


def test_flagged_scenarios_are_counted_by_base_task_and_by_table_top(tmp_path, libero, capsys):
    kitchen, living = scene(), scene(table=LIVING)
    fixture_only = scene(goal=[["Turnon", "flat_stove_1"]])
    mugs = "put_the_white_mug_on_the_left_plate"
    plan = [(0, kitchen, None, True), (1, kitchen, None, False), (2, living, mugs, True), (3, living, mugs, True),
            (4, kitchen, mugs, False), (5, living, None, False), (6, fixture_only, None, False)]
    episodes = []
    for index, sc, base, off in plan:
        name = name_of(index, base) if base else name_of(index)
        libero.add(index, sc, name=name)
        z = sc["table"] - 0.2 if off else sc["table"] + 0.02
        episodes.append((index, states(sc, 5, seed=index, place=lambda t, n, z=z: z), [False] * 5,
                         {"task_name": name}))
    rows = run(tmp_path, episodes)

    assert [any(flags(r).values()) for r in rows] == [off for *_, off in plan]
    out = capsys.readouterr().out
    assert out[out.index(HEADLINE):].splitlines()[:6] == [
        HEADLINE + "3 of 7",
        "  by base task, put the white mug on the left plate: 2 of 3",
        "  by base task, turn on the stove and put the moka pot on it: 1 of 4",
        "  by table top, 0.410 m: 2 of 3",
        "  by table top, 0.900 m: 1 of 3",
        "  by table top, none (goal names no movable object): 0 of 1"]


def test_the_counts_are_printed_even_when_the_goal_agreement_fails(tmp_path, libero, capsys):
    stops(tmp_path, ten_scenarios(libero, {(4, 9), (8, 0)}), "98/100.*99%")
    assert HEADLINE + "0 of 10" in capsys.readouterr().out


def test_a_position_mismatch_in_a_flagged_scenario_still_stops(tmp_path, libero, monkeypatch):
    sc = scene()
    libero.add(7, sc)
    forward = FakeSim.forward

    def shifted(sim):
        forward(sim)
        sim.data.body_xpos[2, 0] += 0.001  # moka_pot_2, one millimetre from its columns

    monkeypatch.setattr(FakeSim, "forward", shifted)
    stops(tmp_path, [episode(7, sc, place=fallen())], "position mismatch for moka_pot_2")


def test_a_flagged_scenario_still_goes_through_the_replay_and_goal_checks(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    raw = [t == 4 for t in range(10)]  # the goal holds on no state
    stops(tmp_path, [(7, states(sc, 10, place=fallen()), raw)], "9/10")
    out = capsys.readouterr().out
    assert HEADLINE + "1 of 1" in out and "step 4: logged True, replayed False" in out


def test_a_flagged_scenario_is_in_the_count_of_states_logged_true(tmp_path, libero, capsys):
    off, on = scene(), scene()
    libero.add(7, off)
    libero.add(8, on)
    # Flagged: logged true on 4 states, the goal holds on 3 of them. Not flagged: 2 of 2.
    first = states(off, 10, seed=7, at_goal=(7, 8, 9), place=fallen(steps=[0]))
    second = states(on, 10, seed=8, at_goal=(8, 9))
    stops(tmp_path, [(7, first, [t >= 6 for t in range(10)]), (8, second, [t >= 8 for t in range(10)])], "19/20")
    out = capsys.readouterr().out
    assert HEADLINE + "1 of 2" in out and "on 19/20 checked states (of those logged true: 5/6)" in out


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_a_non_finite_height_in_the_window_stops(tmp_path, libero, value):
    # Column 19 is moka_pot_2's z. Of 101 steps, step 5 is not replayed: only the start window can see it.
    stops_on_a_value_put_into_the_state_file(tmp_path, libero, 5, 19, value,
                                             "moka_pot_2 has a non-finite height at logged step 5", n_steps=101)


def test_a_task_name_no_base_task_can_be_read_from_stops_before_anything_is_built(tmp_path, libero):
    sc = scene()
    libero.add(7, sc)
    libero.add(8, sc, name="task_8")
    index, st, raw = episode(8, sc)
    with pytest.raises(ValueError, match="task_8|task 8"):
        run(tmp_path, [episode(7, sc), (index, st, raw, {"task_name": "task_8"})])
    assert FakeControlEnv.built == []


def stops_on_a_value_put_into_the_state_file(tmp_path, libero, step, column, value, match, n_steps=5):
    """The recorder marks a non-finite state invalid, so only a .npz damaged later can bring one this far."""
    sc = scene()
    libero.add(7, sc)
    log = write_log(tmp_path / "log", [episode(7, sc, n_steps=n_steps)])
    path = next(log.rglob("*.npz"))
    with np.load(path) as z:
        arrays = dict(z)
    arrays["state"][step, column] = value
    np.savez_compressed(path, **arrays)
    with pytest.raises(SystemExit, match=match):
        map_objects.main([str(log), "--out", str(tmp_path / "map.jsonl")])
    assert not (tmp_path / "map.jsonl").exists()


def test_a_nan_object_column_at_a_later_checked_step_stops(tmp_path, libero):
    # Column 17 is moka_pot_2's x; all 5 steps are checked.
    stops_on_a_value_put_into_the_state_file(tmp_path, libero, 2, 17, np.nan,
                                             "step 2: position mismatch for moka_pot_2")


def test_checked_steps_are_the_ends_some_even_ones_and_both_sides_of_each_flip():
    spaced = [0, 11, 22, 33, 44, 56, 67, 78, 89, 100]
    raw = np.zeros(101, bool)
    assert map_objects.check_steps(raw) == spaced
    raw[50:] = True
    assert map_objects.check_steps(raw) == sorted([*spaced, 49, 50])
    raw[60:] = False
    assert map_objects.check_steps(raw) == sorted([*spaced, 49, 50, 59, 60])
    assert map_objects.check_steps(np.zeros(1, bool)) == [0]
    assert map_objects.check_steps(np.zeros(3, bool)) == [0, 1, 2]


def ten_scenarios(libero, wrong):
    """Ten scenarios of ten steps, so 100 checked states. In `wrong` (index, step) the logged raw_success is true
    on a state that does not satisfy the goal; the log's flips are inside the ten steps already checked.
    """
    episodes = []
    for index in range(10):
        sc = scene()
        libero.add(index, sc)
        episodes.append((index, states(sc, 10, seed=index), [(index, t) in wrong for t in range(10)]))
    return episodes


def test_goal_agreement_of_exactly_99_percent_passes(tmp_path, libero, capsys):
    assert len(run(tmp_path, ten_scenarios(libero, {(4, 9)}))) == 10
    out = capsys.readouterr().out
    assert "on 99/100 checked states" in out and "libero_10 task_index 4 step 9: logged True, replayed False" in out
    assert "logged true: 0/1" in out


def test_goal_agreement_under_99_percent_fails_and_writes_no_map(tmp_path, libero, capsys):
    stops(tmp_path, ten_scenarios(libero, {(4, 9), (8, 0)}), "98/100.*99%")
    out = capsys.readouterr().out
    assert "libero_10 task_index 4 step 9: logged True, replayed False" in out
    assert "libero_10 task_index 8 step 0: logged True, replayed False" in out
    assert "logged true: 0/2" in out


def test_a_disagreement_logged_false_is_not_taken_off_the_logged_true_count(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    raw = [t in (8, 9) for t in range(10)]  # the goal also holds at step 3, which the log calls false
    rows = [(7, states(sc, 10, at_goal=(3, 8, 9)), raw)]
    stops(tmp_path, rows, "9/10")
    out = capsys.readouterr().out
    assert "step 3: logged False, replayed True" in out and "logged true: 2/2" in out


def test_a_state_at_a_raw_success_flip_is_checked(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    raw = [t == 50 for t in range(101)]  # step 50 is not one of the evenly spaced ones
    stops(tmp_path, [(7, states(sc, 101), raw)], "12/13")
    assert "task_index 7 step 50: logged True, replayed False" in capsys.readouterr().out


def test_a_task_name_that_is_not_the_one_at_the_index_stops(tmp_path, libero):
    sc = scene()
    libero.add(7, sc)
    libero.add(8, sc)
    index, st, raw = episode(7, sc)
    stops(tmp_path, [(index, st, raw, {"task_name": name_of(8)})], "index 7.*sample7'.*sample8'")
    assert FakeControlEnv.built == []


def test_an_existing_output_stops_before_anything_is_built(tmp_path, libero):
    sc = scene()
    libero.add(7, sc)
    (tmp_path / "maps").mkdir()
    (tmp_path / "maps" / "map.jsonl").write_text("an earlier map\n")
    with pytest.raises(SystemExit, match="exists"):
        run(tmp_path, [episode(7, sc)])
    assert (tmp_path / "maps" / "map.jsonl").read_text() == "an earlier map\n"
    assert FakeControlEnv.built == []


def test_a_scenario_that_cannot_be_built_stops_and_leaves_no_map(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    libero.add(9, sc)
    del FakeControlEnv.scenes["/root/bddl_files/libero_10/file_of_9.bddl"]
    with pytest.raises(AssertionError, match="file_of_9.bddl does not exist"):
        run(tmp_path, [episode(7, sc), episode(9, sc)])
    assert not (tmp_path / "maps" / "map.jsonl").exists()
    assert "libero_10 task_index 9" in capsys.readouterr().out  # the traceback has a scenario to go with


def test_a_write_that_fails_part_way_leaves_nothing_under_the_map_name(tmp_path, libero, monkeypatch):
    sc = scene()
    libero.add(7, sc)
    log = write_log(tmp_path / "log", [episode(7, sc)])
    out = tmp_path / "map.jsonl"
    write_text = Path.write_text

    def disk_full(path, text, *args, **kwargs):
        write_text(path, text[:len(text) // 2], *args, **kwargs)
        raise OSError("No space left on device")

    monkeypatch.setattr(Path, "write_text", disk_full)
    with pytest.raises(OSError, match="No space left"):
        map_objects.main([str(log), "--out", str(out)])
    assert not out.exists()


def test_every_scenario_is_built_and_reset_from_seed_0(tmp_path, libero):
    """Fixtures are placed by the build, not by the logged state, so a rerun has to place them the same way."""
    sc = scene()
    libero.add(7, sc)
    libero.add(8, sc)
    np.random.seed(123)  # whatever ran before must not matter
    run(tmp_path, [episode(7, sc), episode(8, sc)])
    first_two_from_seed_0 = np.random.RandomState(0).uniform(size=2).tolist()
    assert [e.drawn for e in FakeControlEnv.built] == [first_two_from_seed_0] * 2


def test_invalid_episodes_are_left_out_and_counted(tmp_path, libero, capsys):
    sc = scene()
    libero.add(7, sc)
    libero.add(8, sc)
    index, st, raw = episode(8, sc)
    rows = run(tmp_path, [episode(7, sc), (index, st, raw, {"solved_at_reset": True})])
    assert [r["task_index"] for r in rows] == [7]
    out = capsys.readouterr().out
    assert "invalid episodes, excluded: 1 (1 x solved before the policy acted)" in out
    assert "mapped 1 of 1 scenarios" in out


def test_a_log_that_cannot_be_checked_stops(tmp_path, libero):
    sc = scene()
    libero.add(7, sc)
    index, st, raw = episode(7, sc)
    stops(tmp_path / "short", [(index, st[:4], raw)], "4 states for 5 raw_success")
    stops(tmp_path / "invalid", [(index, st, raw, {"solved_at_reset": True})], "no valid episode")

    log = write_log(tmp_path / "gone" / "log", [(index, st, raw)])
    next(log.rglob("*.npz")).unlink()
    with pytest.raises(SystemExit, match="no .npz file"):
        map_objects.main([str(log), "--out", str(tmp_path / "gone" / "map.jsonl")])
    assert not (tmp_path / "gone" / "map.jsonl").exists()


def test_the_map_file_is_byte_for_byte_what_it_was(tmp_path, libero):
    # Pinned before T10/10.1 moved two helpers out of map_objects.py to share them: T5's results rest on this file.
    sc = scene()
    libero.add(438, sc)
    libero.add(100, sc)
    run(tmp_path, [episode(438, sc), episode(100, sc)])
    row = ('{{"suite": "libero_10", "task_index": {i}, "task_name": "KITCHEN_SCENE3_turn_on_the_stove_and_put_the_'
           'moka_pot_on_it_level1_sample{i}", "state_width": 47, "goal": [["On", "moka_pot_1", "flat_stove_1_cook_'
           'region"], ["On", "moka_pot_2", "flat_stove_1_cook_region"], ["Turnon", "flat_stove_1"]], "objects": '
           '[{{"name": "moka_pot_1", "column": 10, "table_top": 0.9, "off_at_start": false}}, {{"name": '
           '"moka_pot_2", "column": 17, "table_top": 0.9, "off_at_start": false}}]}}\n')
    assert (tmp_path / "maps" / "map.jsonl").read_bytes() == (row.format(i=100) + row.format(i=438)).encode()
    assert not (tmp_path / "maps" / "map.jsonl.partial").exists()
