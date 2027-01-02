"""T6/6.2: the 40 original LIBERO tasks run through run_eval.py, and nothing mistakes them for variants.

What the fakes claim about the real stack, and where it comes from (public sources at the pinned commits, read
2026-12-27; anything else is UNVERIFIED):
  registry     LIBERO-plus 4976dc3, libero/libero/benchmark/__init__.py: `Task` is a NamedTuple; module-level
               task_maps[suite] is name -> Task; task_order_dict[suite] is 20 orders, entry 0 the identity; a suite
               takes `tasks = list(task_maps[name].values())` and then `[tasks[i] for i in
               task_order_dict[name][order]]`; get_benchmark_dict() maps lower-case names to classes that are
               instantiated at use. The originals are not registered; bddl_files/<suite>/ also holds
               "<name> copy.bddl" files.
  lerobot      LeRobot e581c1d: the task file is <bddl_files>/<problem_folder>/<bddl_file>, task = task.name,
               instruction = task.language; the start-state counter (see _fake_libero_env in test_core);
               lerobot_eval.py calls env.reset once per episode.
  policy       `_make_policy` (test_t0_hooks_policy). That the action queue asks the policy again every
               n_action_steps steps, from step 0 of each episode, was checked on the cluster (CLUSTER CHECK
               T6/6.4, 2026-12-28: n_action_steps 1 and 10, check_logs.py passed).
  order        stock LIBERO (master), libero_suite_task_map.py.
"""
from __future__ import annotations

import collections
import json
import os
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder
from redqueen.scenarios import load_scenarios
from test_core import _fake_libero_env, _hooks_on
from test_t0_check_logs import load_script, problem_lines
from test_t0_search_checks import rows_of
from test_t1_hook_check import STUB_ENV
from test_t2_language import fake_site

ROOT = Path(__file__).resolve().parent.parent
CLASSIFICATION = ROOT / "configs" / "task_classification.json"
RUN_EVAL = ROOT / "scripts" / "hpc" / "run_eval.py"
JOB = ROOT / "scripts" / "hpc" / "e0.sbatch"
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")

# Written out by hand, in stock LIBERO's order: (name, instruction).
_BOWL = "pick_up_the_black_bowl_{}_and_place_it_on_the_plate"
_BASKET = "pick_up_the_{}_and_place_it_in_the_basket"
EXPECTED = {
    "libero_spatial": [(_BOWL.format(where), f"pick up the black bowl {text} and place it on the plate")
                       for where, text in [
        ("between_the_plate_and_the_ramekin", "between the plate and the ramekin"),
        ("next_to_the_ramekin", "next to the ramekin"),
        ("from_table_center", "from table center"),
        ("on_the_cookie_box", "on the cookie box"),
        ("in_the_top_drawer_of_the_wooden_cabinet", "in the top drawer of the wooden cabinet"),
        ("on_the_ramekin", "on the ramekin"),
        ("next_to_the_cookie_box", "next to the cookie box"),
        ("on_the_stove", "on the stove"),
        ("next_to_the_plate", "next to the plate"),
        ("on_the_wooden_cabinet", "on the wooden cabinet")]],
    "libero_object": [(_BASKET.format(what.replace(" ", "_")), f"pick up the {what} and place it in the basket")
                      for what in ["alphabet soup", "cream cheese", "salad dressing", "bbq sauce", "ketchup",
                                   "tomato sauce", "butter", "milk", "chocolate pudding", "orange juice"]],
    "libero_goal": [(text.replace(" ", "_"), text) for text in [
        "open the middle drawer of the cabinet",
        "put the bowl on the stove",
        "put the wine bottle on top of the cabinet",
        "open the top drawer and put the bowl inside",
        "put the bowl on top of the cabinet",
        "push the plate to the front of the stove",
        "put the cream cheese in the bowl",
        "turn on the stove",
        "put the bowl on the plate",
        "put the wine bottle on the rack"]],
    "libero_10": [(f"{scene}_{text.replace(' ', '_')}", text) for scene, text in [
        ("LIVING_ROOM_SCENE2", "put both the alphabet soup and the tomato sauce in the basket"),
        ("LIVING_ROOM_SCENE2", "put both the cream cheese box and the butter in the basket"),
        ("KITCHEN_SCENE3", "turn on the stove and put the moka pot on it"),
        ("KITCHEN_SCENE4", "put the black bowl in the bottom drawer of the cabinet and close it"),
        ("LIVING_ROOM_SCENE5",
         "put the white mug on the left plate and put the yellow and white mug on the right plate"),
        ("STUDY_SCENE1", "pick up the book and place it in the back compartment of the caddy"),
        ("LIVING_ROOM_SCENE6",
         "put the white mug on the plate and put the chocolate pudding to the right of the plate"),
        ("LIVING_ROOM_SCENE1", "put both the alphabet soup and the cream cheese box in the basket"),
        ("KITCHEN_SCENE8", "put both moka pots on the stove"),
        ("KITCHEN_SCENE6", "put the yellow and white mug in the microwave and close it")]],
}

FAKE_REGISTRY = '''
import collections
import random

Task = collections.namedtuple("Task", "name language problem problem_folder bddl_file init_states_file")
SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def _variant(suite, i):
    name = f"{suite}_variant_{i}_table_{i}"
    return Task(name, "shipped " + name, "Libero", suite, name + ".bddl", name + ".pruned_init")


# 12 variants a suite stand in for the real 2402, 2518, 2591 and 2519.
task_maps = {s: {_variant(s, i).name: _variant(s, i) for i in range(12)} for s in SUITES}
task_order_dict = {s: [list(range(12))] + [random.Random(k).sample(range(12), 12) for k in range(1, 20)]
                   for s in SUITES}


class Benchmark:
    def __init__(self, task_order_index=0):
        tasks = list(task_maps[self.name].values())
        self.tasks = [tasks[i] for i in task_order_dict[self.name][task_order_index]]
        self.n_tasks = len(self.tasks)


def get_benchmark_dict():
    return {s: type(s.upper(), (Benchmark,), {"name": s}) for s in SUITES}
'''

FAKE_PATHS = '''
import os


def get_libero_path(key):
    return os.path.join(os.environ["FAKE_LIBERO_ROOT"], {"bddl_files": "bddl_files", "init_states": "init_files"}[key])
'''


def make_files(root, skip=()):
    """The originals' task and start-state files, and the stray "copy" files the real folder also holds."""
    for suite in SUITES:
        for kind, suffix in (("bddl_files", ".bddl"), ("init_files", ".pruned_init")):
            (root / kind / suite).mkdir(parents=True, exist_ok=True)
            for name, _ in EXPECTED[suite]:
                if name + suffix not in skip:
                    (root / kind / suite / (name + suffix)).write_text("")
        for name, _ in EXPECTED[suite]:
            (root / "bddl_files" / suite / f"{name} copy.bddl").write_text("")


@pytest.fixture
def registry(tmp_path, monkeypatch):
    """The fake LIBERO-plus registry, importable in this process, with the originals' files on disk."""
    make_files(tmp_path / "libero_root")
    monkeypatch.setenv("FAKE_LIBERO_ROOT", str(tmp_path / "libero_root"))
    mods = {name: types.ModuleType(name) for name in ("libero", "libero.libero", "libero.libero.benchmark")}
    exec(FAKE_REGISTRY, mods["libero.libero.benchmark"].__dict__)
    exec(FAKE_PATHS, mods["libero.libero"].__dict__)
    mods["libero"].libero = mods["libero.libero"]
    mods["libero.libero"].benchmark = mods["libero.libero.benchmark"]
    for name, module in mods.items():
        monkeypatch.setitem(sys.modules, name, module)
    return mods["libero.libero.benchmark"]


def suite_tasks(bench, suite):
    return bench.get_benchmark_dict()[suite]().tasks


# --- registration ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("suite", SUITES)
def test_the_suite_holds_its_ten_originals_in_stock_order_and_the_other_suites_their_variants(registry, suite):
    from redqueen.originals import register_original_tasks

    others = {s: list(registry.task_maps[s]) for s in SUITES if s != suite}
    register_original_tasks(suite)
    tasks = suite_tasks(registry, suite)
    assert [(t.name, t.language) for t in tasks] == EXPECTED[suite]
    for t in tasks:
        assert (t.problem, t.problem_folder) == ("Libero", suite)
        assert (t.bddl_file, t.init_states_file) == (f"{t.name}.bddl", f"{t.name}.pruned_init")
    assert registry.task_order_dict[suite] == [list(range(10))] * 20  # whatever order LeRobot asks for
    assert {s: [t.name for t in suite_tasks(registry, s)] for s in others} == others


def test_instruction_cleaning_leaves_all_40_original_instructions_unchanged(registry):
    from redqueen.language import rewrite_libero_tasks
    from redqueen.originals import register_original_tasks

    for suite in SUITES:
        register_original_tasks(suite)
    assert rewrite_libero_tasks() == 0
    for suite in SUITES:
        assert [t.language for t in suite_tasks(registry, suite)] == [text for _, text in EXPECTED[suite]]


@pytest.mark.parametrize("kind,suffix", [("bddl_files", ".bddl"), ("init_files", ".pruned_init")])
def test_a_missing_file_stops_registration_before_anything_changes(registry, tmp_path, kind, suffix):
    from redqueen.originals import register_original_tasks

    gone = EXPECTED["libero_goal"][7][0] + suffix
    (tmp_path / "libero_root" / kind / "libero_goal" / gone).unlink()
    before = dict(registry.task_maps["libero_goal"]), list(registry.task_order_dict["libero_goal"])
    with pytest.raises(FileNotFoundError, match=gone.replace(".", r"\.")):
        register_original_tasks("libero_goal")
    assert (registry.task_maps["libero_goal"], registry.task_order_dict["libero_goal"]) == before


def test_an_unknown_suite_is_refused_by_name(registry):
    from redqueen.originals import register_original_tasks

    with pytest.raises(ValueError, match="libero_90"):
        register_original_tasks("libero_90")


def test_a_registry_that_does_not_take_the_change_stops_the_run(registry):
    """A suite class that lists its tasks some other way would run variants under an original-tasks label."""
    from redqueen.originals import register_original_tasks

    stale = registry.get_benchmark_dict()["libero_10"]().tasks
    registry.get_benchmark_dict = lambda: {"libero_10": lambda: types.SimpleNamespace(tasks=stale)}
    with pytest.raises(RuntimeError, match="libero_10"):
        register_original_tasks("libero_10")


def test_no_original_task_is_a_scenario_of_the_classification_file_or_the_exam():
    """I1: the exam and every split are keys into the classification file."""
    from redqueen.originals import ORIGINAL_TASKS

    assert {s: list(names) for s, names in ORIGINAL_TASKS.items()} == {
        s: [name for name, _ in EXPECTED[s]] for s in SUITES}
    listed = {e["name"] for entries in json.loads(CLASSIFICATION.read_text()).values() for e in entries}
    assert not listed & {name for s in SUITES for name, _ in EXPECTED[s]}


# --- the hooks ---------------------------------------------------------------------------------------------------

def run_hooked(out_dir, env_cls, resets_per_episode, steps=(2,)):
    """One episode per entry of resets_per_episode, on one env, as LeRobot runs a task's episodes."""
    rec = EpisodeRecorder(out_dir, {}, hold=3)
    with _hooks_on(env_cls, rec):
        env = env_cls()
        for i, resets in enumerate(resets_per_episode):
            for _ in range(resets):
                env.reset()
            for _ in range(steps[i % len(steps)]):
                env.step(np.zeros(7))
        rec.finish()
    return rows_of(out_dir / "episodes.jsonl")


def with_states(n):
    base = _fake_libero_env(False, [])

    class Env(base):
        def __init__(self):
            super().__init__()
            self._init_states = list(range(n))

    return Env


def test_the_start_state_is_the_one_the_reset_used_also_when_the_counter_wraps(tmp_path):
    rows = run_hooked(tmp_path, with_states(3), [1, 1, 1, 1, 1])
    assert [r["init_state_id"] for r in rows] == [0, 1, 2, 0, 1]


def test_an_extra_reset_shows_as_a_skipped_start_state(tmp_path):
    # A reset with no step writes no episode but moves LeRobot's counter on.
    rows = run_hooked(tmp_path, with_states(50), [1, 2, 1])
    assert [r["init_state_id"] for r in rows] == [0, 2, 3]


@pytest.mark.parametrize("states", [None, []])
def test_an_env_without_stored_start_states_stops_the_run(tmp_path, states):
    base = _fake_libero_env(False, [])

    class Env(base):
        def reset(self):
            self._init_states = states
            return {}, {"is_success": False}

    with pytest.raises(RuntimeError, match="start state"):
        run_hooked(tmp_path, Env, [1])


def test_each_of_several_episodes_of_one_task_gets_its_own_file_counters_and_hold(tmp_path):
    base = _fake_libero_env(False, [])

    class Env(base):
        def reset(self):
            # reset check, then the steps: the first episode ends one step into a hold, the second holds for 3
            self._env.script = [False] + ([False, True] if self.init_state_id == 0 else [True] * 3)
            return super().reset()

    rows = run_hooked(tmp_path, Env, [1, 1], steps=(2, 3))
    assert [r["file"] for r in rows] == ["episodes/libero_10_3_00000.npz", "episodes/libero_10_3_00001.npz"]
    assert [(r["steps"], r["success"], r["first_success_step"], r["stable_step"]) for r in rows] == [
        (2, False, 1, None), (3, True, 0, 2)]


# --- run_eval.py, the hooks, the recorder and check_logs together -------------------------------------------------

FAKE_EVAL = '''
"""Stand-in for lerobot-eval: for each task one env, and per episode one reset and steps until it terminates."""
import json
import os
import sys

from libero.libero import benchmark, get_libero_path
from lerobot.envs.libero import LiberoEnv
from lerobot.policies.smolvla.modeling_smolvla import VLAFlowMatching
from test_t0_hooks_policy import _inputs


def main():
    with open(os.environ["FAKE_CALLS"], "a") as f:
        f.write(" ".join(sys.argv[1:]) + "\\n")
    opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
    tasks = benchmark.get_benchmark_dict()[opt["--env.task"]]().tasks
    every = int(opt.get("--policy.n_action_steps", 1))
    policy = VLAFlowMatching()
    for i in json.loads(opt.get("--env.task_ids", "[0]")):
        env = LiberoEnv()
        task = tasks[i]
        env.task_id, env.task, env.task_description = i, task.name, task.language
        env._task_bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
        for episode in range(int(opt.get("--eval.n_episodes", 1))):
            # even tasks succeed stably in their first episode; the others run a length of their own
            env._env.script = [False] + ([False] * 2 + [True] * 10 if episode == 0 and i % 2 == 0 else [])
            env.reset()
            for t in range(13 + i + 10 * episode):
                if t % every == 0:
                    policy.sample_actions(*_inputs())
                if env.step([0.0] * 7)[2]:
                    break
    return 0
'''


def e0_site(tmp_path):
    """fake_site (T2) with the LIBERO-plus registry, files and lerobot-eval above."""
    env = fake_site(tmp_path)
    site = tmp_path / "site"
    (site / "fake_lerobot_eval.py").write_text(FAKE_EVAL)
    (site / "libero" / "libero" / "__init__.py").write_text(FAKE_PATHS)
    (site / "libero" / "libero" / "benchmark.py").write_text(FAKE_REGISTRY)
    # the fake policy's horizon must cover the 10 actions run between calls
    (site / "lerobot" / "policies" / "smolvla" / "modeling_smolvla.py").write_text(
        "import test_t0_hooks_policy as fake\nfake.HORIZON = 10\nVLAFlowMatching, SmolVLMWithExpertModel = "
        "fake._make_policy({})\n")
    make_files(tmp_path / "libero_root")
    env["FAKE_LIBERO_ROOT"] = str(tmp_path / "libero_root")
    return env


def run_eval(tmp_path, *flags):
    env = e0_site(tmp_path)
    done = subprocess.run([sys.executable, str(RUN_EVAL), *flags], cwd=tmp_path, env=env,
                          capture_output=True, text=True)
    calls = Path(env["FAKE_CALLS"])
    return done, calls.read_text().splitlines() if calls.exists() else []


def lerobot_args(suite="libero_goal", nas=10, episodes=2, ids="[0,1,2]"):
    return [f"--env.task={suite}", f"--env.task_ids={ids}", f"--eval.n_episodes={episodes}",
            f"--policy.n_action_steps={nas}"]


def test_original_tasks_run_is_logged_as_one(tmp_path):
    done, calls = run_eval(tmp_path, "--original-tasks", "--log-dir", str(tmp_path / "log"), *lerobot_args())
    assert done.returncode == 0, done.stdout + done.stderr
    assert "--original-tasks" not in calls[0]
    rows = rows_of(tmp_path / "log" / "episodes.jsonl")
    assert [(r["task_index"], r["init_state_id"]) for r in rows] == [(i, k) for i in (0, 1, 2) for k in (0, 1)]
    for r in rows:
        assert (r["suite"], r["original_tasks"], r["n_action_steps"]) == ("libero_goal", True, 10)
        assert (r["task_name"], r["instruction"]) == EXPECTED["libero_goal"][r["task_index"]]
    assert len({r["file"] for r in rows}) == 6
    for r in rows:
        with np.load(tmp_path / "log" / r["file"]) as z:
            assert z["chunk_step"].tolist() == list(range(0, r["steps"], 10))  # starts again in every episode
    # stable at step 11 (true from step 2, held for 10), and the whole of 13 + task + 10 * episode otherwise
    assert [(r["steps"], r["success"]) for r in rows] == [
        (12, True), (23, False), (14, False), (24, False), (12, True), (25, False)]


def test_without_the_flag_the_variants_stay_registered_and_rows_say_so(tmp_path):
    done, _ = run_eval(tmp_path, "--log-dir", str(tmp_path / "log"), *lerobot_args(ids="[0]", episodes=1))
    assert done.returncode == 0, done.stdout + done.stderr
    (row,) = rows_of(tmp_path / "log" / "episodes.jsonl")
    assert (row["task_name"], row["original_tasks"], row["n_action_steps"]) == (
        "libero_goal_variant_0_table_0", False, 10)


@pytest.mark.parametrize("flags,message", [
    (["--original-tasks"], "--env.task="),
    (["--original-tasks", "--env.task=libero_goal,libero_10"], "libero_goal,libero_10"),
    (["--original-tasks", "--env.task=libero_90"], "libero_90"),
    (["--original-tasks", "--original-language", "--env.task=libero_goal"], "--original-language"),
    (["--original-tasks", "--env.task=libero_goal", "--log-dir", "log"], "--policy.n_action_steps"),
])
def test_run_eval_refuses_before_any_rollout(tmp_path, flags, message):
    done, calls = run_eval(tmp_path, *flags)
    assert done.returncode != 0 and not calls
    assert message in done.stderr


def test_search_rows_record_that_they_ran_variants(tmp_path):
    from test_t0_search_checks import run_search

    p = run_search(tmp_path, tmp_path / "run")
    assert p.returncode == 0, p.stderr[-1500:]
    for arm in ("adversary", "uniform"):
        assert [r["original_tasks"] for r in rows_of(tmp_path / "run" / arm / "episodes.jsonl")] == [False] * 6


# --- check_logs.py on original-tasks logs ------------------------------------------------------------------------

def original_rows(suite="libero_goal", n=2):
    return [{"suite": suite, "task_index": i, "task_name": EXPECTED[suite][i][0], "init_state_id": k}
            for i in range(10) for k in range(n)]


def write_originals(out_dir, rows, suite="libero_goal", n=2, nas=4, episodes=None, args=None, **run_meta):
    """A log written by the real recorder. An episode is 2 * nas + 1 steps with a policy call every nas, unless
    `episodes` gives its (steps, call steps) under its place in `rows`. The chunk horizon is SmolVLA's 50, so no
    other check depends on how often the policy was called."""
    meta = {"original_tasks": True, "n_action_steps": nas, "k_samples": 4, "lerobot_args": args or " ".join(
        lerobot_args(suite, nas, n, "[0,1,2,3,4,5,6,7,8,9]")), **run_meta}
    rec = EpisodeRecorder(out_dir, meta, hold=3)
    rng = np.random.default_rng(1)
    for place, row in enumerate(rows):
        steps, calls = (episodes or {}).get(place, (2 * nas + 1, range(0, 2 * nas + 1, nas)))
        rec.start(row, success_at_reset=False, state0=np.zeros(4))
        for t in range(steps):
            if t in calls:
                rec.add_chunk(rng.normal(size=(4, 50, 7)), rng.normal(size=6) + 5.0)
            rec.add_step(np.zeros(7), rng.normal(size=4), False, think_s=0.01)
        rec.finish()


def check(path, capsys):
    code = load_script().main([str(path)])
    return code, capsys.readouterr().out


@pytest.mark.parametrize("nas", [1, 4])
def test_check_logs_passes_a_complete_original_tasks_log(tmp_path, capsys, nas):
    write_originals(tmp_path, original_rows(), nas=nas)
    code, out = check(tmp_path, capsys)
    assert code == 0, out
    assert "original_tasks in episodes.jsonl: True 20" in out
    assert f"n_action_steps in episodes.jsonl: {nas} 20" in out


def edited(change):
    rows = original_rows()
    change(rows)
    return rows


@pytest.mark.parametrize("change,message", [
    # task 3's two episodes: a start state skipped, one repeated, one episode gone, one too many
    (lambda r: r[7].update(init_state_id=2), "missing libero_goal 3 state 1; extra libero_goal 3 state 2"),
    (lambda r: r[7].update(init_state_id=0), "missing libero_goal 3 state 1; extra libero_goal 3 state 0"),
    (lambda r: r.pop(7), "missing libero_goal 3 state 1"),
    (lambda r: r.append(dict(r[7], init_state_id=2)), "extra libero_goal 3 state 2"),
    (lambda r: r.append(dict(r[7])), "extra libero_goal 3 state 1"),
    # a whole task never ran
    (lambda r: r.__delitem__(slice(18, 20)), "missing libero_goal 9 state 0, libero_goal 9 state 1"),
])
def test_check_logs_fails_start_states_that_are_not_each_of_0_to_n_once(tmp_path, capsys, change, message):
    write_originals(tmp_path, edited(change))
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert problem_lines(out) == [f"episodes.jsonl: {message}"]


@pytest.mark.parametrize("name", [EXPECTED["libero_goal"][4][0], "libero_goal_variant_3_table_3"])
def test_check_logs_fails_a_task_that_is_not_the_original_at_its_index(tmp_path, capsys, name):
    write_originals(tmp_path, edited(lambda r: r[6].update(task_name=name)))
    code, out = check(tmp_path, capsys)
    assert code == 1
    (line,) = problem_lines(out)
    assert "libero_goal 3" in line and name in line


def test_check_logs_fails_a_run_that_replanned_at_another_interval_than_recorded(tmp_path, capsys):
    write_originals(tmp_path, original_rows(), nas=4, episodes={k: (9, [0, 5]) for k in range(20)})
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert len(problem_lines(out)) == 20 and "not every 4 steps" in out


def test_check_logs_passes_episodes_that_end_just_before_or_after_a_call_is_due(tmp_path, capsys):
    # steps are numbered from 0, so with a call every 4 the one at step 4 is due only in an episode of 5 or more
    write_originals(tmp_path, original_rows(), nas=4, episodes={
        0: (1, [0]), 1: (3, [0]), 2: (4, [0]), 3: (5, [0, 4]), 4: (8, [0, 4]), 5: (10, [0, 4, 8])})
    code, out = check(tmp_path, capsys)
    assert code == 0, out


@pytest.mark.parametrize("steps,calls", [
    (9, [0]),         # one call for the whole episode: the queue of actions was never refilled
    (9, [0, 4]),      # the call due at step 8 is missing
    (13, [0, 4]),     # the calls stop early: none at steps 8 and 12
    (9, [4, 8]),      # the first call comes late, at step 4
    (13, [1, 5, 9]),  # every 4 steps, but from step 1
])
def test_check_logs_fails_one_episode_that_lacks_a_call_or_starts_late(tmp_path, capsys, steps, calls):
    write_originals(tmp_path, original_rows(), nas=4, episodes={13: (steps, calls)})  # task 6, its state 1
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert problem_lines(out) == [
        "episodes/libero_goal_6_00013.npz: the policy calls are not every 4 steps from step 0 (n_action_steps)"]


@pytest.mark.parametrize("kwargs,line", [
    (dict(n_action_steps=None), "20 of 20 rows do not record n_action_steps 4"),
    (dict(n_action_steps=3), "20 of 20 rows do not record n_action_steps 4"),
    (dict(args="--env.task=libero_goal --policy.n_action_steps=4"), "lerobot_args lack --eval.n_episodes"),
    (dict(args="--eval.n_episodes=2 --policy.n_action_steps=4"), "lerobot_args lack --env.task"),
    (dict(args="--env.task=libero_goal --eval.n_episodes=2"), "lerobot_args lack --policy.n_action_steps"),
])
def test_check_logs_fails_original_rows_without_the_settings_they_are_judged_by(tmp_path, capsys, kwargs, line):
    write_originals(tmp_path, original_rows(), **kwargs)
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert f"episodes.jsonl: {line}" in problem_lines(out)


def test_check_logs_fails_one_row_that_ran_another_interval_than_its_args_say(tmp_path, capsys):
    # the row and its calls agree on 3, so only the comparison with lerobot_args (4) can see it
    rows = edited(lambda r: r[7].update(n_action_steps=3))
    write_originals(tmp_path, rows, nas=4, episodes={7: (9, [0, 3, 6])})
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert problem_lines(out) == ["episodes.jsonl: 1 of 20 rows do not record n_action_steps 4"]


def test_check_logs_fails_a_log_whose_rows_were_run_with_different_arguments(tmp_path, capsys):
    # everything read out of the first row's arguments also holds for the other row
    args = " ".join(lerobot_args("libero_goal", 4, 2, "[0,1,2,3,4,5,6,7,8,9]")) + " --seed=1001"
    write_originals(tmp_path, edited(lambda r: r[7].update(lerobot_args=args)))
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert problem_lines(out) == ["episodes.jsonl: more than one lerobot_args in one log"]


def test_check_logs_fails_a_log_that_mixes_originals_and_variants(tmp_path, capsys):
    write_originals(tmp_path, original_rows())
    rec = EpisodeRecorder(tmp_path / "variant", {"k_samples": 4, "original_tasks": False}, hold=3)
    rec.start({"suite": "libero_goal", "task_index": 0}, success_at_reset=False, state0=np.zeros(4))
    rec.add_chunk(np.random.default_rng(2).normal(size=(4, 4, 7)), np.ones(6))
    rec.add_step(np.zeros(7), np.zeros(4), False)
    rec.finish()
    row = rows_of(tmp_path / "variant" / "episodes.jsonl")[0]
    with np.load(tmp_path / "variant" / row["file"]) as z:
        np.savez_compressed(tmp_path / "episodes" / "variant.npz", **z)
    with open(tmp_path / "episodes.jsonl", "a") as f:
        f.write(json.dumps(row | {"file": "episodes/variant.npz"}) + "\n")
    (tmp_path / "variant" / "episodes.jsonl").unlink()
    code, out = check(tmp_path, capsys)
    assert code == 1
    assert "episodes.jsonl: mixes original tasks and variants" in out


# --- everything that looks a row up as a variant ------------------------------------------------------------------

REFUSAL = "original LIBERO tasks"


def refusal_log(out_dir, suite="libero_10", indices=(0,)):
    """Original-tasks rows whose (suite, index) also names a variant."""
    rows = [{"suite": suite, "task_index": i, "task_name": EXPECTED[suite][i][0], "init_state_id": 0,
             "instruction": EXPECTED[suite][i][1]} for i in indices]
    write_originals(out_dir, rows, suite=suite, n=1, k_samples=4)
    return rows


def script(path, *argv):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(ROOT / "scripts" / path), *map(str, argv)], cwd=ROOT, env=env,
                          capture_output=True, text=True)


def assert_refused(done):
    assert done.returncode != 0, done.stdout
    assert REFUSAL in done.stderr, done.stderr[-1500:]


@pytest.mark.parametrize("name,extra", [("summarize_rollouts.py", ()), ("analyze_monitor.py", ()),
                                        ("analyze_time.py", ()), ("analyze_lead.py", ("--map", "MAP")),
                                        ("analyze_starts.py", ("--map", "MAP")),
                                        ("hpc/map_objects.py", ("--out", "OUT")),
                                        ("hpc/map_starts.py", ("--out", "OUT"))])
def test_the_scripts_that_read_a_rollout_directory_refuse_it(tmp_path, name, extra):
    refusal_log(tmp_path / "log")
    (tmp_path / "MAP").write_text("")
    assert_refused(script(name, tmp_path / "log", *[tmp_path / a if a.isupper() else a for a in extra]))


def test_one_original_row_after_variant_rows_is_enough_to_refuse():
    from redqueen.originals import refuse_original_tasks

    rows = [{"suite": "libero_10", "task_index": 3}, {"suite": "libero_10", "task_index": 4, "original_tasks": False}]
    refuse_original_tasks(rows, "a log")
    with pytest.raises(ValueError, match="libero_10 task_index 5"):
        refuse_original_tasks(rows + [{"suite": "libero_10", "task_index": 5, "original_tasks": True}], "a log")


def test_several_episodes_per_task_are_refused_for_being_originals_not_as_mixed_runs(tmp_path):
    write_originals(tmp_path / "log", original_rows("libero_10"), suite="libero_10")
    done = script("analyze_monitor.py", tmp_path / "log")
    assert_refused(done)
    assert "appears twice" not in done.stderr


def test_the_search_analysis_refuses_them(tmp_path):
    refusal_log(tmp_path / "run" / "uniform")
    assert_refused(script("analyze_search.py", tmp_path / "run"))


def test_the_search_loop_refuses_them_although_suite_and_index_match_its_batch(tmp_path):
    from redqueen.search_checks import match_round_rows

    rows = refusal_log(tmp_path)
    (variant,) = [s for s in load_scenarios(CLASSIFICATION)[0] if s.key == "libero_10/1"]
    logged = [dict(rows[0], original_tasks=True)]
    with pytest.raises(ValueError, match=REFUSAL):
        match_round_rows([variant], logged, "round 0 uniform")
    assert match_round_rows([variant], rows, "round 0") == [variant]  # rows of before the field are variants


def test_the_hook_comparison_refuses_them(tmp_path):
    refusal_log(tmp_path / "hooked")
    (tmp_path / "run.txt").write_text("run\n")
    (tmp_path / "ids.json").write_text("[0]\n")
    info = tmp_path / "unhooked" / "lerobot"
    info.mkdir(parents=True)
    (info / "eval_info.json").write_text(json.dumps(
        {"per_task": [{"task_group": "libero_10", "task_id": 0, "metrics": {"successes": [True]}}]}))
    assert_refused(script("compare_hooks.py", tmp_path))


def test_the_language_comparison_refuses_them(tmp_path):
    for arm in ("reworded", "original"):
        refusal_log(tmp_path / arm)
    (tmp_path / "run.txt").write_text("run\n")
    (tmp_path / "ids.json").write_text("[0]\n")
    assert_refused(script("compare_language.py", tmp_path))


# --- e0.sbatch ---------------------------------------------------------------------------------------------------

# As JOB_STUB in test_t2_language.py. FAIL names the step that exits 1.
E0_STUB = """
python() (
echo "$*" >> "$STUB_LOG"
case "$1" in
  scripts/hpc/run_eval.py) echo "red-queen logging: {}"; [ "$FAIL" = eval ] && exit 1;;
  scripts/check_logs.py) [ "$FAIL" = check ] && { echo "FAILED"; exit 1; }; echo "OK";;
esac
exit 0
)
""" + STUB_ENV[STUB_ENV.index("git() ("):]


def submit(tmp_path, task, **env):
    (tmp_path / "scripts" / "hpc").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text(E0_STUB)
    log = tmp_path / "python.log"
    log.write_text("")
    full = {"PATH": "/usr/bin:/bin", "STUB_LOG": str(log), "FAIL": "", "HOME": str(tmp_path),
            "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"), **env}
    if task is not None:
        full["SLURM_ARRAY_TASK_ID"] = str(task)
    done = subprocess.run(["bash", str(JOB)], cwd=tmp_path, env=full, capture_output=True, text=True)
    return done.returncode, log.read_text().splitlines(), done.stdout + done.stderr


@pytest.mark.parametrize("task,arm,suite,every,episodes", [
    (0, "P", "libero_spatial", 1, 10), (1, "P", "libero_object", 1, 10), (2, "P", "libero_goal", 1, 10),
    (3, "P", "libero_10", 1, 10), (4, "R", "libero_spatial", 10, 30), (5, "R", "libero_object", 10, 30),
    (6, "R", "libero_goal", 10, 30), (7, "R", "libero_10", 10, 30)])
def test_each_array_task_runs_one_arm_of_one_suite(tmp_path, task, arm, suite, every, episodes):
    # Stray names of the other jobs are ignored: the protocol is fixed in the script.
    rc, argv, out = submit(tmp_path, task, SEED="5", K="1", NAS="50", EVAL_SEED="7")
    assert rc == 0, out
    run = tmp_path / "out" / "e0" / "e0" / arm / suite
    ran, checked = argv
    assert checked == f"scripts/check_logs.py {run}"
    words = ran.split()
    assert words[:2] == ["scripts/hpc/run_eval.py", "--original-tasks"]
    pairs = dict(zip(words[2:12:2], words[3:12:2], strict=True))
    assert pairs == {"--log-dir": str(run), "--k-samples": "4", "--stable-steps": "10", "--run-tag": "e0",
                     "--experiment": "E0"}
    assert words[12:] == [
        "--policy.path=HuggingFaceVLA/smolvla_libero", f"--policy.n_action_steps={every}",
        "--env.type=libero_plus", f"--env.task={suite}", "--env.task_ids=[0,1,2,3,4,5,6,7,8,9]",
        "--eval.batch_size=1", f"--eval.n_episodes={episodes}", "--seed=1000", f"--output_dir={run}/lerobot"]
    record = (run / "run.txt").read_text().splitlines()
    for line in (f"run dir: {run}", f"submit dir: {tmp_path.resolve()}", "commit: c0ffee1234",
                 "lerobot commit: e581c1dabc", "libero-plus commit: e581c1dabc", f"arm: {arm}", f"suite: {suite}",
                 f"episodes per task: {episodes}", f"n_action_steps: {every}", "K: 4", "stable steps: 10",
                 "eval seed: 1000"):
        assert line in record and line in out


def test_n_sets_the_episodes_of_both_arms_and_keeps_the_trial_out_of_the_full_runs_directory(tmp_path):
    for task, arm, suite in ((0, "P", "libero_spatial"), (7, "R", "libero_10")):
        rc, argv, out = submit(tmp_path, task, N="2")
        assert rc == 0, out
        assert "--eval.n_episodes=2" in argv[0].split()
        assert argv[1] == f"scripts/check_logs.py {tmp_path}/out/e0/e0_n2/{arm}/{suite}"
    rc, argv, out = submit(tmp_path, 0)
    assert rc == 0, out
    assert argv[1] == f"scripts/check_logs.py {tmp_path}/out/e0/e0/P/libero_spatial"
    rc, argv, out = submit(tmp_path, 0, TAG="again")
    assert argv[1] == f"scripts/check_logs.py {tmp_path}/out/e0/again/P/libero_spatial"


def test_an_existing_run_directory_is_refused_even_an_empty_one(tmp_path):
    (tmp_path / "out" / "e0" / "e0" / "P" / "libero_goal").mkdir(parents=True)
    rc, argv, out = submit(tmp_path, 2)
    assert rc != 0 and not argv and "exists" in out
    assert not list((tmp_path / "out" / "e0" / "e0" / "P" / "libero_goal").iterdir())


@pytest.mark.parametrize("task,env,message", [
    (None, {}, "--array"), (8, {}, "0 to 7"), (0, {"N": "0"}, "N=0"), (0, {"N": "all"}, "N=all")])
def test_bad_settings_are_refused_before_a_directory_is_made(tmp_path, task, env, message):
    rc, argv, out = submit(tmp_path, task, **env)
    assert rc != 0 and not argv and message in out
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("failing,calls", [("eval", 1), ("check", 2)])
def test_a_failed_run_or_log_check_fails_the_job(tmp_path, failing, calls):
    rc, argv, out = submit(tmp_path, 1, FAIL=failing)
    assert rc != 0 and len(argv) == calls


def test_the_job_runs_end_to_end_and_its_own_log_check_passes(tmp_path):
    """e0.sbatch around the real run_eval.py, hooks, recorder and check_logs.py, on the fake LeRobot and LIBERO."""
    work = tmp_path / "work"
    (work / "scripts" / "hpc").mkdir(parents=True)
    for name in ("check_logs.py", "hpc/run_eval.py"):
        (work / "scripts" / name).symlink_to(ROOT / "scripts" / name)
    stub = f'python() ( "{sys.executable}" "$@" )\n' + STUB_ENV[STUB_ENV.index("git() ("):]
    (work / "scripts" / "hpc" / "env.sh").write_text(stub)
    for task, arm, suite, every in ((0, "P", "libero_spatial", 1), (7, "R", "libero_10", 10)):
        env = {**e0_site(tmp_path), "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"),
               "HOME": str(tmp_path), "N": "2", "SLURM_ARRAY_TASK_ID": str(task)}
        done = subprocess.run(["bash", str(JOB)], cwd=work, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stdout + done.stderr
        assert "OK: logs carry chunks, features and state" in done.stdout
        rows = rows_of(tmp_path / "out" / "e0" / "e0_n2" / arm / suite / "episodes.jsonl")
        assert collections.Counter((r["task_index"], r["init_state_id"]) for r in rows) == {
            (i, k): 1 for i in range(10) for k in (0, 1)}
        assert {(r["n_action_steps"], r["eval_seed"], r["experiment"], r["run_tag"], r["original_tasks"])
                for r in rows} == {(every, 1000, "E0", "e0_n2", True)}
