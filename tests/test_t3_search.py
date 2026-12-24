"""T3 step 3.1: the E2 search leaves out the defective ids and passes one rollout seed to every `lerobot-eval` call.

Index convention: DEFECTIVE names 1-based task ids (task_classification.json); --env.task_ids and the logged
`task_index` are 0-based registry indices, one lower. So task id 1401 must never appear as index 1400, and 1292 never
as index 1291.

The search tests run the real scripts/hpc/search.py with the stand-in for `lerobot-eval` of
tests/test_t0_search_checks.py (RUNNER), whose claims about LeRobot are labelled there.
"""
import hashlib
import json
import os
import subprocess
import sys

import pytest
from test_t0_check_logs import load_script, problem_lines, write_episode
from test_t0_search_checks import ROOT, RUNNER, rows_of, run_search
from test_t2_language import load

from redqueen.adversary import ThompsonAdversary, UniformSampler
from redqueen.recorder import EpisodeRecorder
from redqueen.scenarios import Scenario
from redqueen.splits import DEFECTIVE, drop_defective, load_split

MANIFEST = ROOT / "configs" / "exam_manifest.json"
CLASSIFICATION = ROOT / "configs" / "task_classification.json"
ARMS = ("adversary", "uniform")


def split_pool(split="loop_pool"):
    return [s for s in load_split(split, MANIFEST, CLASSIFICATION) if s.suite == "libero_10"]


def arm_rows(out):
    return {arm: rows_of(out / arm / "episodes.jsonl") for arm in ARMS}


def argv_of(path):
    return [json.loads(x) for x in open(path)]


# --- drop_defective ----------------------------------------------------------------------------------------------


def test_the_two_defective_scenarios_leave_the_loop_pool_and_nothing_else_does():
    pool = split_pool()
    kept, dropped = drop_defective(pool, "libero_10", "loop_pool")
    assert [s.task_id for s in dropped] == [1292, 1401]
    assert set(pool) - set(kept) == set(dropped) and len(kept) == len(pool) - 2
    # P7: the neighbours of both ids that the loop pool holds stay (1400 and 1293 are validation scenarios).
    assert {1290, 1291, 1399} <= {s.task_id for s in kept}


@pytest.mark.parametrize("cls", [UniformSampler, ThompsonAdversary])
def test_neither_sampler_ever_proposes_a_defective_id_even_when_it_runs_out(cls):
    kept, _ = drop_defective(split_pool(), "libero_10", "loop_pool")
    sampler = cls(kept, seed=3)
    proposed = sampler.propose(len(kept) + 10)
    indices = {s.registry_index for s in proposed}
    assert len(proposed) == len(kept) and sampler.propose(1) == []
    assert not {1400, 1291} & indices
    assert {1289, 1290, 1398} <= indices


@pytest.mark.parametrize("gone", [1292, 1401])
def test_a_defective_id_missing_from_the_unfiltered_loop_pool_raises(gone):
    pool = [s for s in split_pool() if s.task_id != gone]
    with pytest.raises(ValueError, match=f"libero_10/{gone}"):
        drop_defective(pool, "libero_10", "loop_pool")


def test_the_same_ids_in_another_suite_are_other_scenarios():
    pool = [Scenario("libero_goal", i, f"t{i}", "Language Instructions", 1) for i in (1292, 1293, 1401)]
    assert drop_defective(pool, "libero_goal", "loop_pool") == (pool, [])


def test_the_validation_split_holds_neither_and_is_left_alone():
    pool = split_pool("validation")
    assert drop_defective(pool, "libero_10", "validation") == (pool, [])


# --- language_ids.py ---------------------------------------------------------------------------------------------


# sha256[:16] of the script's output at 607f8bd, before the ids moved into redqueen/splits.py.
@pytest.mark.parametrize("n, seed, digest", [
    (10, 1, "32d90e65e7163d45"), (60, 1, "b406d552a9c23a35"), (60, 7, "aee398f4c09ff952"), (70, 3, "fd06212229c1ef3d"),
])
def test_language_ids_output_is_unchanged(n, seed, digest):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    p = subprocess.run([sys.executable, "scripts/language_ids.py", "--n", str(n), "--seed", str(seed)],
                       cwd=ROOT, env=env, capture_output=True, check=True)
    assert hashlib.sha256(p.stdout).hexdigest()[:16] == digest


def test_language_ids_and_the_search_share_one_definition():
    assert load(ROOT / "scripts" / "language_ids.py").DEFECTIVE is DEFECTIVE


# --- search.py ---------------------------------------------------------------------------------------------------


def test_both_arms_run_out_the_pool_without_the_defective_ids(tmp_path):
    indices = {s.registry_index for s in split_pool()}
    assert len(indices) == 665
    out = tmp_path / "run"
    p = run_search(tmp_path, out, flags=("--rounds", "3", "--batch", "221"))  # 3 x 221 = 663 = 665 - 2
    assert p.returncode == 0, p.stderr[-1500:]
    for rows in arm_rows(out).values():
        assert len(rows) == 663
        assert {r["task_index"] for r in rows} == indices - {1400, 1291}
    assert f"excluded libero_10/1292 (registry index 1291): {DEFECTIVE['libero_10/1292']}" in p.stdout
    assert f"excluded libero_10/1401 (registry index 1400): {DEFECTIVE['libero_10/1401']}" in p.stdout
    assert json.loads((out / "meta.json").read_text())["pool_size"] == 663


def test_the_budget_is_checked_against_the_pool_without_them(tmp_path):
    p = run_search(tmp_path, tmp_path / "run", flags=("--rounds", "1", "--batch", "664"))
    assert p.returncode != 0 and "pool has 663 scenarios" in p.stderr


@pytest.mark.parametrize("flags", [("--families", "Light Conditions"), ("--levels", "1"), ("--split", "validation")])
def test_a_filter_or_split_that_leaves_the_ids_out_still_runs(tmp_path, flags):
    p = run_search(tmp_path, tmp_path / "run", flags=flags)
    assert p.returncode == 0, p.stderr[-1500:]


def test_every_round_of_both_arms_gets_the_eval_seed_and_records_it(tmp_path):
    out, argv_log = tmp_path / "run", tmp_path / "argv.jsonl"
    p = run_search(tmp_path, out, flags=("--rounds", "3", "--seed", "7", "--eval-seed", "4321"),
                   env={"ARGV_LOG": str(argv_log)})
    assert p.returncode == 0, p.stderr[-1500:]
    calls = argv_of(argv_log)
    assert len(calls) == 6  # 3 rounds x 2 arms
    for argv in calls:
        assert [a for a in argv if a.startswith("--seed")] == ["--seed=4321"]
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["seed"], meta["eval_seed"]) == (7, 4321)
    for k, (arm, rows) in enumerate(arm_rows(out).items()):
        assert len(rows) == 9
        for row in rows:
            # The logged string is what this row's own call was given, without the output path.
            given = [a for a in calls[2 * row["round"] + k][1:] if not a.startswith("--output_dir")]
            assert row["arm"] == arm and row["eval_seed"] == 4321
            assert row["lerobot_args"] == " ".join(given)


def ids_per_call(tmp_path, name, *flags):
    """The --env.task_ids argument of each `lerobot-eval` call of one run, in call order."""
    log = tmp_path / f"{name}.argv.jsonl"
    p = run_search(tmp_path, tmp_path / name, flags=flags, env={"ARGV_LOG": str(log)})
    assert p.returncode == 0, p.stderr[-1500:]
    return [a for argv in argv_of(log) for a in argv if a.startswith("--env.task_ids=")]


def test_the_samplers_are_seeded_by_seed_and_not_by_eval_seed(tmp_path):
    base = ids_per_call(tmp_path, "base", "--seed", "7", "--eval-seed", "4321")
    assert len(base) == 4  # 2 rounds x 2 arms
    assert ids_per_call(tmp_path, "eval", "--seed", "7", "--eval-seed", "99") == base
    other = ids_per_call(tmp_path, "seed", "--seed", "8", "--eval-seed", "4321")
    for arm in (0, 1):  # calls alternate: adversary, uniform
        assert other[arm::2] != base[arm::2]


def test_without_the_flag_every_call_gets_eval_seed_1000(tmp_path):
    out, argv_log = tmp_path / "run", tmp_path / "argv.jsonl"
    p = run_search(tmp_path, out, env={"ARGV_LOG": str(argv_log)})
    assert p.returncode == 0, p.stderr[-1500:]
    assert [[a for a in argv if a.startswith("--seed")] for argv in argv_of(argv_log)] == [["--seed=1000"]] * 4
    assert json.loads((out / "meta.json").read_text())["eval_seed"] == 1000


# --- check_logs.py on search rows --------------------------------------------------------------------------------


def searched(seed, ids="[3]", args=None):
    """The settings search.py puts on a row, written by hand; `args` replaces the seed part of lerobot_args."""
    args = f"--seed={seed}" if args is None else args
    return {"experiment": "E2", "seed": 0, "eval_seed": seed,
            "lerobot_args": f"--env.task_ids={ids} --eval.batch_size=1 {args}"}


# A search row as search.py wrote it at 607f8bd, before this step: neither eval_seed nor lerobot_args.
OLD_SEARCH_ROW = {"experiment": "E2", "seed": 0, "original_language": False}


def check_rows(tmp_path, capsys, metas):
    """check_logs.py on one log with one complete episode per entry of `metas`, that row's run settings."""
    rec = EpisodeRecorder(tmp_path, {}, hold=1)
    for i, meta in enumerate(metas):
        rec.run_meta = meta  # read when the episode is written, as search.py's per-round changes are
        write_episode(rec, task=i, seed=i)
    rc = load_script().main([str(tmp_path)])
    return rc, capsys.readouterr().out


def test_a_search_log_with_one_eval_seed_passes_and_prints_it(tmp_path, capsys):
    rc, out = check_rows(tmp_path, capsys, [searched(1000), searched(1000), searched(1000, ids="[8]")])
    assert rc == 0, out
    assert "eval_seed in episodes.jsonl: 1000 3" in out.splitlines()


@pytest.mark.parametrize("args", ["--seed=10001", "--seed=100", "--x--seed=1000", "--seed=1000 --seed=7", ""])
def test_a_search_row_whose_lerobot_args_do_not_hold_its_eval_seed_fails(tmp_path, capsys, args):
    rc, out = check_rows(tmp_path, capsys, [searched(1000), searched(1000), searched(1000, args=args)])
    problems = problem_lines(out)
    assert rc == 1 and len(problems) == 1
    assert "1 of 3" in problems[0] and "--seed=<eval_seed>" in problems[0]


def test_a_search_row_with_eval_seed_but_no_lerobot_args_fails(tmp_path, capsys):
    bare = {k: v for k, v in searched(1000).items() if k != "lerobot_args"}
    rc, out = check_rows(tmp_path, capsys, [searched(1000), bare])
    problems = problem_lines(out)
    assert rc == 1 and len(problems) == 1 and "1 of 2" in problems[0] and "--seed=<eval_seed>" in problems[0]


def test_a_search_log_with_two_eval_seeds_fails(tmp_path, capsys):
    rc, out = check_rows(tmp_path, capsys, [searched(1000), searched(1000), searched(77)])
    problems = problem_lines(out)
    assert rc == 1 and len(problems) == 1 and "more than one eval_seed" in problems[0]
    assert "eval_seed in episodes.jsonl: 1000 2, 77 1" in out.splitlines()


@pytest.mark.parametrize("bad_at", [0, 2])
def test_a_search_log_that_mixes_rows_with_and_without_eval_seed_fails(tmp_path, capsys, bad_at):
    metas = [searched(1000), searched(1000)]
    metas.insert(bad_at, OLD_SEARCH_ROW)
    rc, out = check_rows(tmp_path, capsys, metas)
    problems = problem_lines(out)
    assert rc == 1 and len(problems) == 1 and "1 of 3 search rows lack eval_seed" in problems[0]
    assert "eval_seed in episodes.jsonl: 1000 2, not recorded 1" in out.splitlines()


def test_search_rows_with_lerobot_args_but_no_eval_seed_fail(tmp_path, capsys):
    lost = {k: v for k, v in searched(1000).items() if k != "eval_seed"}  # no older search logged lerobot_args
    rc, out = check_rows(tmp_path, capsys, [lost, lost])
    problems = problem_lines(out)
    assert rc == 1 and len(problems) == 1 and "2 of 2 search rows lack eval_seed" in problems[0]


def test_a_search_log_from_before_the_field_still_passes_and_says_so(tmp_path, capsys):
    rc, out = check_rows(tmp_path, capsys, [OLD_SEARCH_ROW, OLD_SEARCH_ROW])
    assert rc == 0, out
    assert "eval_seed in episodes.jsonl: not recorded 2" in out.splitlines()


@pytest.mark.parametrize("lerobot_args", ["--seed=1000 --eval.batch_size=1", "--eval.batch_size=1"])
def test_rows_of_the_other_jobs_are_not_asked_for_an_eval_seed(tmp_path, capsys, lerobot_args):
    # run_eval.py rows (rollout, hook_check, language_check) have run_tag and no `experiment`.
    rc, out = check_rows(tmp_path, capsys, [{"run_tag": "t", "lerobot_args": lerobot_args}] * 2)
    assert rc == 0, out
    assert "eval_seed" not in out


def test_the_rows_search_py_writes_satisfy_the_seed_check(tmp_path, capsys):
    out = tmp_path / "run"
    p = run_search(tmp_path, out, flags=("--eval-seed", "4321"))
    assert p.returncode == 0, p.stderr[-1500:]
    for arm in ARMS:
        load_script().main([str(out / arm)])  # fails on chunks, which the stand-in does not record
        printed = capsys.readouterr().out
        assert "eval_seed in episodes.jsonl: 4321 6" in printed.splitlines()
        assert not [ln for ln in problem_lines(printed) if "eval_seed" in ln]


# --- search.sbatch -----------------------------------------------------------------------------------------------


@pytest.mark.parametrize("job_env, eval_seed", [({}, 1000), ({"EVAL_SEED": "77"}, 77)])
def test_the_job_passes_eval_seed_and_prints_it_with_the_excluded_ids(tmp_path, job_env, eval_seed):
    """search.sbatch under bash, with `python` running the real search.py and every other script a no-op."""
    (tmp_path / "scripts" / "hpc").mkdir(parents=True)
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text("")
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    (tmp_path / "runner.py").write_text(RUNNER)
    (tmp_path / "bin").mkdir()
    stub = tmp_path / "bin" / "python"
    stub.write_text("#!/usr/bin/env bash\n"
                    'if [ "$1" = scripts/hpc/search.py ]; then\n'
                    f'  shift; exec {sys.executable} {tmp_path / "runner.py"} "$@" --raw-language\n'
                    "fi\n")
    stub.chmod(0o755)
    argv_log = tmp_path / "argv.jsonl"
    env = {"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "PYTHONPATH": str(ROOT), "HOME": str(tmp_path),
           "RQ_OUT": str(tmp_path / "out"), "FAKE_MODE": "ok", "FAKE_BAD_CALL": "0", "ARGV_LOG": str(argv_log),
           "ROUNDS": "2", "BATCH": "3", "SEED": "5", "TAG": "t", **job_env}
    p = subprocess.run(["bash", str(ROOT / "scripts" / "hpc" / "search.sbatch")], cwd=tmp_path, env=env,
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stdout[-1500:] + p.stderr[-1500:]
    assert [[a for a in argv if a.startswith("--seed")] for argv in argv_of(argv_log)] == [[f"--seed={eval_seed}"]] * 4
    meta = json.loads((tmp_path / "out" / "search" / "t" / "meta.json").read_text())
    assert (meta["seed"], meta["eval_seed"]) == (5, eval_seed)
    printed = p.stdout.splitlines()
    assert f"seeds: samplers 5, lerobot-eval {eval_seed}" in printed
    assert [ln.split(" (")[0] for ln in printed if ln.startswith("excluded ")] == [
        "excluded libero_10/1292", "excluded libero_10/1401"]
