"""T4/4.1: the rollout job runs a fixed, recorded, non-overlapping set of scenarios.

What the fakes claim about the real stack, and where it comes from:
  SLURM         a job array sets SLURM_ARRAY_TASK_ID to the task's index and SLURM_ARRAY_TASK_COUNT to the number of
                tasks in *that* submission, so `--array=1` alone gives 1 (SLURM semantics, UNVERIFIED on this cluster;
                the job must not depend on it). A non-array job sets neither.
  lerobot-eval, lerobot, libero   `fake_site` from test_t2_language, with its own labels. What LeRobot does with
                --seed is not modelled: only that the job passes it and the rows record it.
`git` is a shell function (test_t1_hook_check.STUB_ENV); sample_ids, run_eval, the hooks, the recorder, check_logs and
summarize_rollouts are the real ones.
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from redqueen.recorder import EpisodeRecorder
from test_t0_check_logs import load_script, problem_lines, write_episode
from test_t0_job_scripts import called, run_sbatch
from test_t0_search_checks import rows_of
from test_t1_hook_check import STUB_ENV
from test_t2_language import fake_site, run_eval

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "scripts" / "sample_ids.py"
JOB = ROOT / "scripts" / "hpc" / "rollout.sbatch"
MANIFEST = json.loads((ROOT / "configs" / "exam_manifest.json").read_text())
# The manifest's keys carry 1-based task ids; lerobot's --env.task_ids are 0-based (P7).
LOOP_POOL = {int(k.split("/")[1]) - 1 for k in MANIFEST["loop_pool"]}
DEFECTIVE_INDICES = {1400, 1291}  # task ids 1401 and 1292
USABLE = LOOP_POOL - DEFECTIVE_INDICES


def sample(*args):
    return subprocess.run([sys.executable, str(SAMPLE), *map(str, args)], cwd=ROOT, capture_output=True, text=True,
                          env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"})


def drawn(*args):
    done = sample(*args)
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout)


# --- sample_ids.py --drop-defective -------------------------------------------------------------------------------

def test_two_shards_of_everything_are_disjoint_and_hold_exactly_the_663_usable_ids():
    assert len(USABLE) == 663 and DEFECTIVE_INDICES <= LOOP_POOL
    first, second = (drawn("--n-all", "--drop-defective", "--shard", f"{i}/2") for i in (0, 1))
    assert (len(first), len(second)) == (332, 331)
    assert not set(first) & set(second)
    assert set(first) | set(second) == USABLE


def test_the_dropped_ids_are_listed_on_stderr_and_only_when_asked():
    done = sample("--n-all", "--drop-defective")
    assert done.returncode == 0, done.stderr
    listed = [ln for ln in done.stderr.splitlines() if ln.startswith("excluded ")]
    assert [ln.split(":")[0] for ln in listed] == [
        "excluded libero_10/1292 (registry index 1291)", "excluded libero_10/1401 (registry index 1400)"]
    plain = sample("--n-all")
    assert set(json.loads(plain.stdout)) == LOOP_POOL and "excluded" not in plain.stderr


def test_an_id_to_drop_that_the_pool_lacks_stops_the_draw(tmp_path):
    manifest = dict(MANIFEST, loop_pool=[k for k in MANIFEST["loop_pool"] if k != "libero_10/1401"])
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    done = sample("--manifest", path, "--drop-defective")
    assert done.returncode != 0 and not done.stdout
    assert "defective ids not in the libero_10 loop pool: ['libero_10/1401']" in done.stderr


def test_more_than_the_usable_pool_cannot_be_asked_for():
    assert set(drawn("--n", 663, "--drop-defective")) == USABLE
    done = sample("--n", 664, "--drop-defective")
    assert done.returncode != 0 and not done.stdout
    assert "--n 664 is above the 663 scenarios left" in done.stderr
    assert len(drawn("--n", 1000)) == 665  # without the flag the draw is capped, as before


def test_the_validation_split_holds_no_defective_id_and_is_not_refused():
    assert len(drawn("--split", "validation", "--n-all", "--drop-defective")) == 150


# --- rollout.sbatch -----------------------------------------------------------------------------------------------

def job_dir(tmp_path, run=True):
    """A scratch submit directory and the environment the job runs in, with the real scripts around fake lerobot.

    run=False keeps the real sampler but only logs the run_eval.py line, for tests about which ids a job draws."""
    work = tmp_path / "work"
    (work / "scripts" / "hpc").mkdir(parents=True)
    for name in ("sample_ids.py", "check_logs.py", "summarize_rollouts.py", "hpc/run_eval.py"):
        (work / "scripts" / name).symlink_to(ROOT / "scripts" / name)
    (work / "configs").symlink_to(ROOT / "configs")
    git = STUB_ENV[STUB_ENV.index("git() ("):]
    python = f'"{sys.executable}" "$@"'
    if not run:
        python = f'case "$1" in scripts/sample_ids.py) {python};; scripts/hpc/*) echo "$*" >> "$FAKE_CALLS";; esac'
    (work / "scripts" / "hpc" / "env.sh").write_text(f"python() ( {python} )\n" + git)
    return work, {**fake_site(tmp_path), "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"),
                  "HOME": str(tmp_path)}


def submit(work, env, task=None, count=None, **settings):
    """One job: array task `task` of a submission with `count` tasks, or a non-array job when task is None."""
    full = {**env, **settings}
    for name in ("SLURM_ARRAY_TASK_ID", "SLURM_ARRAY_TASK_COUNT"):
        full.pop(name, None)
    if task is not None:
        full |= {"SLURM_ARRAY_TASK_ID": str(task), "SLURM_ARRAY_TASK_COUNT": str(count)}
    return subprocess.run(["bash", str(JOB)], cwd=work, env=full, capture_output=True, text=True)


def lerobot_calls(env):
    path = Path(env["FAKE_CALLS"])
    return path.read_text().splitlines() if path.exists() else []


def test_job_two_shards_run_disjoint_recorded_ids_with_the_seed_on_every_row(tmp_path):
    work, env = job_dir(tmp_path)
    tag = tmp_path / "out" / "rollouts" / "prove"
    ids = {}
    for i in (0, 1):
        done = submit(work, env, task=i, count=2, NSHARDS="2", N="16", TAG="prove")
        assert done.returncode == 0, done.stdout + done.stderr
        shard = tag / f"shard{i}"
        ids[i] = json.loads((shard / "ids.json").read_text())
        rows = rows_of(shard / "episodes.jsonl")
        assert [r["task_index"] for r in rows] == ids[i]
        assert {(r["experiment"], r["eval_seed"], r["k_samples"], r["stable_steps"], r["run_tag"]) for r in rows} == {
            ("E1", 1000, 4, 10, "prove")}
        assert all("--seed=1000" in r["lerobot_args"].split() for r in rows)
        assert len((shard / "variants.tsv").read_text().splitlines()) == 8
        record = (shard / "run.txt").read_text().splitlines()
        for line in ("commit: c0ffee1234", "lerobot commit: e581c1dabc", "split: loop_pool", "n requested: 16",
                     f"shard: {i} of 2", "variants in this shard: 8", "sample seed: 0", "eval seed: 1000",
                     "n_action_steps: 10", "K: 4", "stable steps: 10", f"submit dir: {work.resolve()}"):
            assert line in record and line in done.stdout.splitlines()
        assert "excluded libero_10/1401 (registry index 1400)" in done.stderr
        assert "checked 8 of 8 episodes" in done.stdout
    assert [len(ids[0]), len(ids[1])] == [8, 8] and not set(ids[0]) & set(ids[1])
    assert set(ids[0]) | set(ids[1]) == set(drawn("--n", 16, "--drop-defective"))
    calls = lerobot_calls(env)
    assert all("--seed=1000" in call.split() and "--experiment" not in call for call in calls)  # ours, not lerobot's


def test_job_resubmitted_shard_draws_the_same_ids_and_refuses_to_reuse_its_directory(tmp_path):
    work, env = job_dir(tmp_path, run=False)
    shard = tmp_path / "out" / "rollouts" / "full" / "shard1"
    settings = {"NSHARDS": "2", "N": "all", "TAG": "full"}
    assert submit(work, env, task=1, count=2, **settings).returncode == 0
    first_ids = (shard / "ids.json").read_text()
    assert len(json.loads(first_ids)) == 331 and set(json.loads(first_ids)) <= USABLE

    again = submit(work, env, task=1, count=1, **settings)  # --array=1: SLURM reports one task
    assert again.returncode != 0 and f"{shard} exists" in again.stderr
    assert len(lerobot_calls(env)) == 1 and (shard / "ids.json").read_text() == first_ids
    assert sorted(p.name for p in shard.parent.iterdir()) == ["shard1"]

    shutil.move(shard, tmp_path / "set_aside")
    done = submit(work, env, task=1, count=1, **settings)
    assert done.returncode == 0, done.stdout + done.stderr
    assert (shard / "ids.json").read_text() == first_ids


@pytest.mark.parametrize("task,settings,message", [
    (0, {}, "set NSHARDS"),                               # the shard count is never inferred from the array
    (2, {"NSHARDS": "2"}, "shard 2 is outside NSHARDS=2"),
    (0, {"NSHARDS": "0"}, "NSHARDS=0 is not a positive integer"),
    (0, {"NSHARDS": "two"}, "NSHARDS=two is not a positive integer"),
    (None, {"NSHARDS": "2"}, "without a job array"),
    (1, {"NSHARDS": "2", "N": "1"}, "no variants"),       # N below the shard count
    (0, {"NSHARDS": "2", "N": "664"}, "above the 663 scenarios left"),
])
def test_job_refuses_settings_before_it_creates_a_directory_or_runs(tmp_path, task, settings, message):
    work, env = job_dir(tmp_path)
    done = submit(work, env, task=task, count=2, **settings)
    assert done.returncode != 0 and message in done.stderr
    assert not lerobot_calls(env) and not list((tmp_path / "out").rglob("shard*"))


def test_job_refuses_an_existing_shard_directory_even_an_empty_one(tmp_path):
    (tmp_path / "out" / "rollouts" / "t" / "shard0").mkdir(parents=True)
    rc, lines = run_sbatch(tmp_path, "rollout.sbatch", TAG="t")
    assert rc != 0 and not called(lines, "scripts/hpc/run_eval.py")
    assert sorted(p.name for p in (tmp_path / "out" / "rollouts" / "t").iterdir()) == ["shard0"]


def test_job_passes_the_eval_seed_and_the_defective_flag(tmp_path):
    rc, lines = run_sbatch(tmp_path, "rollout.sbatch", EVAL_SEED="7", SEED="3")
    assert rc == 0
    (run,) = called(lines, "scripts/hpc/run_eval.py")
    assert "--seed=7" in lines[run].split() and "--experiment E1" in lines[run]
    draws = [lines[i] for i in called(lines, "scripts/sample_ids.py")]
    assert draws and all("--drop-defective" in d and "--seed 3" in d and "--shard 0/1" in d for d in draws)


def test_job_run_txt_records_a_non_default_eval_seed(tmp_path):
    rc, _ = run_sbatch(tmp_path, "rollout.sbatch", EVAL_SEED="7", SEED="3", TAG="t")
    assert rc == 0
    record = (tmp_path / "out" / "rollouts" / "t" / "shard0" / "run.txt").read_text().splitlines()
    assert "eval seed: 7" in record and "sample seed: 3" in record


def test_job_fails_when_lerobot_eval_fails_after_logging_and_does_not_summarise(tmp_path):
    # A crash that leaves finished episodes behind: check_logs would pass them, so only lerobot-eval's exit status
    # can fail the job. The exit status 3 and its message are made up; no LeRobot behaviour is claimed.
    work, env = job_dir(tmp_path)
    with open(tmp_path / "site" / "fake_lerobot_eval.py", "a") as f:
        f.write("\n\n_run_all = main\n\ndef main():\n    _run_all()\n    print('fake crash', flush=True)\n"
                "    return 3\n")
    done = submit(work, env, task=0, count=1, NSHARDS="1", N="2", TAG="t")
    assert done.returncode != 0
    assert len(rows_of(tmp_path / "out" / "rollouts" / "t" / "shard0" / "episodes.jsonl")) == 2
    assert "fake crash" in done.stdout.splitlines()  # the tail of eval.log reaches the job's output
    assert "all valid" not in done.stdout  # summarize_rollouts.py did not run


# --- run_eval.py ----------------------------------------------------------------------------------------------------

def test_run_eval_records_a_seed_without_calling_the_log_e1(tmp_path):
    # The T1 and T2 jobs pass --seed and no --experiment; the E1 case is the end-to-end job test above.
    done, _ = run_eval(tmp_path, "--seed=8", "--log-dir", str(tmp_path / "log"))
    assert done.returncode == 0, done.stderr
    (row,) = rows_of(tmp_path / "log" / "episodes.jsonl")
    assert row["eval_seed"] == 8 and "experiment" not in row


# --- check_logs.py on E1 rows ---------------------------------------------------------------------------------------

def e1_run(out_dir, seeds, experiment="E1", defect=None, task0=0):
    """One shard written by the real recorder; row i was run with seeds[i] (None: neither field nor --seed)."""
    rec = EpisodeRecorder(out_dir, {"run_tag": "e1"}, hold=1)
    for i, seed in enumerate(seeds):
        args = "--policy.n_action_steps=10"
        rec.run_meta = {"run_tag": "e1", "lerobot_args": args}
        if experiment:
            rec.run_meta |= {"experiment": experiment, "control_freq": 20.0, "gpu": "Fake GPU"}
        if seed is not None:
            rec.run_meta |= {"eval_seed": seed, "lerobot_args": f"{args} --seed={seed}"}
        write_episode(rec, task=task0 + i, seed=task0 + i, defect=defect if i == 1 else None)


def check(path, capsys):
    rc = load_script().main([str(path)])
    return rc, capsys.readouterr().out


def test_check_logs_passes_an_e1_run_with_one_seed_and_prints_it(tmp_path, capsys):
    e1_run(tmp_path / "shard0", [1000, 1000])
    e1_run(tmp_path / "shard1", [1000], task0=10)
    rc, out = check(tmp_path, capsys)
    assert rc == 0, out
    assert "eval_seed in shard0/episodes.jsonl: 1000 2" in out.splitlines()


@pytest.mark.parametrize("seeds,message", [
    ([None, None], "2 of 2 E1 rows lack eval_seed"),
    ([1000, None, 1000], "1 of 3 E1 rows lack eval_seed"),
    ([1000, 1001], "more than one eval_seed in one log"),
])
def test_check_logs_fails_an_e1_log_that_lacks_or_mixes_seeds(tmp_path, capsys, seeds, message):
    e1_run(tmp_path / "shard0", seeds)
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any(message in p for p in problem_lines(out)), out


def test_check_logs_fails_e1_shards_that_were_run_with_different_seeds(tmp_path, capsys):
    e1_run(tmp_path / "shard0", [1000, 1000])
    e1_run(tmp_path / "shard1", [7], task0=10)
    rc, out = check(tmp_path, capsys)
    assert rc == 1
    (problem,) = problem_lines(out)
    assert "eval_seed differs between the E1 logs" in problem and "1000, 7" in problem


def test_check_logs_fails_an_e1_log_with_empty_features(tmp_path, capsys):
    e1_run(tmp_path, [1000, 1000], defect="no_features")
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any("no VLM features captured" in p for p in problem_lines(out))


def test_check_logs_still_passes_older_rollout_rows_and_unmarked_rows_of_two_seeds(tmp_path, capsys):
    e1_run(tmp_path / "old", [None, None], experiment=None)          # a rollout from before T4
    e1_run(tmp_path / "t2a", [1000], experiment=None, task0=10)      # other jobs' rows are not asked to agree
    e1_run(tmp_path / "t2b", [7], experiment=None, task0=20)
    rc, out = check(tmp_path, capsys)
    assert rc == 0, out


def test_check_logs_gives_e1_rows_no_old_log_exemption(tmp_path, capsys):
    # Old search logs with neither field pass; no E1 row predates the seed, so one without either is broken.
    rec = EpisodeRecorder(tmp_path, {"experiment": "E1"}, hold=1)
    write_episode(rec, task=0, seed=0)
    rc, out = check(tmp_path, capsys)
    assert rc == 1 and any("1 of 1 E1 rows lack eval_seed" in p for p in problem_lines(out)), out
