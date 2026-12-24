"""check_logs.py checks every episode, each against the file of its own run.

Runs are written by the real EpisodeRecorder (the same writer the cluster uses), so the arrays and file names
are what the checker meets in practice. Source of the file naming: redqueen/recorder.py writes
`episodes/{suite}_{task_index}_{n:05d}.npz` with n restarting at 0 in every recorder, which is why two arms
hold files with identical names (P12).
"""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from redqueen.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "check_logs.py"
K, HORIZON, DIM, FEAT = 4, 10, 7, 6


def load_script():
    spec = importlib.util.spec_from_file_location("check_logs_under_test", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write_episode(rec, task, seed, defect=None):
    """One episode of 3 calls and 5 steps. `defect` breaks exactly one thing the checker looks for."""
    rng = np.random.default_rng(seed)
    rec.start({"suite": "libero_10", "task_index": task}, success_at_reset=False, state0=np.zeros(4))
    for _ in range(3):
        chunks = rng.normal(size=(K, HORIZON, DIM))
        if defect == "identical":
            chunks[:] = chunks[0]
        feature = None if defect == "no_features" else rng.normal(size=FEAT) + 5.0
        rec.add_chunk(chunks, feature)
    for t in range(5):
        rec.add_step(np.zeros(DIM), rng.normal(size=4), t == 4, think_s=0.01 * (t + 1))
    rec.finish()


def write_run(out_dir, n_episodes, broken=None, defect="no_features", task0=0):
    """Episode `broken` (0-based position) carries `defect`; each episode has its own task and seed."""
    rec = EpisodeRecorder(out_dir, {"run_tag": Path(out_dir).name}, hold=1)
    for i in range(n_episodes):
        write_episode(rec, task=task0 + i, seed=1000 * task0 + i, defect=defect if i == broken else None)


def problem_lines(out):
    """Lines listed under FAILED, one per problem."""
    assert "FAILED" in out, out
    return [ln.strip() for ln in out.split("FAILED", 1)[1].splitlines() if ln.strip()]


def test_defect_in_the_sixth_episode_is_reported(tmp_path, capsys):
    write_run(tmp_path, 8, broken=5)
    rc = load_script().main([str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 1
    problems = problem_lines(out)
    assert len(problems) == 1 and "libero_10_5_00005.npz" in problems[0] and "no VLM features" in problems[0]
    assert "checked 8 of 8 episodes" in out


def test_clean_run_checks_every_episode_and_exits_zero(tmp_path, capsys):
    write_run(tmp_path, 8)
    rc = load_script().main([str(tmp_path)])
    out = capsys.readouterr().out
    assert rc == 0 and "OK" in out and "FAILED" not in out
    assert "checked 8 of 8 episodes" in out
    assert all(f"libero_10_{i}_{i:05d}.npz" in out for i in range(8))


def test_arms_with_identically_named_files_are_each_checked_against_their_own(tmp_path, capsys):
    # Both arms hold episodes/libero_10_3_00000.npz. Arm "b" sorts after "a", so the old lookup (first directory
    # holding a file of that name) read a's file for b's row.
    write_run(tmp_path / "a", 1, task0=3)
    write_run(tmp_path / "b", 1, task0=3, broken=0, defect="identical")
    assert (tmp_path / "a/episodes/libero_10_3_00000.npz").exists()  # same name in both arms
    assert (tmp_path / "b/episodes/libero_10_3_00000.npz").exists()
    rc = load_script().main([str(tmp_path)])
    problems = problem_lines(capsys.readouterr().out)
    assert rc == 1
    assert len(problems) == 1 and str(Path("b/episodes/libero_10_3_00000.npz")) in problems[0]
    assert "identical" in problems[0]


def test_only_the_broken_arm_is_reported_when_it_sorts_first(tmp_path, capsys):
    # Old lookup read a's broken file for both rows: two problems, one of them blamed on b. Now exactly one.
    write_run(tmp_path / "a", 1, task0=3, broken=0, defect="no_features")
    write_run(tmp_path / "b", 1, task0=3)
    rc = load_script().main([str(tmp_path)])
    problems = problem_lines(capsys.readouterr().out)
    assert rc == 1
    assert len(problems) == 1 and str(Path("a/episodes/libero_10_3_00000.npz")) in problems[0]


def test_max_episodes_is_an_explicit_cap_and_is_printed(tmp_path, capsys):
    write_run(tmp_path, 8, broken=5)
    rc = load_script().main([str(tmp_path), "--max-episodes", "5"])
    out = capsys.readouterr().out
    assert rc == 0  # the defect is past the cap: that is what an explicit cap means
    assert "checked 5 of 8 episodes" in out and "--max-episodes 5" in out


def test_a_row_whose_file_is_missing_is_a_problem(tmp_path, capsys):
    write_run(tmp_path, 3)
    (tmp_path / "episodes/libero_10_1_00001.npz").unlink()
    rc = load_script().main([str(tmp_path)])
    problems = problem_lines(capsys.readouterr().out)
    assert rc == 1 and len(problems) == 1
    assert "libero_10_1_00001.npz" in problems[0] and "missing" in problems[0]


def test_an_unreadable_or_incomplete_file_is_reported_and_later_episodes_are_still_checked(tmp_path, capsys):
    write_run(tmp_path, 3, broken=2)
    np.savez(tmp_path / "episodes/libero_10_0_00000.npz", chunks=np.zeros((1, K, HORIZON, DIM)))  # lacks 3 arrays
    (tmp_path / "episodes/libero_10_1_00001.npz").write_bytes(b"not a zip")
    rc = load_script().main([str(tmp_path)])
    problems = problem_lines(capsys.readouterr().out)
    assert rc == 1 and len(problems) == 3
    assert "libero_10_0_00000.npz" in problems[0] and "libero_10_1_00001.npz" in problems[1]
    assert "libero_10_2_00002.npz" in problems[2] and "no VLM features" in problems[2]


def test_an_empty_episodes_file_next_to_a_good_one_is_a_problem(tmp_path, capsys):
    write_run(tmp_path / "a", 2)
    (tmp_path / "b").mkdir()
    (tmp_path / "b/episodes.jsonl").write_text("")
    rc = load_script().main([str(tmp_path)])
    problems = problem_lines(capsys.readouterr().out)
    assert rc == 1 and len(problems) == 1 and "b" in problems[0] and "no episodes" in problems[0]


def test_every_npz_is_closed_after_it_is_read(tmp_path, monkeypatch):
    write_run(tmp_path, 3)
    opened = []
    real_load = np.load

    def tracking_load(*args, **kwargs):
        z = real_load(*args, **kwargs)
        opened.append(z)
        return z

    mod = load_script()
    monkeypatch.setattr(np, "load", tracking_load)
    assert mod.main([str(tmp_path)]) == 0
    assert len(opened) == 3 and all(z.zip is None and z.fid is None for z in opened)


def run_cli(*args):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(SCRIPT), *args], capture_output=True, text=True, env=env)


def test_command_line_exit_codes_are_what_the_job_scripts_rely_on(tmp_path):
    # rollout.sbatch / search.sbatch pass a shard or arm directory and fail the job on a non-zero exit.
    write_run(tmp_path / "clean", 7)
    write_run(tmp_path / "broken", 7, broken=6)
    assert run_cli(str(tmp_path / "clean")).returncode == 0
    r = run_cli(str(tmp_path / "broken"))
    assert r.returncode == 1 and "libero_10_6_00006.npz" in r.stdout
    assert run_cli(str(tmp_path / "does_not_exist")).returncode != 0
