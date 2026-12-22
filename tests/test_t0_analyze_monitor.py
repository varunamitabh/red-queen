"""analyze_monitor.py reports every dropped episode and refuses a suite it has no step limit for.

Runs are written by the real EpisodeRecorder, so rows and arrays are what the script meets in practice.
`GOLDEN_TABLE` is the stdout of the base-commit script (3946326) on this exact fixture, captured before
the script was changed; the complete-run test pins "prints the same table as before".
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from redqueen.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parent.parent
SCRIPT = ROOT / "scripts" / "analyze_monitor.py"
K, HORIZON, DIM, FEAT = 4, 10, 7, 6
AT = ["2", "4"]


def write_episode(rec, i, suite="libero_10"):
    """Episode i: task i, 6+i%9 steps, a call every 2 steps; it succeeds when i % 3 == 0 (raw success on its last step)."""
    rng = np.random.default_rng(100 + i)
    steps = 6 + i % 9
    rec.start({"suite": suite, "task_index": i}, success_at_reset=False, state0=np.zeros(4))
    for t in range(steps):
        if t % 2 == 0:
            rec.add_chunk(rng.normal(size=(K, HORIZON, DIM)) * (1 + i % 4), rng.normal(size=FEAT) + i)
        rec.add_step(np.zeros(DIM), rng.normal(size=4), i % 3 == 0 and t == steps - 1)
    rec.finish()


def write_run(out_dir, n=30, suites=None, task0=0):
    rec = EpisodeRecorder(out_dir, {"run_tag": Path(out_dir).name}, hold=1)
    for i in range(task0, task0 + n):
        write_episode(rec, i, (suites or {}).get(i, "libero_10"))
    return rec


def run_script(path, *extra):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(SCRIPT), str(path), "--at", *AT, *extra],
                          capture_output=True, text=True, env=env)


GOLDEN_TABLE = """30 valid episodes: 20 failed, 10 succeeded

score              naive     t=2     t=4
----------------------------------------
disagreement       0.445   0.430   0.435
inconsistency      0.525   0.510   0.505
feature_drift      0.500   0.525   0.525
timestep           0.670   0.500   0.500

episodes alive at each step: t=2: 30, t=4: 30

Conformal alarm at alpha=0.1 (threshold from successful episodes only)
  disagreement     threshold   16.7246  caught 0/20 failures (0%..16%)  false alarms 0/10
  inconsistency    threshold   15.4682  caught 2/20 failures (3%..30%)  false alarms 0/10
  feature_drift    threshold    1.7540  caught 0/20 failures (0%..16%)  false alarms 0/10
  timestep         threshold    0.0231  caught 6/20 failures (15%..52%)  false alarms 0/10
"""
GOLDEN_TAIL = "\nLead time needs an irrecoverable step from privileged state, which is not logged yet.\n"


def test_complete_run_prints_the_same_table_as_before(tmp_path):
    write_run(tmp_path)
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert r.stdout == GOLDEN_TABLE + GOLDEN_TAIL


def test_one_missing_file_exits_nonzero_and_names_it_and_prints_no_table(tmp_path):
    write_run(tmp_path)
    (tmp_path / "episodes" / "libero_10_7_00007.npz").unlink()
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert r.stderr.splitlines()[0].startswith("1 of 30 valid episodes") and "libero_10_7_00007.npz" in r.stderr
    assert "valid episodes" not in r.stdout  # no AUROC table over a changed sample


def test_every_missing_file_is_named_and_counted(tmp_path):
    write_run(tmp_path)
    for name in ("libero_10_2_00002.npz", "libero_10_9_00009.npz", "libero_10_11_00011.npz"):
        (tmp_path / "episodes" / name).unlink()
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert r.stderr.splitlines()[0].startswith("3 of 30 valid episodes")
    assert all(n in r.stderr for n in ("_2_00002", "_9_00009", "_11_00011")) and "_5_00005" not in r.stderr


def test_a_file_missing_from_one_arm_is_not_covered_by_the_same_name_in_another_arm(tmp_path):
    # Both arms hold episodes/libero_10_3_00003.npz (recorders number from the arm's own first episode).
    write_run(tmp_path / "a", n=4)
    write_run(tmp_path / "b", n=4)
    (tmp_path / "b" / "episodes" / "libero_10_3_00003.npz").unlink()
    assert (tmp_path / "a" / "episodes" / "libero_10_3_00003.npz").exists()
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert str(Path("b/episodes/libero_10_3_00003.npz")) in r.stderr
    assert str(Path("a/episodes/libero_10_3_00003.npz")) not in r.stderr


def test_unknown_suite_raises_naming_the_suite(tmp_path):
    write_run(tmp_path, suites={4: "libero_bogus"})
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert "libero_bogus" in r.stderr
    assert "valid episodes" not in r.stdout


def test_every_known_suite_is_accepted_with_its_own_limit(tmp_path):
    suites = {0: "libero_spatial", 1: "libero_object", 2: "libero_goal", 3: "libero_90", 4: "libero_10"}
    write_run(tmp_path, n=5, suites=suites)
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "5 valid episodes" in r.stdout


def test_invalid_rows_are_still_excluded_without_needing_their_file(tmp_path):
    # I3: invalid episodes are excluded from monitor metrics. Marking one invalid removes it from the count; it is not "missing".
    write_run(tmp_path)
    jl = tmp_path / "episodes.jsonl"
    rows = [json.loads(ln) for ln in jl.read_text().splitlines()]
    rows[1]["valid"] = False
    jl.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "episodes" / "libero_10_1_00001.npz").unlink()
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "29 valid episodes: 19 failed" in r.stdout
