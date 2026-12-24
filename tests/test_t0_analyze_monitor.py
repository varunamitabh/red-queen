"""analyze_monitor.py reports every dropped episode and refuses a suite it has no step limit for.

Runs are written by the real EpisodeRecorder, so rows and arrays are what the script meets in practice.
`GOLDEN_TABLE` is the AUROC part of the stdout of the script at 3946326 on these arrays; the complete-run test
pins that it is printed unchanged, apart from the rows of the two baselines added since (PLAN T4/4.3,
tests/test_t4_headline.py). The alarm that followed it was replaced by the held-out one of D-10
(PLAN T4/4.2, tests/test_t4_alarm.py). Episodes carry real LIBERO-10 loop-pool scenarios, three of each of the
ten base tasks, because the alarm matches every row to the registry.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from redqueen.language import base_task
from redqueen.recorder import EpisodeRecorder
from redqueen.splits import load_split

ROOT = Path(__file__).resolve().parent.parent
POOL = [s for s in load_split("loop_pool", ROOT / "configs" / "exam_manifest.json",
                              ROOT / "configs" / "task_classification.json") if s.suite == "libero_10"]
BY_TASK = {}
for _s in POOL:
    BY_TASK.setdefault(base_task(_s.name), []).append(_s)
SCEN = [BY_TASK[t][n] for n in range(3) for t in sorted(BY_TASK)]  # episode i: task i % 10
SCRIPT = ROOT / "scripts" / "analyze_monitor.py"
K, HORIZON, DIM, FEAT = 4, 10, 7, 6
AT = ["2", "4"]


def write_episode(rec, i, suite="libero_10"):
    """Episode i: scenario SCEN[i], 6+i%9 steps, a call every 2 steps; it succeeds when i % 3 == 0 (raw success
    on its last step)."""
    rng = np.random.default_rng(100 + i)
    steps = 6 + i % 9
    rec.start({"suite": suite, "task_index": SCEN[i].registry_index, "task_name": SCEN[i].name},
              success_at_reset=False, state0=np.zeros(4))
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


def npz(i, n=None):
    """The file name of episode i, the n-th its recorder wrote."""
    return f"libero_10_{SCEN[i].registry_index}_{i if n is None else n:05d}.npz"


def run_script(path, *extra):
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    return subprocess.run([sys.executable, str(SCRIPT), str(path), "--at", *AT, *extra],
                          capture_output=True, text=True, env=env)


GOLDEN_TABLE = """30 valid episodes: 20 failed, 10 succeeded
invalid episodes, excluded: 0

score              naive     t=2     t=4
----------------------------------------
disagreement       0.445   0.430   0.435
inconsistency      0.525   0.510   0.505
feature_drift      0.500   0.525   0.525
timestep           0.670   0.500   0.500

episodes alive at each step: t=2: 30, t=4: 30
"""


def test_complete_run_prints_the_same_table_as_before(tmp_path):
    write_run(tmp_path)
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    added = ("family  ", "action_norm  ")
    old = "".join(ln for ln in r.stdout.splitlines(keepends=True) if not ln.startswith(added))
    assert old.startswith(GOLDEN_TABLE + "\nAUPRC")
    assert "\nHeld-out conformal alarm at alpha=0.1" in old
    assert "a first-alarm step is not a lead time.\n" in old


def test_one_missing_file_exits_nonzero_and_names_it_and_prints_no_table(tmp_path):
    write_run(tmp_path)
    (tmp_path / "episodes" / npz(7)).unlink()
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert r.stderr.splitlines()[0].startswith("1 of 30 valid episodes") and npz(7) in r.stderr
    assert "valid episodes" not in r.stdout  # no AUROC table over a changed sample


def test_every_missing_file_is_named_and_counted(tmp_path):
    write_run(tmp_path)
    for name in (npz(2), npz(9), npz(11)):
        (tmp_path / "episodes" / name).unlink()
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert r.stderr.splitlines()[0].startswith("3 of 30 valid episodes")
    assert all(npz(i) in r.stderr for i in (2, 9, 11)) and npz(5) not in r.stderr


def test_a_file_missing_beside_its_own_log_is_not_covered_by_a_copy_in_another_directory(tmp_path):
    # Two arms or shards (two different scenarios, since one scenario twice stops the analysis on its own).
    write_run(tmp_path / "a", n=4)
    write_run(tmp_path / "b", n=4, task0=4)
    name = npz(7, 3)
    (tmp_path / "b" / "episodes" / name).rename(tmp_path / "a" / "episodes" / name)
    r = run_script(tmp_path)
    assert r.returncode != 0
    assert r.stderr.splitlines()[0].startswith("1 of 8 valid episodes")
    assert str(Path("b/episodes") / name) in r.stderr
    assert str(Path("a/episodes") / name) not in r.stderr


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
    (tmp_path / "episodes" / npz(1)).unlink()
    r = run_script(tmp_path)
    assert r.returncode == 0, r.stderr
    assert "29 valid episodes: 19 failed" in r.stdout
