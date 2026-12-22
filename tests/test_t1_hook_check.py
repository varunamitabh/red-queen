"""T1/1.2: hook_check.sbatch runs both arms on one saved id list, and compare_hooks.py pairs them.

What the fixtures claim about real files, and where it comes from:
  hooked arm    episodes.jsonl rows are written by the real EpisodeRecorder. "Touched" is a row whose
                first_success_step is not null.
  unhooked arm  lerobot's eval_info.json. A per_task entry is {"task_group", "task_id", "metrics":
                {"sum_rewards", "max_rewards", "successes", "video_paths"}, ...}, task_id being the 0-based
                registry index: read off a cluster log on 2026-12-22 (LeRobot e581c1d). That `successes`
                means "the predicate fired at least once" (LeRobot ends an episode on the first success frame)
                is UNVERIFIED; CLUSTER CHECK T1/1.3 reads it off LiberoEnv.step.
The job tests replace `python` and `git` with shell functions; only the script's own shell logic is exercised.
"""
import contextlib
import importlib.util
import io
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from redqueen.recorder import EpisodeRecorder

ROOT = Path(__file__).resolve().parent.parent
COMPARE = ROOT / "scripts" / "compare_hooks.py"
JOB = ROOT / "scripts" / "hpc" / "hook_check.sbatch"

HOLD = 10
# predicate per step: never true; true on step 4 only; true from step 4 until the hold completes at step 13
PREDICATE = {"none": [False] * 8, "touch": [False] * 4 + [True] + [False] * 3, "held": [False] * 4 + [True] * HOLD}


# --- compare_hooks.py ----------------------------------------------------------------------------

def per_task_entry(index, success, suite="libero_10"):
    return {"task_group": suite, "task_id": index, "n_episodes": 1,
            "metrics": {"sum_rewards": [float(success)], "max_rewards": [float(success)],
                        "successes": [success], "video_paths": [f"videos/{suite}_{index}/eval_episode_0.mp4"]}}


def write_eval_info(run, entries):
    path = run / "unhooked" / "lerobot" / "eval_info.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"per_task": entries, "per_group": {}, "overall": {"n_episodes": len(entries)}}))


def write_hooked(run, episodes):
    """episodes: (registry index, kind) in run order; kind is a PREDICATE key, "solved" or "broken"."""
    meta = {"run_tag": "t1", "k_samples": 4, "stable_steps": HOLD, "clean_language": True,
            "lerobot_args": "--seed=1000 --policy.n_action_steps=10"}
    rec = EpisodeRecorder(run / "hooked", meta, hold=HOLD)
    for index, kind in episodes:
        bad = kind in ("solved", "broken")
        state0 = np.array([np.nan if kind == "broken" else 0.0], np.float32)
        rec.start({"suite": "libero_10", "task_index": index, "task_name": f"task_{index}", "instruction": "x",
                   "init_state_id": 0}, success_at_reset=bad, state0=state0)
        for raw in PREDICATE[{"solved": "held", "broken": "none"}.get(kind, kind)]:
            rec.add_step(np.zeros(7), np.zeros(1, np.float32), raw)
        rec.finish()


def make_run(tmp_path, saved, unhooked, hooked):
    """saved: ids in ids.json; unhooked: (id, success) list; hooked: (id, kind) list."""
    run = tmp_path / "run"
    run.mkdir(parents=True)
    (run / "ids.json").write_text("[" + ",".join(map(str, saved)) + "]\n")
    (run / "run.txt").write_text("commit: 0123abc\nsample seed: 1\neval seed: 1000\n")
    write_eval_info(run, [per_task_entry(i, s) for i, s in unhooked])
    write_hooked(run, hooked)
    return run


def make_counts(tmp_path, both=0, only_unhooked=0, only_hooked=0, neither=0, hooked_kind="touch"):
    ids, unhooked, hooked = [], [], []
    for u, h, n in ((True, True, both), (True, False, only_unhooked), (False, True, only_hooked),
                    (False, False, neither)):
        for _ in range(n):
            i = 300 + 3 * len(ids)
            ids.append(i)
            unhooked.append((i, u))
            hooked.append((i, hooked_kind if h else "none"))
    return make_run(tmp_path, ids, unhooked, hooked)


def compare_command(run, pythonpath=ROOT):
    """The script as the job runs it. Used where the exit status and the import path are the point."""
    env = {**os.environ, "PYTHONPATH": str(pythonpath)}
    return subprocess.run([sys.executable, str(COMPARE), str(run)], cwd=ROOT, env=env, capture_output=True, text=True)


def compare(run):
    """main() in this process (no interpreter start per case); returns (stdout, the SystemExit message or "")."""
    spec = importlib.util.spec_from_file_location("compare_hooks", COMPARE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    out, error = io.StringIO(), ""
    with contextlib.redirect_stdout(out):
        try:
            assert module.main([str(run)]) == 0
        except SystemExit as e:
            error = str(e)
    return out.getvalue(), error


def report(run):
    out, error = compare(run)
    assert not error, error
    return out


def lines(out, start):
    return [ln for ln in out.splitlines() if ln.startswith(start)]


def one(out, start):
    (line,) = lines(out, start)
    return line


def dropped_line(out, index):
    return one(out, f"pair libero_10 {index} ")


def test_paired_counts_rates_and_test_from_hand_made_files(tmp_path):
    # both 4, unhooked only 16, hooked only 1, neither 79: unhooked 20/100, hooked 5/100.
    out = report(make_counts(tmp_path, both=4, only_unhooked=16, only_hooked=1, neither=79))
    assert one(out, "valid pairs:") == "valid pairs: 100   dropped invalid pairs: 0 {}"
    # Wilson 95% by hand: 20/100 -> 13.3% to 28.9%; 5/100 -> 2.2% to 11.2%
    assert one(out, "touched unhooked:") == "touched unhooked: 20/100 = 20.0% (Wilson 95% 13.3% to 28.9%)"
    assert one(out, "touched hooked:") == "touched hooked: 5/100 = 5.0% (Wilson 95% 2.2% to 11.2%)"
    assert one(out, "paired:") == "paired: both 4, unhooked only 16, hooked only 1, neither 79"
    # exact two-sided McNemar on 16 vs 1: 2 * (C(17,0) + C(17,1)) / 2**17 = 36/131072
    assert one(out, "exact McNemar") == "exact McNemar p = 0.000275"
    assert one(out, "difference hooked - unhooked:").startswith("difference hooked - unhooked: -15.0 points (")
    ids = [300 + 3 * i for i in range(100)]
    assert one(out, "disagree, unhooked only") == "disagree, unhooked only (16): " + " ".join(map(str, ids[4:20]))
    assert one(out, "disagree, hooked only") == f"disagree, hooked only (1): {ids[20]}"
    assert len(lines(out, "pair ")) == 100


def test_touched_but_not_held_counts_as_touched_and_not_as_stable(tmp_path):
    run = make_run(tmp_path, [324, 366, 441], [(324, False), (366, True), (441, True)],
                   [(324, "none"), (366, "touch"), (441, "held")])
    out = report(run)
    assert one(out, "touched hooked:").startswith("touched hooked: 2/3 = 66.7%")
    assert one(out, "stable success (hooked arm only):").startswith("stable success (hooked arm only): 1/3 = 33.3%")
    assert [ln.split() for ln in lines(out, "pair ")] == [
        "pair libero_10 324 unhooked 0 hooked 0 held 0 first - stable - steps 8 calls 0".split(),
        "pair libero_10 366 unhooked 1 hooked 1 held 0 first 4 stable - steps 8 calls 0".split(),
        "pair libero_10 441 unhooked 1 hooked 1 held 1 first 4 stable 13 steps 14 calls 0".split()]


def test_rows_are_paired_by_id_not_by_position(tmp_path):
    # both files list the ids in another order than ids.json
    run = make_run(tmp_path, [324, 366, 441], [(441, True), (324, False), (366, False)],
                   [(366, "none"), (441, "touch"), (324, "none")])
    out = report(run)
    assert one(out, "paired:") == "paired: both 1, unhooked only 0, hooked only 0, neither 2"


def test_invalid_hooked_episodes_are_dropped_as_pairs_and_counted_by_reason(tmp_path):
    run = make_run(tmp_path, [324, 366, 441, 473], [(324, True), (366, True), (441, True), (473, False)],
                   [(324, "solved"), (366, "broken"), (441, "touch"), (473, "none")])
    out = report(run)
    assert one(out, "valid pairs:") == (
        "valid pairs: 2   dropped invalid pairs: 2 "
        "{'solved before the policy acted': 2, 'non-finite simulator state': 1}")
    # the dropped pairs' unhooked successes do not count either
    assert one(out, "touched unhooked:").startswith("touched unhooked: 1/2 = 50.0%")
    assert one(out, "paired:") == "paired: both 1, unhooked only 0, hooked only 0, neither 1"
    # nor does the stable success of the dropped, already-solved episode
    assert one(out, "stable success (hooked arm only):").startswith("stable success (hooked arm only): 0/2 = 0.0%")
    assert "held 1" in dropped_line(out, 324)
    dropped = [ln for ln in lines(out, "pair ") if "DROPPED" in ln]
    assert [ln.split()[2] for ln in dropped] == ["324", "366"]
    assert dropped[1].endswith("DROPPED: solved before the policy acted; non-finite simulator state")


def test_the_reported_import_path_is_resolved_like_the_job_submit_dir(tmp_path):
    # CLUSTER CHECK T1/1.3 compares it with run.txt's `submit dir:`, so neither side may go through a symlink.
    link = tmp_path / "link"
    link.symlink_to(ROOT)
    r = compare_command(make_counts(tmp_path, neither=2), pythonpath=link)
    assert r.returncode == 0, r.stderr
    assert one(r.stdout, "redqueen imported from:") == f"redqueen imported from: {ROOT / 'redqueen' / '__init__.py'}"


def test_no_valid_pair_fails(tmp_path):
    r = compare_command(make_run(tmp_path, [324], [(324, False)], [(324, "solved")]))
    assert r.returncode != 0 and "no valid pairs" in r.stderr


SAVED = [324, 366, 441]
GOOD_U = [(324, False), (366, False), (441, False)]
GOOD_H = [(324, "none"), (366, "none"), (441, "none")]


@pytest.mark.parametrize("saved,unhooked,hooked,named", [
    (SAVED, GOOD_U[:2], GOOD_H, "unhooked: missing libero_10 441"),
    (SAVED, GOOD_U, GOOD_H[1:], "hooked: missing libero_10 324"),
    (SAVED, GOOD_U + [(999, False)], GOOD_H, "unhooked: not in the saved list libero_10 999"),
    (SAVED, GOOD_U, GOOD_H + [(999, "none")], "hooked: not in the saved list libero_10 999"),
    (SAVED, GOOD_U + [(366, True)], GOOD_H, "unhooked: more than once libero_10 366"),
    (SAVED, GOOD_U, GOOD_H + [(366, "touch")], "hooked: more than once libero_10 366"),
    (SAVED + [366], GOOD_U, GOOD_H, "ids.json: more than once libero_10 366"),
    # the arms agree with each other, but neither ran what was saved
    ([324, 366, 442], GOOD_U, GOOD_H, "unhooked: missing libero_10 442"),
])
def test_ids_that_do_not_match_the_saved_list_stop_it(tmp_path, saved, unhooked, hooked, named):
    out, error = compare(make_run(tmp_path, saved, unhooked, hooked))
    assert named in error
    assert "touched" not in out  # nothing is compared


def test_an_entry_from_another_suite_is_not_the_same_scenario(tmp_path):
    run = make_run(tmp_path, SAVED, GOOD_U, GOOD_H)
    write_eval_info(run, [per_task_entry(324, False, "libero_object"), per_task_entry(366, False),
                          per_task_entry(441, False)])
    _, error = compare(run)
    assert "unhooked: missing libero_10 324" in error
    assert "unhooked: not in the saved list libero_object 324" in error


@pytest.mark.parametrize("successes", [[], [False, True]])
def test_an_unhooked_task_without_exactly_one_episode_stops_it(tmp_path, successes):
    run = make_run(tmp_path, [324], [(324, False)], [(324, "none")])
    entry = per_task_entry(324, False)
    entry["metrics"]["successes"] = successes
    write_eval_info(run, [entry])
    _, error = compare(run)
    assert "libero_10 324" in error and "episodes" in error


# --- the PLAN 1.3 rule ---------------------------------------------------------------------------

@pytest.mark.parametrize("both,only_u,only_h,neither,branch", [
    (0, 6, 0, 94, "HOOKED LOWER"),        # p = 2/64 = 0.031
    (0, 5, 0, 95, "TOO FEW SUCCESSES"),   # p = 2/32 = 0.0625, unhooked 5 of 100
    (1, 5, 0, 94, "NO EFFECT DETECTED"),  # p = 0.0625, unhooked 6 of 100
    (0, 0, 6, 94, "HOOKED HIGHER"),       # unhooked 0 of 100: significance is read first
    (5, 0, 0, 95, "TOO FEW SUCCESSES"),
    (6, 0, 0, 94, "NO EFFECT DETECTED"),
    (20, 6, 0, 74, "HOOKED LOWER"),
    (0, 0, 5, 95, "TOO FEW SUCCESSES"),   # p = 0.0625 upwards
])
def test_which_branch_of_the_rule_applies(tmp_path, both, only_u, only_h, neither, branch):
    out = report(make_counts(tmp_path, both, only_u, only_h, neither))
    assert one(out, "PLAN 1.3 rule:").startswith(f"PLAN 1.3 rule: {branch}:")


@pytest.mark.parametrize("unhooked_touched,branch", [(4, "TOO FEW SUCCESSES"), (5, "NO EFFECT DETECTED")])
def test_the_five_percent_threshold_scales_with_the_valid_pairs(tmp_path, unhooked_touched, branch):
    # 95 valid pairs out of 100: 5% is 4.75, so 4 is at most 5 per 100 and 5 is above it.
    run = make_counts(tmp_path, both=unhooked_touched, neither=100 - unhooked_touched)
    rows = [json.loads(ln) for ln in (run / "hooked" / "episodes.jsonl").read_text().splitlines()]
    for r in rows[-5:]:
        r.update(valid=False, invalid_reasons=["solved before the policy acted"])
    (run / "hooked" / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = report(run)
    assert one(out, "valid pairs:").startswith("valid pairs: 95   dropped invalid pairs: 5 ")
    assert one(out, "PLAN 1.3 rule:").startswith(f"PLAN 1.3 rule: {branch}:")


@pytest.mark.parametrize("n,is_verdict", [(2, False), (89, False), (90, True)])
def test_a_run_much_smaller_than_100_is_a_pipeline_check(tmp_path, n, is_verdict):
    out = report(make_counts(tmp_path, neither=n))
    line = one(out, "PLAN 1.3 rule:")
    assert line.startswith("PLAN 1.3 rule: TOO FEW SUCCESSES:") is is_verdict
    assert line.startswith("PLAN 1.3 rule: PIPELINE CHECK, not a verdict") is not is_verdict


# --- interval and record -------------------------------------------------------------------------

def test_paired_difference_interval_matches_the_exact_distribution_and_is_repeatable(tmp_path):
    run = make_counts(tmp_path, both=4, only_unhooked=16, only_hooked=1, neither=79)
    out = report(run)
    # The resampled mean of 100 pairs, computed exactly: each draw is -1, 0 or +1 with 0.16, 0.83, 0.01.
    pmf = np.array([1.0])
    for _ in range(100):
        pmf = np.convolve(pmf, [0.16, 0.83, 0.01])
    cdf = np.cumsum(pmf)
    exact = [int(np.searchsorted(cdf, q)) - 100 for q in (0.025, 0.975)]  # in points, as n is 100
    low, high = one(out, "difference").split("95% bootstrap ")[1].split(";")[0].split(" to ")
    assert abs(float(low) - exact[0]) <= 1 and abs(float(high) - exact[1]) <= 1
    assert float(high) < 0
    assert report(run) == out


def test_no_disagreeing_pair_says_the_interval_is_empty_of_information(tmp_path):
    out = report(make_counts(tmp_path, both=10, neither=90))
    assert "0.0 points (95% bootstrap +0.0 to +0.0" in one(out, "difference")
    assert one(out, "WARNING:").startswith("WARNING: no pair disagrees")
    assert "WARNING" not in report(make_counts(tmp_path / "b", both=10, only_hooked=1, neither=89))


def test_report_carries_the_run_record_and_the_hooked_protocol(tmp_path):
    r = compare_command(make_counts(tmp_path, neither=2))
    assert r.returncode == 0, r.stderr
    out = r.stdout
    assert "commit: 0123abc" in out and "sample seed: 1" in out and "eval seed: 1000" in out
    assert one(out, "ids:") == "ids: 2 saved; unhooked 2, hooked 2, all match"
    assert one(out, "hooked protocol:") == "hooked protocol: k_samples [4], stable_steps [10], clean_language [True]"
    assert one(out, "hooked lerobot args:") == "hooked lerobot args: ['--seed=1000 --policy.n_action_steps=10']"
    assert one(out, "redqueen imported from:") == f"redqueen imported from: {ROOT / 'redqueen' / '__init__.py'}"


# --- hook_check.sbatch ---------------------------------------------------------------------------

# Stands in for scripts/hpc/env.sh and defines `python` and `git` as shell functions (new executables per test
# cost 0.4 s each on macOS). `python` logs argv; FAIL names the step that exits 1 (unhooked, hooked, check, compare).
STUB_ENV = """
python() (
echo "$*" >> "$STUB_LOG"
case "$1" in
  scripts/sample_ids.py)  # "$SHORT" ids fewer than asked; ids depend on the seed, as the real sampler's do
    n=0; seed=0
    while [ $# -gt 0 ]; do case "$1" in --n) n=$2;; --seed) seed=$2;; esac; shift; done
    ids=""; for ((i = 0; i < n - ${SHORT:-0}; i++)); do ids="$ids,$((seed * 1000 + i))"; done; echo "[${ids#,}]";;
  scripts/hpc/run_eval.py)
    arm=unhooked; case "$*" in *--log-dir*) arm=hooked;; esac
    echo "clean-language: rewrote 7 instructions"
    [ $arm = hooked ] && echo "red-queen logging: {}"
    [ "$FAIL" = $arm ] && exit 1;;
  scripts/check_logs.py)
    echo "checked 100 of 100 episodes in 1 episodes.jsonl"
    [ "$FAIL" = check ] && { echo "FAILED"; echo "  hooked: no VLM features captured"; exit 1; }
    echo "OK: logs carry chunks, features and state";;
  scripts/compare_hooks.py) echo "REPORT LINE"; [ "$FAIL" = compare ] && exit 1;;
esac
exit 0
)
git() (
case "$*" in
  "rev-parse HEAD") echo c0ffee1234;;
  "-C "*" rev-parse HEAD") echo e581c1dabc;;
  "status --porcelain"*) ;;
  *) echo "unexpected git $*" >&2; exit 2;;
esac
)
"""


def run_job(tmp_path, cwd=None, **env):
    """Run the job with bash in a scratch cwd. Returns (exit code, python argv lines, output, run dirs)."""
    (tmp_path / "scripts" / "hpc").mkdir(parents=True, exist_ok=True)
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text(STUB_ENV)
    log = tmp_path / "python.log"
    log.write_text("")
    full = {"PATH": "/usr/bin:/bin", "STUB_LOG": str(log), "FAIL": "", "HOME": str(tmp_path),
            "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src"), **env}
    done = subprocess.run(["bash", str(JOB)], cwd=cwd or tmp_path, env=full, capture_output=True, text=True)
    out_root = tmp_path / "out" / "hook_check"
    runs = sorted(out_root.iterdir()) if out_root.exists() else []
    return done.returncode, log.read_text().splitlines(), done.stdout + done.stderr, runs


def arm_calls(argv):
    return [ln.split() for ln in argv if ln.startswith("scripts/hpc/run_eval.py")]


def split_args(call):
    """(flags both arms must share, the arm's own run_eval.py flags and output dir)"""
    args, own, shared = call[1:], {}, []
    while args:
        a = args.pop(0)
        if a in ("--log-dir", "--k-samples", "--stable-steps", "--run-tag"):
            own[a] = args.pop(0)
        elif a.startswith("--output_dir="):
            own["--output_dir"] = a.split("=", 1)[1]
        else:
            shared.append(a)
    return shared, own


def test_job_gives_both_arms_the_same_saved_ids_seed_and_flags(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, EVAL_SEED="77")
    assert rc == 0, out
    (s1, unhooked), (s2, hooked) = map(split_args, arm_calls(argv))
    ids = (run / "ids.json").read_text().strip()
    assert s1 == s2 == [
        "--policy.path=HuggingFaceVLA/smolvla_libero", "--policy.n_action_steps=10", "--env.type=libero_plus",
        "--env.task=libero_10", f"--env.task_ids={ids}", "--eval.batch_size=1", "--eval.n_episodes=1", "--seed=77"]
    assert unhooked == {"--output_dir": f"{run}/unhooked/lerobot"}
    assert hooked == {"--output_dir": f"{run}/hooked/lerobot", "--log-dir": f"{run}/hooked", "--k-samples": "4",
                      "--stable-steps": "10", "--run-tag": run.name}


def test_job_defaults_draw_100_loop_pool_ids_once_with_a_seed_of_their_own(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, SEED="0", K="1", NAS="50")  # stray names are not this job's settings
    assert rc == 0, out
    (draw,) = [ln for ln in argv if ln.startswith("scripts/sample_ids.py")]
    assert draw == "scripts/sample_ids.py --split loop_pool --n 100 --seed 1"
    assert len(json.loads((run / "ids.json").read_text())) == 100
    for call in arm_calls(argv):
        assert "--seed=1000" in call and "--policy.n_action_steps=10" in call
    assert "--k-samples 4" in " ".join(arm_calls(argv)[1])


def test_job_records_commit_and_both_seeds_and_prints_them(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, N="2", SAMPLE_SEED="5", EVAL_SEED="9", TAG="proving")
    assert rc == 0, out
    assert run.name == "proving"
    record = (run / "run.txt").read_text().splitlines()
    for line in ("commit: c0ffee1234", "lerobot commit: e581c1dabc", "uncommitted changes to tracked files: none",
                 "n requested: 2", "sample seed: 5", "eval seed: 9", "n_action_steps: 10", "K (hooked arm): 4",
                 f"submit dir: {tmp_path.resolve()}"):
        assert line in record and line in out
    assert json.loads((run / "ids.json").read_text()) == [5000, 5001]


def test_job_records_the_physical_submit_dir_when_submitted_through_a_symlink(tmp_path):
    (tmp_path / "clone").mkdir()
    link = tmp_path / "link"
    link.symlink_to(tmp_path / "clone")
    # bash keeps an inherited PWD that names its directory, so $PWD would print the link
    rc, argv, out, _ = run_job(tmp_path / "clone", cwd=link, PWD=str(link), N="2")
    assert rc == 0, out
    assert f"submit dir: {(tmp_path / 'clone').resolve()}" in out.splitlines()


def test_job_output_shows_banners_check_verdict_and_report(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, N="2")
    assert rc == 0, out
    printed = out.splitlines()
    for line in ("unhooked: clean-language: rewrote 7 instructions", "hooked: clean-language: rewrote 7 instructions",
                 "hooked: red-queen logging: {}", "checked 100 of 100 episodes in 1 episodes.jsonl",
                 "OK: logs carry chunks, features and state", "REPORT LINE", f"job OK: {run}"):
        assert line in printed
    assert not any(ln.startswith("unhooked: red-queen") for ln in printed)
    assert (run / "compare.txt").read_text() == "REPORT LINE\n"


def test_job_checks_the_hooked_arm_then_analyses_the_run(tmp_path):
    rc, argv, out, (run,) = run_job(tmp_path, N="2")
    assert [ln.split()[0] for ln in argv] == [
        "scripts/sample_ids.py", "scripts/hpc/run_eval.py", "scripts/hpc/run_eval.py", "scripts/check_logs.py",
        "scripts/compare_hooks.py"]
    assert argv[3] == f"scripts/check_logs.py {run}/hooked" and argv[4] == f"scripts/compare_hooks.py {run}"


def test_job_never_writes_into_an_earlier_run(tmp_path):
    run_job(tmp_path, N="2", TAG="same")
    first = tmp_path / "out" / "hook_check" / "same"
    (first / "ids.json").write_text("OLD")
    rc, argv, out, runs = run_job(tmp_path, N="2", TAG="same")
    assert rc == 0, out
    assert len(runs) == 2 and (first / "ids.json").read_text() == "OLD"
    second = next(r for r in runs if r != first)
    assert f"scripts/compare_hooks.py {second}" in argv


@pytest.mark.parametrize("failing", ["check", "compare"])
def test_job_fails_after_the_analysis_when_the_check_or_the_analysis_fails(tmp_path, failing):
    rc, argv, out, (run,) = run_job(tmp_path, N="2", FAIL=failing)
    assert rc != 0 and f"job OK: {run}" not in out
    assert argv[-1] == f"scripts/compare_hooks.py {run}" and "REPORT LINE" in out
    assert (run / "ids.json").exists() and (run / "compare.txt").exists()
    if failing == "check":
        assert "  hooked: no VLM features captured" in out


@pytest.mark.parametrize("failing,arms_run", [("unhooked", 1), ("hooked", 2)])
def test_job_fails_when_an_arm_fails_and_keeps_what_it_wrote(tmp_path, failing, arms_run):
    rc, argv, out, (run,) = run_job(tmp_path, N="2", FAIL=failing)
    assert rc != 0 and len(arm_calls(argv)) == arms_run
    assert not any(ln.startswith("scripts/compare_hooks.py") for ln in argv)
    assert (run / "ids.json").exists() and (run / failing / "eval.log").exists()
    assert "clean-language: rewrote 7 instructions" in out  # the failed arm's log tail


def test_job_stops_before_any_episode_when_the_sampler_returns_too_few_ids(tmp_path):
    rc, argv, out, _ = run_job(tmp_path, N="3", SHORT="1")
    assert rc != 0 and not arm_calls(argv)
    assert "2 ids, asked for N=3" in out


# The one job test with the real sampler, log check and analysis, so the paths the job writes are the paths they
# read. Only lerobot-eval is faked: eval_info.json lands directly in --output_dir, as diagnose.sbatch reads it.
FAKE_RUN_EVAL = '''
import json, sys
from pathlib import Path
import numpy as np
from redqueen.recorder import EpisodeRecorder

opt = dict(a.split("=", 1) for a in sys.argv[1:] if "=" in a)
log_dir = sys.argv[sys.argv.index("--log-dir") + 1] if "--log-dir" in sys.argv else None
ids = json.loads(opt["--env.task_ids"])
out = Path(opt["--output_dir"])
out.mkdir(parents=True)
successes = [n != 1 for n in range(len(ids))] if log_dir is None else [False] * len(ids)
(out / "eval_info.json").write_text(json.dumps({"per_task": [
    {"task_group": "libero_10", "task_id": i, "metrics": {"successes": [s]}}
    for i, s in zip(ids, successes, strict=True)]}))
if log_dir:
    rec = EpisodeRecorder(log_dir, {"k_samples": 4, "stable_steps": 10, "clean_language": True, "lerobot_args": "a"})
    for n, i in enumerate(ids):
        rec.start({"suite": "libero_10", "task_index": i}, success_at_reset=False, state0=np.zeros(1))
        rec.add_chunk(np.random.default_rng(n).normal(size=(4, 50, 7)), np.ones(5))
        for _ in range(8):
            rec.add_step(np.zeros(7), np.zeros(1), n == 2)
        rec.finish()
'''


def test_job_end_to_end_with_the_real_sampler_log_check_and_analysis(tmp_path):
    (tmp_path / "scripts" / "hpc").mkdir(parents=True)
    for name in ("sample_ids", "check_logs", "compare_hooks"):
        (tmp_path / "scripts" / f"{name}.py").symlink_to(ROOT / "scripts" / f"{name}.py")
    (tmp_path / "configs").symlink_to(ROOT / "configs")
    (tmp_path / "scripts" / "hpc" / "run_eval.py").write_text(FAKE_RUN_EVAL)
    git = STUB_ENV[STUB_ENV.index("git() ("):]
    (tmp_path / "scripts" / "hpc" / "env.sh").write_text(f'python() ( "{sys.executable}" "$@" )\n' + git)
    env = {"PATH": "/usr/bin:/bin", "HOME": str(tmp_path), "PYTHONPATH": str(ROOT), "N": "3",
           "RQ_OUT": str(tmp_path / "out"), "RQ_SRC": str(tmp_path / "src")}
    done = subprocess.run(["bash", str(JOB)], cwd=tmp_path, env=env, capture_output=True, text=True)
    assert done.returncode == 0, done.stdout + done.stderr
    out = done.stdout
    (run,) = (tmp_path / "out" / "hook_check").iterdir()
    ids = json.loads((run / "ids.json").read_text())
    assert one(out, "checked ") == "checked 3 of 3 episodes in 1 episodes.jsonl"
    assert one(out, "OK:") and one(out, "ids:") == "ids: 3 saved; unhooked 3, hooked 3, all match"
    assert [ln.split()[2] for ln in lines(out, "pair ")] == [str(i) for i in ids]
    assert one(out, "paired:") == "paired: both 1, unhooked only 1, hooked only 0, neither 1"
    assert one(out, "PLAN 1.3 rule:").startswith("PLAN 1.3 rule: PIPELINE CHECK, not a verdict: 3 valid pairs")
    assert out.rstrip().endswith(f"job OK: {run}")
