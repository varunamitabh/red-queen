"""E0: does our setup reproduce the published SmolVLA numbers? (PLAN T6 6.3; rules fixed before the run, D-13)

  python scripts/analyze_e0.py $RQ_OUT/e0/<tag>

Reads <tag>/<arm>/<suite>/episodes.jsonl, the layout e0.sbatch writes, for arm P (replan after every action, start
states 0 to 9 of each task) and arm R (every 10 actions, start states 0 to 29) and the four suites. Only arm P's
first-frame success (the predicate held at least once) is judged, averaged over the suites with equal weight.

Rule 1 comes first: an episode missing, extra or crashed, or a row that ran something else than the protocol,
gives no verdict, no rate and exit status 1. That holds for arm R too: it is not judged, but the rule names no arm.
Only the rows are read. The .npz logs are check_logs.py's to check, per run directory.
"""
import argparse
import json
import math
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import numpy as np
from analyze_monitor import SUITE_MAX_STEPS  # step limits; equal to LeRobot e581c1d's, read in T6/6.1

from redqueen.language import clean_instruction
from redqueen.originals import ORIGINAL_TASKS
from redqueen.pairing import paired_lines, rate
from redqueen.stats import SUITE_MEAN_DRAWS, suite_mean_task_ci

SUITES = tuple(ORIGINAL_TASKS)  # spatial, object, goal, long: the column order of every table
TASKS = 10
ARMS = {"P": (1, 10), "R": (10, 30)}  # arm: (n_action_steps, start states 0 to n-1 of each task)
SETTINGS = {"experiment": "E0", "clean_language": True, "original_language": False, "k_samples": 4,
            "stable_steps": 10, "eval_seed": 1000}
FIELDS = ("suite", "task_index", "task_name", "instruction", "init_state_id", "steps", "n_calls", "success",
          "first_success_step", "valid", "invalid_reasons", "original_tasks", "lerobot_args", "n_action_steps",
          *SETTINGS)
OUTCOMES = {"first-frame": lambda row: row["first_success_step"] is not None,  # step 0 is a success too
            "stable": lambda row: bool(row["success"])}
LINE_PAPER, LINE_USER = Fraction(773, 1000), Fraction(625, 1000)
USER_REPORT = (73, 91, 83, 43)  # percent, in SUITES order
# (success per suite, mean, actions per plan, trials per suite, source), from PLAN T6
PUBLISHED = (
    ((90, 96, 92, 71), 87.3, 1, 100, "SmolVLA paper, Table 2 (the paper's own checkpoint)"),
    (USER_REPORT, 72.5, 1, 100, "User report, LeRobot issue 2354 (our checkpoint)"),
    ((75.4, 92.8, 89.0, 70.6), 82.0, 10, 500, "arXiv 2611.38676, Table 25 (lerobot/smolvla_libero)"),
    ((58.8, 69.0, 77.6, 46.8), 63.1, 50, 500, "arXiv 2611.38676, Table 25 (lerobot/smolvla_libero)"))
# Their stored start states settle differently from MuJoCo 3.4.0 on (LeRobot issue 4390).
AFFECTED = (("libero_spatial", 5), ("libero_10", 0), ("libero_10", 1), ("libero_10", 7))
RULES = {
    2: "77.3% or more (at most 10 points under the paper): our setup is in line with the paper.",
    3: "62.5% or more but under 77.3%: below the paper, in line with what another user got from this checkpoint. "
       "That is no evidence of a fault in our setup, and it does not prove there is none.",
    4: "below 62.5%: our setup is suspect. Nothing new is run on it until the cause is found, and the E1 and E2 "
       "entries get a caveat."}
SHOWN = 5  # keys named in a message before "and N more"

Logs = dict[tuple[str, str], list[dict]]  # (arm, suite) -> rows


# --- reading, and rule 1 -----------------------------------------------------------------------------------------

def protocol_args(suite: str, every: int, starts: int) -> list[str]:
    """The lerobot_args run_eval.py records for e0.sbatch's run of one suite."""
    return ["--policy.path=HuggingFaceVLA/smolvla_libero", f"--policy.n_action_steps={every}",
            "--env.type=libero_plus", f"--env.task={suite}", "--env.task_ids=[0,1,2,3,4,5,6,7,8,9]",
            f"--eval.n_episodes={starts}", "--seed=1000", "--eval.use_async_envs=false", "--eval.batch_size=1"]


def setting_problems(rows: list[dict], suite: str, every: int, starts: int, label: str) -> list[str]:
    problems = []
    for key, want in {**SETTINGS, "n_action_steps": every}.items():
        wrong = [row[key] for row in rows if row[key] != want]
        if wrong:
            problems.append(f"{label}: {len(wrong)} of {len(rows)} rows have {key} {wrong[0]!r}, "
                            f"the protocol is {want!r}")
    want_args = Counter(protocol_args(suite, every, starts))
    for text, count in Counter(str(row["lerobot_args"]) for row in rows).items():
        got = Counter(text.split())
        if got != want_args:
            problems.append(f"{label}: {count} of {len(rows)} rows have other lerobot_args than the protocol's "
                            f"(missing {sorted((want_args - got).elements())}, "
                            f"extra {sorted((got - want_args).elements())})")
    return problems


def named(entries: list[str]) -> str:
    """The first SHOWN of them, and how many are left out."""
    more = f" and {len(entries) - SHOWN} more" if len(entries) > SHOWN else ""
    return ", ".join(entries[:SHOWN]) + more


def coverage_problems(rows: list[dict], starts: int, label: str) -> list[str]:
    """Every task from every start state 0 to starts-1, exactly once."""
    want = Counter((i, k) for i in range(TASKS) for k in range(starts))
    got = Counter((row["task_index"], row["init_state_id"]) for row in rows)
    problems = []
    for what, bad in (("missing", want - got), ("extra", got - want)):
        keys = sorted(bad.elements())
        if keys:
            shown = named([f"task {i} state {k}" for i, k in keys])
            problems.append(f"{label}: {what} {len(keys)} episode(s): {shown}")
    return problems


def crash_problems(rows: list[dict], label: str) -> list[str]:
    """A crash is a fault in the run, not a failure of the policy: it stops the verdict until the job is rerun."""
    crashed = [f"task {row['task_index']} state {row['init_state_id']} ({reason})" for row in rows
               for reason in row["invalid_reasons"] if reason.startswith("crashed:")]
    return [f"{label}: {len(crashed)} episode(s) crashed: {named(crashed)}"] if crashed else []


def wrong_row(row: dict, suite: str, every: int) -> str | None:
    """What is wrong with one episode of this suite's run, or None."""
    i, steps, limit = row["task_index"], row["steps"], SUITE_MAX_STEPS[suite]
    if row["suite"] != suite:
        return f"suite {row['suite']!r}"
    if i not in range(TASKS):
        return f"task_index {i!r}"
    name = ORIGINAL_TASKS[suite][i]
    if row["task_name"] != name:
        return f"ran {row['task_name']!r}, not the original task at that index"
    if row["instruction"] != clean_instruction(name):
        return f"got the instruction {row['instruction']!r}"
    if row["success"] and row["first_success_step"] is None:
        return "stable success without a first_success_step"
    if row["valid"] == bool(row["invalid_reasons"]):
        return "valid does not agree with invalid_reasons"
    if steps > limit:
        return f"{steps} steps, over the limit of {limit}"
    if row["valid"] and not row["success"] and steps != limit:
        return f"ended after {steps} steps without stable success, before the limit of {limit}"
    if row["valid"] and row["n_calls"] != math.ceil(steps / every):
        return f"{row['n_calls']} policy calls in {steps} steps: it was not asked every {every} steps"
    return None


def log_problems(rows: list[dict], arm: str, suite: str, label: str) -> list[str]:
    """Everything that stops a verdict in one episodes.jsonl."""
    every, starts = ARMS[arm]
    lacking = sorted({field for row in rows for field in FIELDS if field not in row})
    if lacking:
        return [f"{label}: rows lack {', '.join(lacking)}"]
    variants = sum(row["original_tasks"] is not True for row in rows)
    if variants:  # indices of variants mean other scenarios: nothing else can be checked
        return [f"{label}: {variants} of {len(rows)} rows are not original-tasks rows (original_tasks)"]
    problems = (setting_problems(rows, suite, every, starts, label) + coverage_problems(rows, starts, label)
                + crash_problems(rows, label))
    bad = [(row, why) for row in rows if (why := wrong_row(row, suite, every))]
    if bad:
        row, why = bad[0]
        problems.append(f"{label}: {len(bad)} of {len(rows)} rows are wrong; the first, task {row['task_index']} "
                        f"state {row['init_state_id']}: {why}")
    return problems


def read_log(path: Path, label: str) -> tuple[list[dict], list[str]]:
    rows, problems = [], []
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as e:  # a killed job's last line: reported, and rule 1 applies
                problems.append(f"{label} line {number}: cannot read ({e.msg})")
    return rows, problems


def read_run(root: Path) -> tuple[Logs, list[str], list[str]]:
    """The eight logs, everything that stops a verdict, and the episodes.jsonl under root that were not read."""
    logs, problems, read = {}, [], set()
    for arm in ARMS:
        for suite in SUITES:
            label = f"{arm}/{suite}"
            path = root / arm / suite / "episodes.jsonl"
            read.add(path)
            if not path.is_file():
                problems.append(f"{label}/episodes.jsonl is missing")
                continue
            logs[arm, suite], unreadable = read_log(path, f"{label}/episodes.jsonl")
            problems += unreadable + log_problems(logs[arm, suite], arm, suite, label)
    unread = sorted(str(p.relative_to(root)) for p in root.rglob("episodes.jsonl") if p not in read)
    return logs, problems, unread


# --- the numbers and the rules -----------------------------------------------------------------------------------

def equal_weight_mean(counts: list[tuple[int, int]]) -> Fraction | None:
    """The mean of the suites' rates from (successes, episodes), exact. None if a suite has no episode."""
    if any(n == 0 for _, n in counts):
        return None
    return sum(Fraction(k, n) for k, n in counts) / len(counts)


def verdict_rule(mean: Fraction) -> int:
    """PLAN T6's rules 2 to 4; rule 1 is read_run's."""
    if mean >= LINE_PAPER:
        return 2
    return 3 if mean >= LINE_USER else 4


def crosses(low: float, high: float, line: Fraction) -> bool:
    """Whether the interval holds values on both sides of a line, where the line itself is on the upper side."""
    edge = float(line) - 1e-9  # a draw exactly on the line, rounded a hair under it, is on the line
    return low < edge <= high


def count(rows: list[dict], outcome: str) -> tuple[int, int]:
    return sum(map(OUTCOMES[outcome], rows)), len(rows)


def percent(mean: Fraction | None) -> str:
    return "n/a (a suite has no valid episode)" if mean is None else f"{float(100 * mean):.2f}%"


def mean_and_interval(logs: Logs, arm: str, outcome: str,
                      valid_only: bool = False) -> tuple[Fraction | None, tuple[float, float] | None]:
    """Over all of an arm's episodes, invalid ones included, unless valid_only. The mean is None if a suite has no
    episode to count, the interval if a task has none.
    """
    suites = [[r for r in logs[arm, s] if r["valid"] or not valid_only] for s in SUITES]
    cells = np.array([[count([r for r in rows if r["task_index"] == i], outcome) for i in range(TASKS)]
                      for rows in suites])
    mean = equal_weight_mean([count(rows, outcome) for rows in suites])
    return mean, suite_mean_task_ci(cells[:, :, 0], cells[:, :, 1]) if cells[:, :, 1].all() else None


def has_invalid(logs: Logs, arm: str) -> bool:
    return any(not row["valid"] for suite in SUITES for row in logs[arm, suite])


# --- the report --------------------------------------------------------------------------------------------------

ALL_ROWS = "all episodes, invalid included"  # said wherever a rate holds an invalid episode (I3)

def rate_lines(label: str, rows: list[dict]) -> list[str]:
    """First-frame and stable success over all the rows and, if any is invalid, over the valid ones too."""
    def line(name, some):
        if not some:
            return f"{name}: no valid episode"
        return (rate(f"{name} first-frame", *count(some, "first-frame")) + "; "
                + rate("stable", *count(some, "stable")))

    valid = [row for row in rows if row["valid"]]
    if len(valid) == len(rows):
        return [line(label, rows)]
    return [line(f"{label}, {ALL_ROWS},", rows), line(f"{label} without invalid,", valid)]


def invalid_lines(logs: Logs) -> list[str]:
    out = []
    for arm in ARMS:
        rows = [row for suite in SUITES for row in logs[arm, suite]]
        reasons = Counter(reason for row in rows for reason in row["invalid_reasons"])
        listed = ", ".join(f"{reason} {n}" for reason, n in sorted(reasons.items()))
        out.append(f"invalid episodes, arm {arm}: {sum(not r['valid'] for r in rows)} of {len(rows)}"
                   + (f" ({listed})" if listed else ""))
    return out


def gpu_of(row: dict) -> str | None:
    """The row's GPU type, or None if none is recorded. lerobot_hooks writes "cpu" when torch sees no CUDA device."""
    gpu = row.get("gpu")
    return gpu if isinstance(gpu, str) and gpu not in ("", "cpu") else None


def gpu_lines(logs: Logs) -> list[str]:
    """The GPU types per arm and suite, with a warning for more than one type and for rows without one.
    A warning only: nothing here reaches the verdict.
    """
    out = ["", "GPU type per arm and suite (the gpu field of each row):"]
    ran, lacking = {}, []  # GPU type -> the logs with a row on it; the logs with a row that records none
    for arm in ARMS:
        for suite in SUITES:
            types = Counter(gpu_of(row) for row in logs[arm, suite])
            none = types.pop(None, 0)
            parts = [f"{gpu} ({n} rows)" for gpu, n in sorted(types.items())]
            for gpu in types:
                ran.setdefault(gpu, []).append(f"arm {arm} {suite}")
            if none:
                parts.append(f"not recorded ({none} rows)")
                lacking.append(f"arm {arm} {suite} ({none} rows)")
            out.append(f"  arm {arm} {suite}: {', '.join(parts)}")
    if len(ran) > 1:
        out.append(f"  WARNING: the run used {len(ran)} GPU types.")
        out += [f"    {gpu} ran: {', '.join(where)}" for gpu, where in sorted(ran.items())]
    if lacking:
        out.append("  WARNING: no GPU recorded (the gpu field is missing or empty, or 'cpu', written when torch "
                   f"sees no CUDA device): {', '.join(lacking)}. Those rows are not taken to be on the same type "
                   "as any other.")
    return out


def published_lines(logs: Logs) -> list[str]:
    """PLAN T6's source table with our first-frame rates under it."""
    def line(rates, mean, every, trials, source):
        return "".join(f"{x:>8}" for x in (*rates, mean)) + f"  {every:>7} {trials:>7}  {source}"

    out = ["", "First-frame success (%), published and ours. Stable success is not compared with these.",
           line(("Spatial", "Object", "Goal", "Long"), "Mean", "actions", "trials", "source")]
    out += [line(*row) for row in PUBLISHED]
    for arm, (every, starts) in ARMS.items():
        counts = [count(logs[arm, s], "first-frame") for s in SUITES]
        source = f"ours, arm {arm} first-frame" + (f", {ALL_ROWS}" if has_invalid(logs, arm) else "")
        out.append(line([f"{100 * k / n:.1f}" for k, n in counts], percent(equal_weight_mean(counts)), every,
                        TASKS * starts, source))
    return out


def suite_lines(logs: Logs) -> list[str]:
    return ["", "Per arm and suite:"] + [
        "  " + line for arm in ARMS for suite in SUITES for line in rate_lines(f"arm {arm} {suite}", logs[arm, suite])]


def mean_line(label: str, mean: Fraction | None, interval: tuple[float, float] | None) -> list[str]:
    text = f"  {label}: {percent(mean)}"
    if interval is None:
        return [text if mean is None else text + " (no interval: a task has no valid episode)"]
    low, high = interval
    out = [text + f" (95% {100 * low:.2f} to {100 * high:.2f})"]
    if high - low < 1e-9:
        out.append("  WARNING: that interval has zero width; it does not bound the uncertainty.")
    return out


def mean_lines(logs: Logs) -> list[str]:
    out = ["", "Mean of the four suites with equal weight, all episodes.",
           f"Interval method: each of {SUITE_MEAN_DRAWS} draws (seed 0) resamples the 10 tasks of each suite with "
           "replacement and averages the four suite rates; 95% percentile."]
    for arm in ARMS:
        for outcome in OUTCOMES:
            out += mean_line(f"arm {arm} {outcome}", *mean_and_interval(logs, arm, outcome))
            if has_invalid(logs, arm):
                out += mean_line(f"arm {arm} {outcome} without invalid",
                                 *mean_and_interval(logs, arm, outcome, valid_only=True))
    return out


def task_lines(logs: Logs, suite: str, i: int) -> list[str]:
    out = [f"  {suite} {i}  {ORIGINAL_TASKS[suite][i]}"]
    for arm in ARMS:
        out += rate_lines(f"    arm {arm}", [row for row in logs[arm, suite] if row["task_index"] == i])
    return out


def paired_report(logs: Logs) -> list[str]:
    """Arm P against arm R on the start states both ran, matched by (suite, task, start state)."""
    keyed = {arm: {(suite, r["task_index"], r["init_state_id"]): r for suite in SUITES for r in logs[arm, suite]}
             for arm in ARMS}
    shared = [(suite, i, k) for suite in SUITES for i in range(TASKS) for k in range(ARMS["P"][1])]
    pairs = [(keyed["P"][key], keyed["R"][key]) for key in shared]
    kept = [(p, r) for p, r in pairs if p["valid"] and r["valid"]]
    reasons = Counter(f"arm {arm} {reason}" for pair in pairs for arm, row in zip(ARMS, pair, strict=True)
                      for reason in row["invalid_reasons"])
    listed = ", ".join(f"{reason} {n}" for reason, n in sorted(reasons.items()))
    out = ["", f"Arm P against arm R on the {len(shared)} shared start states (0 to 9), matched by (suite, task, "
           "start state). Description only.",
           f"  {len(kept)} pairs; {len(pairs) - len(kept)} dropped with an invalid side"
           + (f": {listed}" if listed else "")]
    if not kept:
        return out + ["  no pair to compare"]
    for outcome, succeeded in OUTCOMES.items():
        p, r = (np.array([succeeded(pair[side]) for pair in kept]) for side in (0, 1))
        lines, *_ = paired_lines("arm R", r, "arm P", p)
        out += [f"  {outcome} success:"] + ["    " + line for line in lines]
    return out + ["  (the intervals of the differences resample pairs, not whole tasks)"]


def verdict_lines(logs: Logs) -> list[str]:
    mean, (low, high) = mean_and_interval(logs, "P", "first-frame")
    rule = verdict_rule(mean)
    out = ["", f"VERDICT, rule {rule}: the judged number, {percent(mean)} (95% {100 * low:.2f} to {100 * high:.2f}; "
           "first-frame success of arm P, invalid episodes included, as published numbers drop none).",
           f"  {RULES[rule]}"]
    crossed = [line for line in (LINE_PAPER, LINE_USER) if crosses(low, high, line)]
    out += [f"  The interval crosses {float(100 * line)}%: the verdict is not settled by this run."
            for line in crossed]
    under = []
    for suite, user in zip(SUITES, USER_REPORT, strict=True):
        ours = 100 * Fraction(*count(logs["P", suite], "first-frame"))
        if user - ours > 20:
            under.append(f"{suite} ({float(ours):.1f}% against {user}%)")
    held = f" ({ALL_ROWS})" if has_invalid(logs, "P") else ""
    out.append(f"  Suites more than 20 points under the user report{held}, to look at whatever the verdict: "
               + (", ".join(under) or "none"))
    return out + [
        "  The 62.5% line rests on one user's run of 100 trials per suite, so it is weak. The paper's numbers belong "
        "to a differently built model.",
        "  E0 tests our install (the original tasks inside LIBERO-plus), not stock LIBERO.",
        "  This holds only if check_logs.py passed on all 8 run directories: the .npz logs are not read here."]


def report(logs: Logs) -> list[str]:
    sizes = ", ".join(f"arm {arm} {sum(len(logs[arm, s]) for s in SUITES)}" for arm in ARMS)
    out = [f"episodes: {sizes}; none missing or extra, every row as the protocol says"]
    out += invalid_lines(logs) + gpu_lines(logs) + published_lines(logs) + suite_lines(logs) + mean_lines(logs)
    out += ["", "Start states that settle differently from MuJoCo 3.4.0 on (ours was 3.8.1, T6/6.1). These four "
            "tasks stay in the judged mean:"]
    out += [line for suite, i in AFFECTED for line in task_lines(logs, suite, i)]
    out += paired_report(logs)
    out += ["", "Per task:"]
    out += [line for suite in SUITES for i in range(TASKS) for line in task_lines(logs, suite, i)]
    return out + verdict_lines(logs)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Judge E0 by the rules of PLAN T6.")
    p.add_argument("dir", help="$RQ_OUT/e0/<tag>, which holds P/<suite>/ and R/<suite>/")
    root = Path(p.parse_args(argv).dir)
    if not root.is_dir():
        sys.exit(f"{root} is not a directory")
    logs, problems, unread = read_run(root)
    print(f"E0: {root}")
    if unread:
        print("not read, outside the eight run directories: " + ", ".join(unread))
    if problems:
        print("NO VERDICT (rule 1: an episode is missing or crashed, or a check of 6.4 fails). No rate is printed."
              "\n  "
              + "\n  ".join(problems))
        return 1
    print("\n".join(report(logs)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
