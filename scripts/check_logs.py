"""Check that logged episodes carry what the monitor needs.

  python scripts/check_logs.py <rollout dir> [--max-episodes N]

Checks every row of every episodes.jsonl under the directory, each against the .npz next to its own
episodes.jsonl (arms and shards number their files from 0, so a bare file name is ambiguous). --max-episodes
caps the number checked and says so. Verifies per episode: K action chunks per policy call, chunks that
actually differ (a degenerate spread makes the disagreement score useless), VLM features captured,
one call per n_action_steps, and a simulator state per step. Exits non-zero on failure.
A row recording k_samples 1 with one chunk per call is a timing run: it has no spread and no features to check, passes
without them, and is reported as unusable for the monitor.
E1 rows also need a finite, non-negative think_s for every step, a positive control_freq and a gpu name; logs written
before those existed are not asked for them.
An episodes.jsonl of an original-tasks run (E0; rows with original_tasks) must hold only such rows, the
original task named at each index, and every one of the suite's 10 tasks from each start state 0 to n-1 exactly
once, n being --eval.n_episodes; every row records the --policy.n_action_steps it was given, and the policy
calls of every episode are that many steps apart from step 0.
Prints each episodes.jsonl's original_language setting and fails one that mixes reworded and original
episodes; rows written before the field existed had it off.
For an episodes.jsonl of search.py (rows with experiment E2) or rollout.sbatch (experiment E1) it prints
eval_seed, and fails one unless every row has the same eval_seed and `--seed=<eval_seed>` in lerobot_args. A search
log with neither field on any row was written before search.py recorded them and passes. E1 logs are pooled across
shards, so it also fails when the E1 files under the directory hold different seeds.
"""
import argparse
import json
import math
import sys
import zipfile
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from redqueen.monitor import chunk_disagreement
from redqueen.originals import ORIGINAL_TASKS

ARRAYS = ("chunks", "features", "actions", "state")
UNREADABLE = (OSError, ValueError, EOFError, zipfile.BadZipFile, zlib.error)  # a truncated or corrupt .npz


def timing_problems(row: dict, think: np.ndarray | None, n_steps: int, label: str) -> list[str]:
    """What an E1 episode lacks for measuring real elapsed time."""
    problems = []
    if think is None:
        problems.append(f"{label}: file has no think_s")
    elif think.ndim != 1:
        problems.append(f"{label}: think_s has shape {think.shape}, not one value per step")
    elif len(think) != n_steps:
        problems.append(f"{label}: {len(think)} think_s values for {n_steps} steps")
    elif not (np.isfinite(think).all() and (think >= 0).all()):
        problems.append(f"{label}: think_s is negative or not finite")
    freq, gpu = row.get("control_freq"), row.get("gpu")
    if not (isinstance(freq, (int, float)) and math.isfinite(freq) and freq > 0):
        problems.append(f"{label}: control_freq {freq!r} is not a positive number")
    if not (isinstance(gpu, str) and gpu):
        problems.append(f"{label}: gpu {gpu!r} is not a name")
    return problems


def replanning_problems(row: dict, calls: np.ndarray | None, n_steps: int, label: str) -> list[str]:
    """An original-tasks episode must have asked the policy every n_action_steps steps, from step 0."""
    every = row.get("n_action_steps")
    if isinstance(every, int) and every > 0 and calls is not None:
        if np.array_equal(calls, np.arange(0, n_steps, every)):
            return []
    return [f"{label}: the policy calls are not every {every} steps from step 0 (n_action_steps)"]


def original_task_problems(rows: list[dict], label: str) -> list[str]:
    """What one episodes.jsonl of an original-tasks run holds that it should not, or lacks."""
    if not all(row.get("original_tasks") for row in rows):
        return [f"{label}: mixes original tasks and variants"]
    if len({row.get("lerobot_args") for row in rows}) > 1:
        return [f"{label}: more than one lerobot_args in one log"]
    args = dict(t.split("=", 1) for t in str(rows[0].get("lerobot_args")).split() if "=" in t)
    absent = [f for f in ("--env.task", "--eval.n_episodes", "--policy.n_action_steps") if f not in args]
    if absent:
        return [f"{label}: lerobot_args lack {', '.join(absent)}"]
    problems = []
    every = args["--policy.n_action_steps"]
    wrong = sum(str(row.get("n_action_steps")) != every for row in rows)
    if wrong:
        problems.append(f"{label}: {wrong} of {len(rows)} rows do not record n_action_steps {every}")
    for row in rows:
        names, i = ORIGINAL_TASKS.get(row["suite"], ()), row["task_index"]
        if not (0 <= i < len(names) and row["task_name"] == names[i]):
            problems.append(f"{label}: {row['suite']} {i} ran {row['task_name']!r}, "
                            "not the original task at that index")
    suite, n = args["--env.task"], int(args["--eval.n_episodes"])
    want = Counter((suite, i, k) for i in range(len(ORIGINAL_TASKS.get(suite, ()))) for k in range(n))
    got = Counter((row["suite"], row["task_index"], row["init_state_id"]) for row in rows)
    differs = [f"{what} " + ", ".join(f"{s} {i} state {k}" for s, i, k in sorted(bad.elements()))
               for what, bad in (("missing", want - got), ("extra", got - want)) if bad]
    if differs:
        problems.append(f"{label}: " + "; ".join(differs))
    return problems


def check_episode(row: dict, path: Path, label: str) -> list[str]:
    """Problems with one episode; `label` names its file so the run it belongs to is clear."""
    try:
        with np.load(path) as z:
            absent = [k for k in ARRAYS if k not in z.files]
            if absent:
                return [f"{label}: file has no {', '.join(absent)}"]
            ch, feat, act, st = (z[k] for k in ARRAYS)
            think = z["think_s"] if "think_s" in z.files else None
            calls = z["chunk_step"] if "chunk_step" in z.files else None
    except UNREADABLE as e:
        return [f"{label}: cannot read ({type(e).__name__}: {e})"]
    problems = timing_problems(row, think, len(act), label) if row.get("experiment") == "E1" else []
    if row.get("original_tasks"):
        problems += replanning_problems(row, calls, len(act), label)
    print(f"\n{label}  task {row['task_index']}  steps {row['steps']}  success {row['success']}")
    print(f"  chunks   {ch.shape}  {ch.dtype}")
    print(f"  features {feat.shape}  actions {act.shape}  state {st.shape}")
    if ch.ndim != 4:
        return problems + [f"{label}: chunks should be (calls, K, horizon, dim), got {ch.shape}"]
    n_calls, k, horizon, dim = ch.shape
    print(f"  calls {n_calls}, K {k}, horizon {horizon}, dim {dim}")
    timing_only = k == 1 and row.get("k_samples") == 1  # the run asked for one sample: nothing to compare
    if k >= 2:
        spread = np.array([chunk_disagreement(ch[i].astype(np.float32)) for i in range(n_calls)])
        print(f"  disagreement: min {spread.min():.4f} median {np.median(spread):.4f} max {spread.max():.4f}")
        if spread.max() < 1e-6:
            problems.append(f"{label}: all {k} chunks identical, sampling is not varying the noise")
    elif not timing_only:
        problems.append(f"{label}: only {k} chunk per call, no disagreement signal")
    if feat.size == 0:
        if not timing_only:  # the hooks capture features only on the K-sample path
            problems.append(f"{label}: no VLM features captured")
    elif feat.shape[0] != n_calls:
        problems.append(f"{label}: {feat.shape[0]} feature rows for {n_calls} calls")
    elif not np.isfinite(feat.astype(np.float32)).all() or np.abs(feat.astype(np.float32)).max() == 0:
        problems.append(f"{label}: features are zero or non-finite")
    if st.shape[0] != act.shape[0]:
        problems.append(f"{label}: {st.shape[0]} states for {act.shape[0]} actions")
    if n_calls and act.shape[0] / n_calls > horizon:
        problems.append(f"{label}: {act.shape[0]} steps over {n_calls} calls exceeds the horizon")
    return problems


def setting_line(name: str, values: list, label: str) -> str:
    """How many rows of one episodes.jsonl hold each value of a setting."""
    seen = Counter("not recorded" if v is None else str(v) for v in values)
    return f"{name} in {label}: " + ", ".join(f"{v} {n}" for v, n in sorted(seen.items()))


def language_setting(rows: list[dict], label: str) -> tuple[str, list[str]]:
    """The original_language line for one episodes.jsonl, and a problem if its rows mix two settings."""
    values = [row.get("original_language") for row in rows]
    line = setting_line("original_language", values, label)
    mixed = len({bool(v) for v in values}) > 1
    return line, [f"{label}: mixes original_language on and off"] if mixed else []


def eval_seed_setting(rows: list[dict], label: str, kind: str) -> tuple[str, list[str]]:
    """The eval_seed line for one search or E1 episodes.jsonl, and problems with what its rows record.

    Older searches recorded neither eval_seed nor lerobot_args and no field tells such a log from a new one
    that lost both on every row, so that passes; either field on any row makes eval_seed required on all.
    """
    values = [row.get("eval_seed") for row in rows]
    line = setting_line("eval_seed", values, label)
    if kind == "search" and all(row.get("eval_seed") is None and row.get("lerobot_args") is None for row in rows):
        return line, []
    problems = []
    if None in values:
        problems.append(f"{label}: {values.count(None)} of {len(rows)} {kind} rows lack eval_seed")
    if len(set(values) - {None}) > 1:
        problems.append(f"{label}: more than one eval_seed in one log")
    wrong = 0
    for row, seed in zip(rows, values, strict=True):
        given = [t for t in str(row.get("lerobot_args")).split() if t.startswith("--seed=")]
        wrong += seed is not None and given != [f"--seed={seed}"]
    if wrong:
        problems.append(f"{label}: {wrong} of {len(rows)} rows lack --seed=<eval_seed> in lerobot_args")
    return line, problems


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("dir")
    p.add_argument("--max-episodes", type=int, default=None, help="check only the first N rows (default: all)")
    a = p.parse_args(argv)

    root = Path(a.dir)
    logs = sorted(root.rglob("episodes.jsonl"))
    if not logs:
        sys.exit(f"no episodes.jsonl under {root}")
    problems = []
    todo = []  # (row, the directory of the episodes.jsonl it came from)
    settings = []
    e1_seeds = set()
    for log in logs:
        rows = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if not rows:
            problems.append(f"{log.parent.relative_to(root)}: no episodes in {log.name}")
        else:
            name = str(log.relative_to(root))
            line, mixed = language_setting(rows, name)
            settings.append(line)
            problems += mixed
            if any(row.get("original_tasks") for row in rows):
                settings += [setting_line(key, [r.get(key) for r in rows], name)
                             for key in ("original_tasks", "n_action_steps")]
                problems += original_task_problems(rows, name)
            experiments = {row.get("experiment") for row in rows}
            if "E1" in experiments:
                settings += [setting_line(key, [r.get(key) for r in rows], name) for key in ("control_freq", "gpu")]
            if experiments & {"E1", "E2"}:
                line, bad = eval_seed_setting(rows, name, "E1" if "E1" in experiments else "search")
                settings.append(line)
                problems += bad
        e1_seeds |= {row["eval_seed"] for row in rows if row.get("experiment") == "E1" and "eval_seed" in row}
        todo += [(row, log.parent) for row in rows]
    if len(e1_seeds) > 1:
        problems.append(f"eval_seed differs between the E1 logs: {', '.join(sorted(map(str, e1_seeds)))}")
    total = len(todo)
    if a.max_episodes is not None:
        todo = todo[: a.max_episodes]
        print(f"--max-episodes {a.max_episodes}: checking the first {len(todo)} of {total} episodes")
    for row, run_dir in todo:
        path = run_dir / row["file"]
        label = str(path.relative_to(root))
        if not path.exists():
            problems.append(f"{label}: missing")
            continue
        problems += check_episode(row, path, label)

    print(f"\nchecked {len(todo)} of {total} episodes in {len(logs)} episodes.jsonl")
    for line in settings:
        print(line)
    single = sum(row.get("k_samples") == 1 for row, _ in todo)
    verdict = "OK: logs carry chunks, features and state"
    if single:
        verdict = f"OK: logs are complete, but {single} of {len(todo)} episodes are K=1 and unusable for the monitor"
    if problems:
        verdict = "FAILED\n  " + "\n  ".join(problems)
    print("\n" + verdict)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
